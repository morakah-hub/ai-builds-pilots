// Multi-ghost replay: fly 1-4 saved trajectories side by side.
import * as THREE from 'three';
import { createAwras } from './awras_mesh.js';
import { Trail, nameTag } from './world.js';

export const GHOST_COLORS = ['#ff6a1f', '#1fa3ff', '#a4d61e', '#e64bb0'];

/** Read a replay file into state objects shaped like the live packets. */
function decode(data) {
  const c = Object.fromEntries(data.columns.map((n, i) => [n, i]));
  return data.frames.map(f => ({
    t: f[c.t] - data.frames[0][c.t], p: [f[c.x], f[c.y], f[c.z]], q: [f[c.qw], f[c.qx], f[c.qy], f[c.qz]],
    e: [f[c.elevon_L_deg], f[c.elevon_R_deg]], rpm: [f[c.rpm], f[c.rpm]], v: f[c.airspeed], aoa: f[c.alpha_deg], beta: 0,
    g: f[c.g_load], thr: f[c.throttle], vz: 0,
  }));
}

const lerp = (a, b, k) => a + (b - a) * k;

/** Interpolate between two states. */
export function blend(a, b, k) {
  // Take the short way round between quaternions, then renormalise
  const sign = a.q.reduce((s, v, i) => s + v * b.q[i], 0) < 0 ? -1 : 1, q = a.q.map((v, i) => lerp(v, sign * b.q[i], k)), n = Math.hypot(...q);
  const out = { ...b, p: a.p.map((v, i) => lerp(v, b.p[i], k)), q: q.map(v => v / n), e: a.e.map((v, i) => lerp(v, b.e[i], k)), rpm: a.rpm.map((v, i) => lerp(v, b.rpm[i], k)) };
  for (const key of ['t', 'v', 'aoa', 'beta', 'g', 'thr', 'vz']) out[key] = lerp(a[key], b[key], k);
  return out;
}

/** State at time t in a sorted list of states. */
export function sample(frames, t) {
  let lo = 0, hi = frames.length - 1;
  if (t <= frames[0].t) return frames[0];
  if (t >= frames[hi].t) return frames[hi];
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (frames[m].t <= t) lo = m; else hi = m; }
  return blend(frames[lo], frames[hi], (t - frames[lo].t) / (frames[hi].t - frames[lo].t || 1));
}

export class ReplayStage {
  constructor(scene) { this.scene = scene; this.ghosts = []; this.time = 0; this.playing = false; this.rate = 1; this.focus = 0; }
  get active() { return this.ghosts.length > 0; }
  get duration() { return Math.max(0, ...this.ghosts.map(g => g.frames.at(-1).t)); }

  async load(ids) {
    const files = await Promise.all(ids.slice(0, 4).map(async id => {
      const r = await fetch(`/api/replays/${encodeURIComponent(id)}`);
      if (!r.ok) throw new Error(`Could not load ${id}`);
      return r.json();
    }));
    this.clear();
    files.filter(f => f.frames.length > 1).forEach((data, i) => {
      const color = GHOST_COLORS[i], model = createAwras({ accent: color }), trail = new Trail(color, 420, 2.5), tag = nameTag(data.name, color), frames = decode(data);
      for (let k = 1; k < frames.length; k++) frames[k].vz = (frames[k].p[2] - frames[k - 1].p[2]) / Math.max(1e-3, frames[k].t - frames[k - 1].t);
      this.scene.add(model.group, trail.mesh, tag);
      this.ghosts.push({ name: data.name, pilot: data.pilot, crashed: data.crashed, color, model, trail, tag, frames, state: frames[0] });
    });
    this.time = 0; this.focus = 0; this.playing = true;
  }

  clear() {
    for (const g of this.ghosts) {
      this.scene.remove(g.model.group, g.trail.mesh, g.tag);
      g.tag.material.map.dispose(); g.tag.material.dispose();
      g.model.group.traverse(o => { if (o.isMesh) { o.geometry.dispose(); if (o.material.map && !o.material.map.userData.shared) o.material.map.dispose(); o.material.dispose(); } });
      g.trail.geometry.dispose(); g.trail.mesh.material.dispose();
    }
    this.ghosts = []; this.playing = false;
  }

  seek(t) { this.time = Math.max(0, Math.min(this.duration, t)); for (const g of this.ghosts) g.trail.clear(); }

  /** camera: tags keep the same size on screen and hide when the ghost is close. */
  update(dt, camera) {
    const k = 0.075 * Math.tan(camera.fov * Math.PI / 360);
    if (this.playing) { this.time += dt * this.rate; if (this.time >= this.duration) { this.time = 0; for (const g of this.ghosts) g.trail.clear(); } }
    for (const g of this.ghosts) {
      const s = g.state = sample(g.frames, this.time);
      g.done = this.time >= g.frames.at(-1).t;
      g.model.group.position.set(...s.p);
      g.model.group.quaternion.set(s.q[1], s.q[2], s.q[3], s.q[0]);
      g.tag.position.set(s.p[0], s.p[1], s.p[2] + 0.3); g.tag.scale.set(k * g.tag.userData.aspect, k, 1);
      g.tag.visible = camera.position.distanceTo(g.tag.position) > 5;
      g.model.update({ eL: s.e[0], eR: s.e[1], rpmL: g.done ? 0 : s.rpm[0], rpmR: g.done ? 0 : s.rpm[1] }, this.playing ? dt : 0);
      g.trail.push(new THREE.Vector3(-0.3, 0, 0).applyQuaternion(g.model.group.quaternion).add(g.model.group.position));
    }
  }
}
