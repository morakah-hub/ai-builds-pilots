import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { createAwras } from './awras_mesh.js';
import { createWorld, PILOT_SPOT, Trail } from './world.js';
import { sample } from './replay.js';

const COLORS = ['#38bdf8', '#fbbf24', '#f472b6', '#4ade80'];

const canvas = document.getElementById('view');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.05;

const world = createWorld(renderer);
const { scene } = world;
const camera = new THREE.PerspectiveCamera(58, 16 / 9, 0.1, 14000);
camera.up.set(0, 0, 1);
const orbit = new OrbitControls(camera, canvas);
orbit.enableDamping = true;
orbit.enabled = false;

let camMode = 'chase';
let playing = true;
let rate = 1;
let simTime = 0;
let duration = 1;
let ghosts = [];
let propGroup = new THREE.Group();
scene.add(propGroup);
let targetMesh = null;
let targetTrack = null;
let primaryCamFrames = null;

const camCanvas = document.getElementById('cam-canvas');
const camCtx = camCanvas.getContext('2d');
const camStatus = document.getElementById('cam-status');
const telemEl = document.getElementById('telem');
const scrubEl = document.getElementById('scrub');
const clockEl = document.getElementById('clock');
const playBtn = document.getElementById('play');
const rateBtn = document.getElementById('rate');

function resize() {
  const wrap = canvas.parentElement;
  const w = wrap.clientWidth, h = Math.max(480, wrap.clientHeight);
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}
addEventListener('resize', resize);
resize();

function decodeReplay(data) {
  const c = Object.fromEntries(data.columns.map((n, i) => [n, i]));
  const t0 = data.frames[0][c.t];
  return data.frames.map(f => ({
    t: f[c.t] - t0,
    p: [f[c.x], f[c.y], f[c.z]],
    q: [f[c.qw], f[c.qx], f[c.qy], f[c.qz]],
    e: [f[c.elevon_L_deg], f[c.elevon_R_deg]],
    rpm: [f[c.rpm], f[c.rpm]],
    v: f[c.airspeed],
    aoa: f[c.alpha_deg],
    g: f[c.g_load],
    thr: f[c.throttle],
    beta: 0,
    vz: 0,
  }));
}

function clearStage() {
  for (const g of ghosts) {
    scene.remove(g.model.group, g.trail.mesh);
  }
  ghosts = [];
  scene.remove(propGroup);
  propGroup = new THREE.Group();
  scene.add(propGroup);
  targetMesh = null;
  targetTrack = null;
  primaryCamFrames = null;
}

function buildProps(meta) {
  if (!meta) return;
  if (Array.isArray(meta.gates)) {
    const r = meta.gate_radius || 8.0;
    const mat = new THREE.MeshBasicMaterial({ color: '#4ade80', transparent: true, opacity: 0.78 });
    meta.gates.forEach((g, idx) => {
      const ring = new THREE.Mesh(new THREE.TorusGeometry(r, 0.35, 10, 40), mat);
      ring.position.set(g[0], g[1], g[2]);
      const n = (meta.gate_normals && meta.gate_normals[idx]) || [1, 0, 0];
      ring.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), new THREE.Vector3(n[0], n[1], n[2]).normalize());
      propGroup.add(ring);
    });
  }
  if (Array.isArray(meta.lz_pos)) {
    const r = meta.lz_radius || 55.0;
    const ring = new THREE.Mesh(
      new THREE.RingGeometry(r - 1.2, r, 64),
      new THREE.MeshBasicMaterial({ color: '#4ade80', side: THREE.DoubleSide, transparent: true, opacity: 0.8 })
    );
    ring.position.set(meta.lz_pos[0], meta.lz_pos[1], 0.25);
    propGroup.add(ring);
  }
  if (Array.isArray(meta.target_track) && meta.target_track.length) {
    targetTrack = meta.target_track;
    targetMesh = new THREE.Mesh(
      new THREE.SphereGeometry(2.0, 20, 16),
      new THREE.MeshStandardMaterial({ color: '#ef4444', emissive: '#991b1b', roughness: 0.3 })
    );
    propGroup.add(targetMesh);
  }
  if (Array.isArray(meta.camera_frames) && meta.camera_frames.length) {
    primaryCamFrames = meta.camera_frames;
  }
}

async function loadPreset(preset) {
  clearStage();
  const loaded = await Promise.all(preset.files.map(async f => {
    const res = await fetch(f.url);
    if (!res.ok) throw new Error(`Missing ${f.url}`);
    return { label: f.label, data: await res.json() };
  }));
  buildProps(loaded[0].data.metadata);
  loaded.forEach((item, i) => {
    const color = COLORS[i % COLORS.length];
    const model = createAwras({ accent: color });
    const trail = new Trail(color, 420, 2.2);
    const frames = decodeReplay(item.data);
    scene.add(model.group, trail.mesh);
    ghosts.push({
      label: item.label || item.data.pilot || item.data.name,
      color,
      model,
      trail,
      frames,
      crashed: item.data.crashed,
      score: item.data.metadata?.score,
      state: frames[0],
    });
  });
  duration = Math.max(0.1, ...ghosts.map(g => g.frames.at(-1).t));
  simTime = 0;
  scrubEl.max = duration.toFixed(2);
  playing = true;
  playBtn.textContent = 'Pause';
}

function interpRow(rows, t) {
  let lo = 0, hi = rows.length - 1;
  if (t <= rows[0][0]) return rows[0];
  if (t >= rows[hi][0]) return rows[hi];
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (rows[m][0] <= t) lo = m; else hi = m; }
  return rows[lo];
}

function drawNoseCam(t) {
  const w = camCanvas.width, h = camCanvas.height;
  camCtx.fillStyle = '#030712';
  camCtx.fillRect(0, 0, w, h);
  camCtx.strokeStyle = '#1e293b';
  camCtx.lineWidth = 1;
  camCtx.beginPath();
  camCtx.moveTo(w / 2 - 14, h / 2); camCtx.lineTo(w / 2 + 14, h / 2);
  camCtx.moveTo(w / 2, h / 2 - 14); camCtx.lineTo(w / 2, h / 2 + 14);
  camCtx.stroke();

  if (!primaryCamFrames) {
    camStatus.textContent = 'INACTIVE';
    camCtx.fillStyle = '#64748b';
    camCtx.font = '11px monospace';
    camCtx.fillText('No camera goal on this task', 18, h / 2 + 4);
    return;
  }
  const cf = interpRow(primaryCamFrames, t);
  if (cf && cf[1] > 0.5) {
    const [, , u, v, sz] = cf;
    const bx = w / 2 + u * (w * 0.45);
    const by = h / 2 - v * (h * 0.42);
    const br = Math.max(7, sz * (w * 0.36));
    camCtx.strokeStyle = '#4ade80';
    camCtx.lineWidth = 2;
    camCtx.strokeRect(bx - br, by - br, br * 2, br * 2);
    camStatus.textContent = 'YOLO LOCKED';
    camStatus.style.color = '#4ade80';
    camCtx.fillStyle = '#4ade80';
    camCtx.font = '10px monospace';
    camCtx.fillText(`u=${u.toFixed(2)} v=${v.toFixed(2)} sz=${sz.toFixed(2)}`, 6, h - 6);
  } else {
    camStatus.textContent = 'NO DETECTION';
    camStatus.style.color = '#f87171';
    camCtx.fillStyle = '#f87171';
    camCtx.font = '10px monospace';
    camCtx.fillText('OUT OF 66°×51° FOV / DROPOUT', 14, h - 6);
  }
}

document.getElementById('cams').addEventListener('click', e => {
  const b = e.target.closest('button[data-cam]');
  if (!b) return;
  camMode = b.dataset.cam;
  orbit.enabled = camMode === 'orbit';
  document.querySelectorAll('#cams button').forEach(x => x.classList.toggle('active', x === b));
});
playBtn.onclick = () => { playing = !playing; playBtn.textContent = playing ? 'Pause' : 'Play'; };
rateBtn.onclick = () => { rate = rate === 1 ? 2 : rate === 2 ? 0.5 : 1; rateBtn.textContent = `${rate}×`; };
scrubEl.oninput = () => { simTime = parseFloat(scrubEl.value); ghosts.forEach(g => g.trail.clear()); };

async function initUI() {
  try {
    const man = await (await fetch('./data/manifest.json')).json();
    const listEl = document.getElementById('presets');
    listEl.innerHTML = '';
    man.presets.forEach((p, idx) => {
      const btn = document.createElement('button');
      btn.className = 'preset' + (idx === 0 ? ' active' : '');
      btn.innerHTML = `<div class="pt">${p.title}</div><div class="ps">${p.subtitle}</div>`;
      btn.onclick = () => {
        document.querySelectorAll('.preset').forEach(x => x.classList.remove('active'));
        btn.classList.add('active');
        loadPreset(p);
      };
      listEl.appendChild(btn);
    });
    if (man.presets.length) await loadPreset(man.presets[0]);
  } catch (err) {
    document.getElementById('presets').textContent = 'Run benchmark/publish_docs.py to populate replays.';
  }

  try {
    const lb = await (await fetch('./data/leaderboard.json')).json();
    const rows = lb.models.map(m => {
      if (m.status !== 'evaluated') {
        return `<tr><td><b>${m.model_name}</b></td><td colspan="3" class="tag-bad">${m.status}</td></tr>`;
      }
      const c1 = m.tier1_test.composite_score.toFixed(1);
      const c2 = m.tier2_ood.composite_score.toFixed(1);
      const p = (m.audit.total_npz_params || 0).toLocaleString();
      return `<tr><td><b>${m.model_name}</b></td><td class="tag-ok">${c1}</td><td class="tag-warn">${c2}</td><td>${p}</td></tr>`;
    }).join('');
    document.getElementById('board').innerHTML = `
      <table>
        <thead><tr><th>Model</th><th>T1 /400</th><th>OOD /400</th><th>Params</th></tr></thead>
        <tbody>${rows}</tbody>
      </table>`;
  } catch {
    document.getElementById('board').innerHTML = '<div class="note">Final blind test leaderboard pending.</div>';
  }
}

const smoothPos = new THREE.Vector3(-8, -8, 45);
const smoothLook = new THREE.Vector3(0, 0, 40);
let prevTs = performance.now();

function animate(ts) {
  requestAnimationFrame(animate);
  const dt = Math.min(0.05, (ts - prevTs) / 1000);
  prevTs = ts;

  if (ghosts.length) {
    if (playing) {
      simTime += dt * rate;
      if (simTime >= duration) { simTime = 0; ghosts.forEach(g => g.trail.clear()); }
      scrubEl.value = simTime.toFixed(2);
    }
    clockEl.textContent = `${simTime.toFixed(1)}s / ${duration.toFixed(1)}s`;

    let html = '';
    for (const g of ghosts) {
      const s = g.state = sample(g.frames, simTime);
      g.model.group.position.set(...s.p);
      g.model.group.quaternion.set(s.q[1], s.q[2], s.q[3], s.q[0]);
      g.model.update({ eL: s.e[0], eR: s.e[1], rpmL: s.rpm[0], rpmR: s.rpm[1] }, playing ? dt : 0);
      g.trail.push(new THREE.Vector3(-0.3, 0, 0).applyQuaternion(g.model.group.quaternion).add(g.model.group.position));
      const sc = typeof g.score === 'number' ? ` · ${g.score.toFixed(1)}` : '';
      html += `<div class="tcard" style="border-left-color:${g.color}"><b style="color:${g.color}">${g.label}${sc}</b><br>ALT ${s.p[2].toFixed(1)}m · SPD ${s.v.toFixed(1)}m/s<br>AoA ${s.aoa.toFixed(1)}° · THR ${(s.thr * 100).toFixed(0)}%</div>`;
    }
    telemEl.innerHTML = html;

    if (targetMesh && targetTrack) {
      const tr = interpRow(targetTrack, simTime);
      targetMesh.position.set(tr[1], tr[2], tr[3]);
    }
    drawNoseCam(simTime);

    const lead = ghosts[0].model.group;
    const fwd = new THREE.Vector3(1, 0, 0).applyQuaternion(lead.quaternion);
    const up = new THREE.Vector3(0, 0, 1).applyQuaternion(lead.quaternion);
    if (camMode === 'chase') {
      const wantPos = lead.position.clone().addScaledVector(fwd, -5.5).add(new THREE.Vector3(0, 0, 1.8));
      smoothPos.lerp(wantPos, 1 - Math.exp(-6 * dt));
      smoothLook.lerp(lead.position.clone().addScaledVector(fwd, 3.0), 1 - Math.exp(-8 * dt));
      camera.position.copy(smoothPos);
      camera.lookAt(smoothLook);
    } else if (camMode === 'fpv') {
      camera.position.copy(lead.position).addScaledVector(fwd, 0.35);
      camera.up.copy(up);
      camera.lookAt(lead.position.clone().addScaledVector(fwd, 40));
    } else if (camMode === 'ground') {
      camera.up.set(0, 0, 1);
      camera.position.copy(PILOT_SPOT);
      camera.lookAt(lead.position);
    } else {
      camera.up.set(0, 0, 1);
      orbit.target.lerp(lead.position, 0.15);
      orbit.update();
    }
    world.update(camera, lead.position, [0, 0, 0], ts / 1000);
  }
  renderer.render(scene, camera);
}

initUI();
requestAnimationFrame(animate);
