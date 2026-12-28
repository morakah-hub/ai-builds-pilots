import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { createAwras } from './awras_mesh.js';
import { createAwrasX } from './awras_x_mesh.js';
import { createWorld, PILOT_SPOT, Trail, nameTag } from './world.js';
import { sample } from './replay.js';

const COLORS = ['#38bdf8', '#fbbf24', '#f472b6', '#4ade80'];
const TAN_H = Math.tan(THREE.MathUtils.degToRad(33.0));
const TAN_V = Math.tan(THREE.MathUtils.degToRad(25.5));

const stageWrap = document.getElementById('stage-wrap');
const canvas = document.getElementById('view');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.05;
renderer.autoClear = false;

const world = createWorld(renderer);
const { scene } = world;
const camera = new THREE.PerspectiveCamera(58, 16 / 9, 0.1, 14000);
camera.up.set(0, 0, 1);

// Exact 66x51 deg Nose Camera (aspect ~4:3)
const noseCam = new THREE.PerspectiveCamera(51, 264 / 198, 0.18, 6000);
noseCam.up.set(0, 0, 1);

const orbit = new OrbitControls(camera, canvas);
orbit.enableDamping = true;
orbit.enabled = false;

let camMode = 'chase';
let focusIdx = 0;
let playing = true;
let rate = 1;
let simTime = 0;
let duration = 1;
let ghosts = [];
let propGroup = new THREE.Group();
scene.add(propGroup);
let combatGroup = new THREE.Group();
scene.add(combatGroup);

let targetMesh = null;
let targetTrack = null;
let isDogfight = false;
let combatData = null; // { bolts, hits, hp_track }
let boltPool = [];
let flashPool = [];

const camViewport = document.getElementById('cam-viewport');
const camCanvas = document.getElementById('cam-canvas');
const camCtx = camCanvas.getContext('2d');
const camTitle = document.getElementById('cam-title');
const camStatus = document.getElementById('cam-status');
const focusBar = document.getElementById('focus-bar');
const telemEl = document.getElementById('telem');
const scrubEl = document.getElementById('scrub');
const clockEl = document.getElementById('clock');
const playBtn = document.getElementById('play');
const rateBtn = document.getElementById('rate');

function resize() {
  const w = stageWrap.clientWidth, h = Math.max(520, stageWrap.clientHeight);
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}
addEventListener('resize', resize);
resize();

// Reusable pool of glowing 3D laser-tag tracer bolts & hit flash spheres
const BOLT_GEO = new THREE.CylinderGeometry(0.14, 0.14, 6.5, 8);
BOLT_GEO.rotateX(Math.PI / 2); // aligned along +Z for lookAt
const FLASH_GEO = new THREE.SphereGeometry(1.0, 16, 12);

function ensureCombatPools() {
  if (boltPool.length) return;
  for (let i = 0; i < 40; i++) {
    const m = new THREE.Mesh(BOLT_GEO, new THREE.MeshBasicMaterial({ color: '#38bdf8' }));
    m.visible = false;
    combatGroup.add(m);
    boltPool.push(m);
  }
  for (let i = 0; i < 12; i++) {
    const m = new THREE.Mesh(FLASH_GEO, new THREE.MeshBasicMaterial({ color: '#ffffff', transparent: true, opacity: 0.9 }));
    m.visible = false;
    combatGroup.add(m);
    flashPool.push(m);
  }
}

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
    scene.remove(g.model.group, g.trail.mesh, g.tag);
  }
  ghosts = [];
  scene.remove(propGroup);
  propGroup = new THREE.Group();
  scene.add(propGroup);
  boltPool.forEach(m => { m.visible = false; });
  flashPool.forEach(m => { m.visible = false; });
  targetMesh = null;
  targetTrack = null;
  isDogfight = false;
  combatData = null;
}

function buildProps(meta) {
  if (!meta) return;
  if (Array.isArray(meta.gates)) {
    const r = meta.gate_radius || 8.0;
    const mat = new THREE.MeshBasicMaterial({ color: '#4ade80', transparent: true, opacity: 0.82 });
    meta.gates.forEach((g, idx) => {
      const ring = new THREE.Mesh(new THREE.TorusGeometry(r, 0.42, 12, 48), mat);
      ring.position.set(g[0], g[1], g[2]);
      const n = (meta.gate_normals && meta.gate_normals[idx]) || [1, 0, 0];
      ring.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), new THREE.Vector3(n[0], n[1], n[2]).normalize());
      propGroup.add(ring);
    });
  }
  if (Array.isArray(meta.lz_pos)) {
    const r = meta.lz_radius || 55.0;
    const ring = new THREE.Mesh(
      new THREE.RingGeometry(r - 1.4, r, 64),
      new THREE.MeshBasicMaterial({ color: '#4ade80', side: THREE.DoubleSide, transparent: true, opacity: 0.85 })
    );
    ring.position.set(meta.lz_pos[0], meta.lz_pos[1], 0.25);
    propGroup.add(ring);
    const beacon = new THREE.Mesh(
      new THREE.CylinderGeometry(1.4, 1.4, 8, 16),
      new THREE.MeshStandardMaterial({ color: '#4ade80', emissive: '#16a34a' })
    );
    beacon.rotation.x = Math.PI / 2;
    beacon.position.set(meta.lz_pos[0], meta.lz_pos[1], 4.0);
    propGroup.add(beacon);
  }
  if (Array.isArray(meta.target_track) && meta.target_track.length) {
    targetTrack = meta.target_track;
    targetMesh = new THREE.Mesh(
      new THREE.SphereGeometry(2.2, 24, 18),
      new THREE.MeshStandardMaterial({ color: '#ef4444', emissive: '#b91c1c', roughness: 0.25 })
    );
    propGroup.add(targetMesh);
  }
  if (Array.isArray(meta.bolts)) {
    ensureCombatPools();
    combatData = {
      bolts: meta.bolts,
      hits: meta.hits || [],
      hp_track: meta.hp_track || [],
    };
  }
}

function renderFocusButtons() {
  focusBar.innerHTML = '';
  if (ghosts.length <= 1) return;
  ghosts.forEach((g, i) => {
    const b = document.createElement('button');
    b.className = 'btn' + (i === focusIdx ? ' active' : '');
    b.style.borderLeft = `3px solid ${g.color}`;
    b.textContent = `Cam: ${g.label}`;
    b.onclick = () => { focusIdx = i; renderFocusButtons(); };
    focusBar.appendChild(b);
  });
}

async function loadPreset(preset) {
  clearStage();
  const bust = `?v=${Date.now()}`;
  const loaded = await Promise.all(preset.files.map(async f => {
    const res = await fetch(f.url + bust);
    if (!res.ok) throw new Error(`Missing ${f.url}`);
    return { label: f.label, data: await res.json() };
  }));
  const meta0 = loaded[0].data.metadata || {};
  isDogfight = preset.title.toLowerCase().includes('dogfight') || meta0.arena_mode === 'laser_tag_dogfight';
  const useAwrasX = meta0.airframe === 'awras_x';
  buildProps(meta0);

  loaded.forEach((item, i) => {
    const color = COLORS[i % COLORS.length];
    const model = useAwrasX ? createAwrasX({ accent: color }) : createAwras({ accent: color });
    const trail = new Trail(color, 440, 2.3);
    const label = item.label || item.data.pilot || item.data.name;
    const tag = nameTag(label, color);
    const frames = decodeReplay(item.data);
    scene.add(model.group, trail.mesh, tag);
    ghosts.push({
      label,
      color,
      model,
      trail,
      tag,
      frames,
      camFrames: item.data.metadata?.camera_frames || null,
      crashed: item.data.crashed,
      score: item.data.metadata?.score,
      success: item.data.metadata?.success,
      landing: item.data.metadata?.task === 'engine_out_belly_landing',
      state: frames[0],
    });
  });
  focusIdx = 0;
  renderFocusButtons();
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

function updateCombatFX(t) {
  if (!combatData) return;
  let bi = 0;
  const v0 = new THREE.Vector3(), v1 = new THREE.Vector3(), cur = new THREE.Vector3();
  for (const b of combatData.bolts) {
    if (t >= b.t0 && t <= b.t1 && bi < boltPool.length) {
      const span = Math.max(0.01, b.t1 - b.t0);
      const frac = Math.max(0, Math.min(1, (t - b.t0) / span));
      v0.set(...b.p0); v1.set(...b.p1);
      cur.lerpVectors(v0, v1, frac);
      const mesh = boltPool[bi++];
      mesh.visible = true;
      mesh.material.color.set(COLORS[b.o % COLORS.length]);
      mesh.position.copy(cur);
      mesh.lookAt(v1);
    }
  }
  for (let i = bi; i < boltPool.length; i++) boltPool[i].visible = false;

  let fi = 0;
  for (const h of combatData.hits) {
    const dt = t - h.t;
    const life = h.victim_hp <= 0 ? 1.1 : 0.45;
    if (dt >= 0 && dt <= life && fi < flashPool.length) {
      const m = flashPool[fi++];
      const k = dt / life;
      m.visible = true;
      m.position.set(...h.pos);
      const maxR = h.victim_hp <= 0 ? 14.0 : 5.5;
      const rad = 1.2 + maxR * k;
      m.scale.setScalar(rad);
      m.material.color.set(h.victim_hp <= 0 ? '#ef4444' : COLORS[h.attacker % COLORS.length]);
      m.material.opacity = (1.0 - k) * 0.9;
    }
  }
  for (let i = fi; i < flashPool.length; i++) flashPool[i].visible = false;
}

function projectToNoseCam(observerGroup, targetPos) {
  const rel = targetPos.clone().sub(observerGroup.position);
  const invQ = observerGroup.quaternion.clone().invert();
  const b = rel.applyQuaternion(invQ);
  const dist = b.length();
  if (b.x <= 0.5 || dist > 260) return null;
  const u = (-b.y / b.x) / TAN_H;
  const v = (b.z / b.x) / TAN_V;
  if (Math.abs(u) > 1.0 || Math.abs(v) > 1.0) return null;
  const sz = Math.min(1.0, Math.atan2(1.4, Math.max(dist, 0.5)) / THREE.MathUtils.degToRad(33.0));
  return { u, v, sz, dist };
}

function drawNoseHudOverlay(g, t) {
  const w = camCanvas.width, h = camCanvas.height;
  camCtx.clearRect(0, 0, w, h);

  camTitle.textContent = `NOSE CAM · ${g.label.split(' ')[0].toUpperCase()}`;

  // Crosshair reticle
  camCtx.strokeStyle = 'rgba(226,232,240,0.5)';
  camCtx.lineWidth = 1;
  camCtx.beginPath();
  camCtx.moveTo(w / 2 - 14, h / 2); camCtx.lineTo(w / 2 + 14, h / 2);
  camCtx.moveTo(w / 2, h / 2 - 14); camCtx.lineTo(w / 2, h / 2 + 14);
  camCtx.stroke();

  if (g.camFrames && g.camFrames.length) {
    const cf = interpRow(g.camFrames, t);
    if (cf && cf[1] > 0.5) {
      const [, , u, v, sz] = cf;
      const bx = w / 2 + u * (w * 0.5);
      const by = h / 2 - v * (h * 0.5);
      const br = Math.max(10, sz * (w * 0.42));
      camCtx.strokeStyle = '#4ade80';
      camCtx.lineWidth = 2;
      camCtx.strokeRect(bx - br, by - br, br * 2, br * 2);
      camCtx.fillStyle = 'rgba(6,10,18,0.68)';
      camCtx.fillRect(4, h - 18, w - 8, 14);
      camCtx.fillStyle = '#4ade80';
      camCtx.font = 'bold 10px monospace';
      camCtx.fillText(`DETECTION  u=${u.toFixed(2)} v=${v.toFixed(2)} sz=${sz.toFixed(2)}`, 8, h - 8);
      camStatus.textContent = 'LOCKED';
      camStatus.style.color = '#4ade80';
    } else {
      camCtx.fillStyle = 'rgba(6,10,18,0.68)';
      camCtx.fillRect(4, h - 18, w - 8, 14);
      camCtx.fillStyle = '#f87171';
      camCtx.font = 'bold 10px monospace';
      camCtx.fillText('NO DETECTION (OUT OF 66°×51° FOV)', 10, h - 8);
      camStatus.textContent = 'SEARCH';
      camStatus.style.color = '#f87171';
    }
    return;
  }

  if (isDogfight && ghosts.length >= 2) {
    const opp = ghosts[(focusIdx + 1) % ghosts.length];
    const proj = projectToNoseCam(g.model.group, opp.model.group.position);
    if (proj) {
      const bx = w / 2 + proj.u * (w * 0.5);
      const by = h / 2 - proj.v * (h * 0.5);
      const br = Math.max(11, proj.sz * (w * 0.45));
      const inCone = proj.dist <= 65 && Math.hypot(proj.u * TAN_H, proj.v * TAN_V) <= Math.tan(THREE.MathUtils.degToRad(15));
      const col = inCone ? '#f87171' : '#4ade80';
      camCtx.strokeStyle = col;
      camCtx.lineWidth = 2;
      camCtx.strokeRect(bx - br, by - br, br * 2, br * 2);
      camCtx.fillStyle = 'rgba(6,10,18,0.72)';
      camCtx.fillRect(4, h - 18, w - 8, 14);
      camCtx.fillStyle = col;
      camCtx.font = 'bold 10px monospace';
      camCtx.fillText(`${inCone ? 'IN FIRING CONE' : 'OPPONENT TRACK'} · ${proj.dist.toFixed(1)}m`, 8, h - 8);
      camStatus.textContent = inCone ? 'LOCK' : 'TRACKING';
      camStatus.style.color = col;
    } else {
      camCtx.fillStyle = 'rgba(6,10,18,0.68)';
      camCtx.fillRect(4, h - 18, w - 8, 14);
      camCtx.fillStyle = '#fbbf24';
      camCtx.font = 'bold 10px monospace';
      camCtx.fillText('OPPONENT OUT OF 66°×51° FOV', 14, h - 8);
      camStatus.textContent = 'SEARCH';
      camStatus.style.color = '#fbbf24';
    }
    return;
  }

  camStatus.textContent = 'REPLAY FPV';
  camStatus.style.color = '#38bdf8';
  camCtx.fillStyle = 'rgba(6,10,18,0.62)';
  camCtx.fillRect(4, h - 18, w - 8, 14);
  camCtx.fillStyle = '#94a3b8';
  camCtx.font = '10px monospace';
  camCtx.fillText('LIVE 3D NOSE FEED', 8, h - 8);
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
  const bust = `?v=${Date.now()}`;
  try {
    const man = await (await fetch('./data/manifest.json' + bust)).json();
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
    const lb = await (await fetch('./data/leaderboard.json' + bust)).json();
    const displayName = name => name === 'Training Claude code' ? 'Opus 5.6'
      : name === 'Astra 6.3' ? 'Astra 6.3 V2' : name;
    function tierTable(key, title) {
      const landingRates = [];
      const rows = lb.models.map(m => {
        const name = displayName(m.model_name);
        const tier = m[key];
        if (m.status !== 'evaluated' || !tier) {
          return `<tr><td>${name}</td><td colspan="5">Not evaluated</td></tr>`;
        }
        const t = tier.tasks;
        const landing = t.engine_out_belly_landing;
        landingRates.push(`${name} · ${Math.round(100 * landing.success_rate)}% in-zone · ${Math.round(100 * landing.crash_rate)}% crash`);
        return `<tr><td><b>${name}</b></td>
          <td>${t.catapult_cruise_wind.mean_score.toFixed(2)}</td>
          <td>${t.visual_gate_slalom.mean_score.toFixed(2)}</td>
          <td>${t.visual_intercept.mean_score.toFixed(2)}</td>
          <td>${landing.mean_score.toFixed(2)}</td>
          <td class="tag-ok">${tier.composite_score.toFixed(2)}</td></tr>`;
      }).join('');
      return `<table>
        <caption>${title}</caption>
        <thead><tr><th>Submission</th><th>Cruise</th><th>Slalom</th><th>Intercept</th><th>Engine-out</th><th>/400</th></tr></thead>
        <tbody>${rows}</tbody>
      </table><div class="note"><b>Engine-out outcomes</b><br>${landingRates.join('<br>')}</div>`;
    }
    document.getElementById('board').innerHTML =
      tierTable('tier1_test', 'Tier 1 · Held-out evaluation · 20 flights per task') +
      tierTable('tier2_ood', 'Tier 2 · Shifted stress test · 10 flights per task');

    const dfEl = document.getElementById('dogfight-box');
    let dfHtml = '';
    try {
      const champ = await (await fetch('./data/awrasx_championship.json' + bust)).json();
      dfHtml += `<div style="margin-bottom:5px"><b>AWRAS-X Head-On (Neutral):</b> <span class="tag-warn">${champ.model_b} ${champ.wins_b} – ${champ.wins_a} ${champ.model_a}</span> (${champ.draws} draws)</div>`;
    } catch {}
    try {
      const turn = await (await fetch('./data/awrasx_turning.json' + bust)).json();
      dfHtml += `<div style="margin-bottom:6px;padding-bottom:6px;border-bottom:1px solid #23334d"><b>AWRAS-X Off-Axis (Random):</b> <span class="tag-ok">${turn.model_a} ${turn.wins_a} – ${turn.wins_b} ${turn.model_b}</span> (${turn.draws} draw)</div>`;
    } catch {}
    if (lb.dogfights && lb.dogfights.length) {
      const d = lb.dogfights[0];
      const crashes = name => d.matches.filter(r => r.reason === 'mutual_crash' ||
        (r.reason === 'opponent_crash' && r.winner !== name)).length;
      dfHtml += `<b>AWRAS 1.3 exhibition · ${d.rounds} rounds · ${d.draws} draws</b><br>
        ${displayName(d.model_a)} · Wins ${d.wins_a} · Crashes ${crashes(d.model_a)}<br>
        ${displayName(d.model_b)} · Wins ${d.wins_b} · Crashes ${crashes(d.model_b)}`;
    }
    dfEl.innerHTML = dfHtml || 'Pending championship.';
  } catch {
    document.getElementById('board').innerHTML = '<div class="note">Leaderboard unavailable.</div>';
  }
}

const smoothPos = new THREE.Vector3(-8, -8, 45);
const smoothLook = new THREE.Vector3(0, 0, 40);
let prevTs = performance.now();

function animate(ts) {
  requestAnimationFrame(animate);
  const dt = Math.min(0.05, (ts - prevTs) / 1000);
  prevTs = ts;

  const fullW = stageWrap.clientWidth;
  const fullH = Math.max(520, stageWrap.clientHeight);
  if (canvas.width !== Math.round(fullW * renderer.getPixelRatio()) || canvas.height !== Math.round(fullH * renderer.getPixelRatio())) {
    resize();
  }

  if (ghosts.length) {
    if (playing) {
      simTime += dt * rate;
      if (simTime >= duration) { simTime = 0; ghosts.forEach(g => g.trail.clear()); }
      scrubEl.value = simTime.toFixed(2);
    }
    clockEl.textContent = `${simTime.toFixed(1)}s / ${duration.toFixed(1)}s`;

    const hpRow = (combatData && combatData.hp_track.length) ? interpRow(combatData.hp_track, simTime) : null;
    const kTag = 0.07 * Math.tan(camera.fov * Math.PI / 360);
    let html = '';
    ghosts.forEach((g, idx) => {
      const s = g.state = sample(g.frames, simTime);
      g.model.group.position.set(...s.p);
      g.model.group.quaternion.set(s.q[1], s.q[2], s.q[3], s.q[0]);
      g.model.update({ eL: s.e[0], eR: s.e[1], rpmL: s.rpm[0], rpmR: s.rpm[1] }, playing ? dt : 0);
      g.trail.push(new THREE.Vector3(-0.35, 0, 0).applyQuaternion(g.model.group.quaternion).add(g.model.group.position));
      const dCam = camera.position.distanceTo(g.model.group.position);
      g.tag.position.set(s.p[0], s.p[1], s.p[2] + 0.65);
      g.tag.scale.set(kTag * g.tag.userData.aspect * Math.max(1, dCam * 0.14), kTag * Math.max(1, dCam * 0.14), 1);
      g.tag.visible = dCam > 4;

      let extra = '';
      if (hpRow) {
        const hp = hpRow[1 + idx];
        const heat = Math.round((hpRow[3 + idx] || 0) * 100);
        const hpCol = hp <= 25 ? '#f87171' : hp <= 50 ? '#fbbf24' : '#4ade80';
        extra = `<div style="margin-top:3px"><span style="color:${hpCol}">HP ${hp.toFixed(0)}</span> · HEAT ${heat}%<div style="height:4px;background:#1e293b;border-radius:2px;margin-top:2px"><div style="height:100%;width:${hp}%;background:${hpCol};border-radius:2px"></div></div></div>`;
      }
      const sc = typeof g.score === 'number' ? ` · ${g.score.toFixed(2)} pts` : '';
      if (g.landing && typeof g.success === 'boolean') {
        extra += `<br>Outcome · ${g.crashed ? 'Crash' : g.success ? 'In-zone landing' : 'In-zone goal missed'}`;
      }
      html += `<div class="tcard" style="border-left-color:${g.color}"><b style="color:${g.color}">${g.label}${sc}</b><br>ALT ${s.p[2].toFixed(1)}m · SPD ${s.v.toFixed(1)}m/s<br>AoA ${s.aoa.toFixed(1)}° · THR ${(s.thr * 100).toFixed(0)}%${extra}</div>`;
    });
    telemEl.innerHTML = html;

    if (targetMesh && targetTrack) {
      const tr = interpRow(targetTrack, simTime);
      targetMesh.position.set(tr[1], tr[2], tr[3]);
    }
    updateCombatFX(simTime);

    const activeGhost = ghosts[Math.min(focusIdx, ghosts.length - 1)];
    const lead = activeGhost.model.group;
    const fwd = new THREE.Vector3(1, 0, 0).applyQuaternion(lead.quaternion);
    const up = new THREE.Vector3(0, 0, 1).applyQuaternion(lead.quaternion);

    if (camMode === 'chase') {
      camera.up.set(0, 0, 1);
      const wantPos = lead.position.clone().addScaledVector(fwd, -5.8).add(new THREE.Vector3(0, 0, 1.9));
      smoothPos.lerp(wantPos, 1 - Math.exp(-6 * dt));
      smoothLook.lerp(lead.position.clone().addScaledVector(fwd, 3.0), 1 - Math.exp(-8 * dt));
      camera.position.copy(smoothPos);
      camera.lookAt(smoothLook);
    } else if (camMode === 'fpv') {
      camera.position.copy(lead.position).addScaledVector(fwd, 0.35);
      camera.up.copy(up);
      camera.lookAt(lead.position.clone().addScaledVector(fwd, 50));
    } else if (camMode === 'ground') {
      camera.up.set(0, 0, 1);
      camera.position.copy(PILOT_SPOT);
      camera.lookAt(lead.position);
    } else {
      camera.up.set(0, 0, 1);
      orbit.target.lerp(lead.position, 0.15);
      orbit.update();
    }

    // 1. Main viewport render
    renderer.setScissorTest(false);
    renderer.setViewport(0, 0, fullW, fullH);
    renderer.clear(true, true, true);
    world.update(camera, lead.position, [0, 0, 0], ts / 1000);
    renderer.render(scene, camera);

    // 2. Live 3D Nose Camera PiP render via WebGL scissor
    const canvasRect = canvas.getBoundingClientRect();
    const pipRect = camViewport.getBoundingClientRect();
    const vx = Math.round(pipRect.left - canvasRect.left);
    const vy = Math.round(canvasRect.bottom - pipRect.bottom);
    const vw = Math.round(pipRect.width);
    const vh = Math.round(pipRect.height);

    if (vw > 10 && vh > 10) {
      noseCam.aspect = vw / vh;
      noseCam.updateProjectionMatrix();
      noseCam.position.copy(lead.position).addScaledVector(fwd, 0.36);
      noseCam.up.copy(up);
      noseCam.lookAt(lead.position.clone().addScaledVector(fwd, 60));

      const prevVis = lead.visible;
      const prevTagVis = activeGhost.tag.visible;
      lead.visible = false;
      activeGhost.tag.visible = false;

      renderer.setScissorTest(true);
      renderer.setViewport(vx, vy, vw, vh);
      renderer.setScissor(vx, vy, vw, vh);
      renderer.clear(true, true, true);
      world.update(noseCam, lead.position, [0, 0, 0], ts / 1000);
      renderer.render(scene, noseCam);
      renderer.setScissorTest(false);

      lead.visible = prevVis;
      activeGhost.tag.visible = prevTagVis;
    }

    // 3. Transparent YOLO HUD overlay
    drawNoseHudOverlay(activeGhost, simTime);
  }
}

initUI();
requestAnimationFrame(animate);
