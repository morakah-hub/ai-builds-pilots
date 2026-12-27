// AWRAS viewer: connects to the simulator, draws the world, handles the UI.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { createAwras, loadCad, LENS } from './awras_mesh.js';
import { createWorld, createCatapult, Trail, PILOT_SPOT } from './world.js';
import { Controls, FUNCTIONS } from './gamepad.js';
import { Hud } from './hud.js';
import { ReplayStage, blend } from './replay.js';

const $ = s => document.querySelector(s), $$ = s => [...document.querySelectorAll(s)];
const UP = new THREE.Vector3(0, 0, 1);
const CAMERAS = ['chase', 'fpv', 'ground', 'orbit'];
const FPV_HFOV = 66;                                   // Pi Camera Module 3
const INTERP_DELAY = 0.030;                            // s behind the newest packet, hides network jitter

// --- Renderer ---------------------------------------------------------------
THREE.Object3D.DEFAULT_UP.copy(UP);                    // the whole scene is ENU, Z up
const renderer = new THREE.WebGLRenderer({ canvas: $('#view'), antialias: true, powerPreference: 'high-performance' });
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 0.92;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFShadowMap;
await Promise.all([document.fonts.load('700 20px "B612"'), document.fonts.load('700 20px "B612 Mono"'), document.fonts.load('400 20px "B612 Mono"')]).catch(() => {});

const world = createWorld(renderer), { scene } = world;
const camera = new THREE.PerspectiveCamera(60, 1, 0.08, 12000);
camera.position.set(-6, 0, 41);
const orbit = new OrbitControls(camera, renderer.domElement);
Object.assign(orbit, { enableDamping: true, dampingFactor: 0.08, minDistance: 0.7, maxDistance: 400, enablePan: false, enabled: false });

const hud = new Hud($('#hud'));
let pixelRatio = Math.min(devicePixelRatio, 2);
function resize() {
  renderer.setPixelRatio(pixelRatio);
  renderer.setSize(innerWidth, innerHeight, false);
  camera.aspect = innerWidth / innerHeight;
  hud.resize(innerWidth, innerHeight, Math.min(devicePixelRatio, 2));
}
addEventListener('resize', resize);
resize();

// --- Aircraft ---------------------------------------------------------------
const plane = new THREE.Group();
const parametric = createAwras();
plane.add(parametric.group);
scene.add(plane);
const trails = [new Trail('#ff8a4a'), new Trail('#ff8a4a')];
trails.forEach(t => scene.add(t.mesh));
const stage = new ReplayStage(scene);
let cad = null, mesh = 'parametric', cadUrl = null, catapult = null;

async function chooseMesh(kind) {
  if (kind === 'cad' && !cad) {
    toast('Loading CAD mesh');
    try { cad = await loadCad(cadUrl); cad.group.visible = false; plane.add(cad.group); toast(cad.animated ? 'CAD mesh loaded, elevons and props animated' : 'CAD mesh loaded'); } catch (e) { toast(`CAD mesh failed to load: ${e.message}`); return; }
  }
  mesh = kind;
  store.mesh = kind; saveStore();
  parametric.group.visible = kind === 'parametric';
  if (cad) cad.group.visible = kind === 'cad';
  press('#meshes', 'mesh', kind);
}

// --- Settings kept between visits --------------------------------------------
const store = { mesh: 'parametric', cam: 'chase', mode: 'direct', wind: 0, rings: true, start: 'air' };
try { Object.assign(store, JSON.parse(localStorage.getItem('awras.ui.v1')) || {}); } catch { /* defaults */ }
const saveStore = () => { try { localStorage.setItem('awras.ui.v1', JSON.stringify(store)); } catch { /* not persisted */ } };

// --- Link to the simulator ----------------------------------------------------
let ws, linked = false, packets = [], playT = 0, latest = null, started = false, paused = false, recording = false, everLinked = false;
const outbox = {};                                     // one-shot fields for the next control packet

function connect() {
  ws = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ws`);
  ws.onopen = () => { linked = true; packets = []; latest = null; Object.assign(outbox, { control_mode: store.mode, wind_level: store.wind, start: store.start }); };
  ws.onclose = () => { linked = false; recording = false; setTimeout(connect, 1000); };
  ws.onmessage = e => {
    const s = JSON.parse(e.data);
    if (s.saved) toast(`Saved to replays/${s.saved}.json`);
    if (latest && s.ep !== latest.ep) { packets = []; trails.forEach(t => t.clear()); chase.ready = false; }
    if (!latest || s.ep !== latest.ep) { playT = s.t; if (controls.source !== 'gamepad') controls.throttle = s.start_thr; }
    if (!packets.length || s.t > packets.at(-1).t) { packets.push(s); if (packets.length > 60) packets.shift(); }
    recording = s.rec;
    latest = s;
  };
}

/** The aircraft state to draw now: slightly in the past, between two packets. */
function liveState(dt) {
  if (!packets.length) return null;
  const target = packets.at(-1).t - INTERP_DELAY;
  playT += dt;
  playT += (target - playT) * (Math.abs(target - playT) > 0.15 ? 1 : 0.08);
  playT = Math.min(playT, packets.at(-1).t);
  let i = packets.length - 1;
  while (i > 0 && packets[i - 1].t > playT) i--;
  const b = packets[i], a = packets[Math.max(0, i - 1)];
  return a === b ? b : blend(a, b, THREE.MathUtils.clamp((playT - a.t) / (b.t - a.t), 0, 1));
}

// --- Input ------------------------------------------------------------------
const controls = new Controls(action => {
  if (action === 'input') started = true;
  else if (action === 'reset') reset();
  else if (action === 'pause') { if (stage.active) togglePlay(); else if (started) paused = !paused; }
  else if (action === 'camera') chooseCamera(CAMERAS[(CAMERAS.indexOf(cam) + 1) % CAMERAS.length]);
  else if (action === 'rings') { store.rings = world.rings.visible = !world.rings.visible; saveStore(); }
  else if (action === 'record') toggleRecord();
});
function reset() { if (stage.active) return; outbox.reset = true; paused = false; controls.stick = { roll: 0, pitch: 0 }; }
function toggleRecord() { if (!stage.active) outbox.record = !recording; }

let lastSent = 0;
function sendControls(now, stick) {
  if (!linked || ws.readyState !== 1 || now - lastSent < 13) return;
  lastSent = now;
  const flying = started && !paused && !stage.active;
  ws.send(JSON.stringify({ roll: +stick.roll.toFixed(4), pitch: +stick.pitch.toFixed(4), throttle: +stick.throttle.toFixed(4), pause: !flying, ...outbox }));
  for (const k in outbox) delete outbox[k];
}

// --- Cameras ----------------------------------------------------------------
let cam = 'chase';
const chase = { ready: false, pos: new THREE.Vector3(), dir: new THREE.Vector3(1, 0, 0), up: UP.clone() };
const look = new THREE.Matrix4(), vA = new THREE.Vector3(), vB = new THREE.Vector3(), vC = new THREE.Vector3(), orbitLast = new THREE.Vector3();

function chooseCamera(name) {
  cam = name; store.cam = name; saveStore();
  orbit.enabled = name === 'orbit';
  chase.ready = false;
  if (name === 'orbit') { const p = focusPosition(); camera.up.copy(UP); camera.position.copy(p).add(vA.set(-1.6, -1.5, 0.9)); orbit.target.copy(p); orbitLast.copy(p); }
  press('#cams', 'cam', name);
}
const focusBody = () => (stage.active ? stage.ghosts[stage.focus].model.group : plane);
const focusPosition = () => focusBody().position;

function setFov(v) { if (Math.abs(camera.fov - v) > 0.01 || camera.userData.aspect !== camera.aspect) { camera.fov = v; camera.userData.aspect = camera.aspect; camera.updateProjectionMatrix(); } }

function updateCamera(dt) {
  const body = focusBody(), p = body.position, q = body.quaternion;
  body.visible = true;
  if (cam === 'fpv') {
    setFov(2 * Math.atan(Math.tan(FPV_HFOV * Math.PI / 360) / camera.aspect) * 180 / Math.PI);
    camera.position.copy(LENS).applyQuaternion(q).add(p);
    vA.set(1, 0, 0).applyQuaternion(q).add(camera.position); vB.set(0, 0, 1).applyQuaternion(q);
    camera.quaternion.setFromRotationMatrix(look.lookAt(camera.position, vA, vB));
    body.visible = false;
  } else if (cam === 'ground') {
    camera.position.copy(PILOT_SPOT);
    const d = camera.position.distanceTo(p);
    setFov(THREE.MathUtils.clamp(2 * Math.atan(4.5 / d) * 180 / Math.PI, 4.5, 55));        // zoom so the aircraft stays readable
    camera.quaternion.setFromRotationMatrix(look.lookAt(camera.position, p, UP));
  } else if (cam === 'orbit') {
    setFov(50);
    camera.position.add(vA.copy(p).sub(orbitLast)); orbit.target.copy(p); orbitLast.copy(p);
    orbit.update();
  } else {
    setFov(58);
    vA.set(1, 0, 0).applyQuaternion(q); vB.set(0, 0, 1).applyQuaternion(q).lerp(UP, 0.55).normalize();
    if (!chase.ready) { chase.dir.copy(vA); chase.up.copy(vB); }
    chase.dir.lerp(vA, 1 - Math.exp(-dt * 5.5)).normalize();
    chase.up.lerp(vB, 1 - Math.exp(-dt * 5)).normalize();
    vC.copy(p).addScaledVector(chase.dir, -2.35).addScaledVector(chase.up, 0.62);
    chase.ready = true;
    if (vC.z < 0.25) vC.z = 0.25;
    camera.position.copy(vC);
    camera.quaternion.setFromRotationMatrix(look.lookAt(camera.position, vA.copy(p).addScaledVector(chase.dir, 3.2), chase.up));
  }
}

// --- UI ---------------------------------------------------------------------
function press(group, key, value) { for (const b of $$(`${group} button`)) b.setAttribute('aria-pressed', String(b.dataset[key] === String(value))); }
let toastTimer;
function toast(text) { const t = $('#toast'); t.textContent = text; t.hidden = false; clearTimeout(toastTimer); toastTimer = setTimeout(() => { t.hidden = true; }, 3200); }
function setText(el, text) { if (el.textContent !== text) el.textContent = text; }

for (const b of $$('#modes button')) b.onclick = () => { store.mode = outbox.control_mode = b.dataset.mode; saveStore(); };
for (const b of $$('#winds button')) b.onclick = () => { store.wind = outbox.wind_level = +b.dataset.wind; saveStore(); };
for (const b of $$('#meshes button')) b.onclick = () => chooseMesh(b.dataset.mesh);
for (const b of $$('#cams button')) b.onclick = () => chooseCamera(b.dataset.cam);
for (const b of $$('button')) b.addEventListener('click', () => b.blur());      // keep keys on the aircraft, not the button
$('#record').onclick = toggleRecord;
const drawers = { setup: $('#setup'), replays: $('#replays'), flight: $('#flight') };
function openDrawer(name) { for (const [k, el] of Object.entries(drawers)) el.hidden = k !== name || !el.hidden; if (!drawers.replays.hidden) listReplays(); }
$('#open-setup').onclick = () => openDrawer('setup');
$('#open-replays').onclick = () => openDrawer('replays');
$('#open-flight').onclick = () => openDrawer('flight');
const START_NOTES = {
  air: 'Trimmed at 16 m/s, 40 m up.',
  catapult: 'Two-rail bungee launch, 12 m/s. Throttle past half to go, and keep it high for the climb.',
  hand: 'Thrown at 3.3 m/s, measured from your launch video. Very hard: use full throttle.',
};
for (const b of $$('#starts button')) b.onclick = () => { store.start = outbox.start = b.dataset.start; paused = false; saveStore(); };

let bannerKey = '';
function banner(key) {
  if (key === bannerKey) return;
  bannerKey = key;
  const el = $('#banner');
  el.hidden = !key; el.className = key === 'crash' ? 'crash' : '';
  if (key === 'offline') el.innerHTML = everLinked ? '<h1>Lost the simulator</h1><p>Reconnecting. Check that the server is still running.</p>' : '<h1>Connecting to the simulator</h1>';
  if (key === 'landed') { el.className = 'landed'; el.innerHTML = '<h1>Landed</h1><p>Nice. Press R, or flip your reset switch, to fly again.</p>'; }
  if (key === 'launch') el.innerHTML = '<h1>Ready to launch</h1><p>Push the throttle past half to go.</p>';
  if (key === 'lower') el.innerHTML = '<h1>Lower the throttle</h1><p>Then push it past half to launch.</p>';
  if (key === 'crash') el.innerHTML = '<h1>Crashed</h1><p>Press R, or flip your reset switch, to fly again.</p>';
  if (key === 'paused') el.innerHTML = '<h1>Paused</h1><p>Press P to continue.</p>';
  if (key === 'ready') el.innerHTML = `<h1>Move a stick or press a flight key</h1><p>${START_NOTES[store.start]}</p>
    <dl><dt>W S</dt><dd>Nose down, nose up</dd><dt>A D</dt><dd>Roll left, right</dd><dt>↑ ↓</dt><dd>Throttle (or Shift, Ctrl)</dd><dt>C</dt><dd>Change camera</dd><dt>R P</dt><dd>Reset, pause</dd><dt>V G</dt><dd>Record, altitude rings</dd></dl>`;
}

// Controller drawer: built once per controller, then only the numbers move
let builtFor = '';
function buildSetup() {
  const pad = controls.pad, key = pad ? `${pad.id}|${pad.axes.length}|${pad.buttons.length}` : 'none';
  if (key === builtFor) return;
  builtFor = key;
  $('#pad-name').textContent = pad ? pad.id : 'No controller detected. Plug in the Zorro, choose "USB Joystick (HID)" on its screen, then move a stick all the way.';
  $('#auto-map').disabled = !pad;
  const el = (tag, props = {}, ...kids) => { const n = Object.assign(document.createElement(tag), props); n.append(...kids); return n; };
  const meter = () => el('div', { className: 'meter' }, el('i'));
  $('#outputs').replaceChildren(...['roll', 'pitch', 'throttle'].map(fn => {
    const inv = el('button', { textContent: 'Invert', onclick: () => controls.toggleInvert(fn) }); inv.dataset.fn = fn;
    return el('div', { className: 'row' }, el('span', { textContent: fn[0].toUpperCase() + fn.slice(1) }), meter(), el('span', { className: 'val' }), inv);
  }));
  $('#axes').replaceChildren(...(pad ? pad.axes.slice(0, 8) : []).map((_, i) => el('div', { className: 'axis' },
    el('div', { className: 'row' }, el('span', { textContent: `Axis ${i}` }), meter(), el('span', { className: 'val' })),
    el('div', { className: 'assign' }, ...FUNCTIONS.map(fn => { const b = el('button', { textContent: fn[0].toUpperCase() + fn.slice(1), onclick: () => controls.assignAxis(fn, i) }); b.dataset.fn = fn; return b; })))));
  $('#buttons').replaceChildren(...(pad ? pad.buttons : []).map((_, i) => el('button', { textContent: i, onclick: () => controls.assignButton(i) })));
}
function meterSet(row, v, text) {
  const i = row.querySelector('.meter i'); i.style.left = `${50 + Math.min(0, v) * 50}%`; i.style.width = `${Math.abs(v) * 50}%`;
  setText(row.querySelector('.val'), text ?? v.toFixed(2));
}
function updateSetup(stick) {
  if (drawers.setup.hidden) return;
  buildSetup();
  const { pad, map, saved } = controls, [r, p, t] = $('#outputs').children;
  meterSet(r, stick.roll); meterSet(p, stick.pitch); meterSet(t, stick.throttle * 2 - 1, `${Math.round(stick.throttle * 100)}%`);
  for (const b of $('#outputs').querySelectorAll('button')) b.setAttribute('aria-pressed', String(!!pad && map[b.dataset.fn].invert));
  if (pad) {
    [...$('#axes').children].forEach((row, i) => { meterSet(row, THREE.MathUtils.clamp(pad.axes[i], -1, 1)); for (const b of row.querySelectorAll('button')) b.setAttribute('aria-pressed', String(map[b.dataset.fn].axis === i)); });
    [...$('#buttons').children].forEach((b, i) => { b.classList.toggle('on', pad.buttons[i].pressed); b.classList.toggle('set', map.reset.button === i); });
  }
  const w = $('#wizard'), prompt = controls.wizardPrompt;
  w.hidden = !prompt; if (prompt) setText(w, prompt[1]);
  setText($('#dz-out'), `${(saved.deadzone * 100).toFixed(1)}%`); setText($('#ex-out'), `${Math.round(saved.expo * 100)}%`);
}
$('#auto-map').onclick = () => controls.startWizard();
$('#map-defaults').onclick = () => controls.resetMap();
$('#dz').value = controls.saved.deadzone; $('#dz').oninput = e => { controls.saved.deadzone = +e.target.value; controls.save(); };
$('#ex').value = controls.saved.expo; $('#ex').oninput = e => { controls.saved.expo = +e.target.value; controls.save(); };
$('#wup').checked = controls.saved.keyboardWUp; $('#wup').onchange = e => { controls.saved.keyboardWUp = e.target.checked; controls.save(); e.target.blur(); };

// Replays
let picked = [];
async function listReplays() {
  const list = $('#replay-list');
  let items = [];
  try { items = await (await fetch('/api/replays')).json(); } catch { list.textContent = 'Could not reach the server.'; return; }
  picked = picked.filter(id => items.some(i => i.id === id));
  list.replaceChildren(...items.map(it => {
    const row = document.createElement('label'); row.className = 'replay';
    const c = Object.assign(document.createElement('input'), { type: 'checkbox', checked: picked.includes(it.id) });
    const name = Object.assign(document.createElement('b'), { textContent: it.name }), info = Object.assign(document.createElement('small'), { textContent: `${it.duration.toFixed(0)} s${it.crashed ? ', crashed' : ''}` });
    c.onchange = () => {
      if (c.checked && picked.length >= 4) { c.checked = false; toast('Four flights at most'); return; }
      picked = c.checked ? [...picked, it.id] : picked.filter(x => x !== it.id);
      updatePick();
    };
    row.append(c, name, info);
    return row;
  }));
  if (!items.length) list.textContent = 'Nothing saved yet. Press Record while flying.';
  updatePick();
}
function updatePick() { const b = $('#replay-start'); b.disabled = !picked.length; b.textContent = picked.length > 1 ? `Watch ${picked.length} flights` : 'Watch'; }
$('#replay-start').onclick = async () => {
  try { await stage.load(picked); } catch (e) { toast(e.message); return; }
  if (!stage.active) { toast('Those files hold no flight data'); return; }
  openDrawer(null);
  if (recording) outbox.record = false;
  plane.visible = false; trails.forEach(t => { t.mesh.visible = false; });
  $('#stage').hidden = false; $('#scrub').max = stage.duration; $('#play').textContent = 'Pause'; stage.rate = 1; $('#rate').textContent = '1×';
  $('#telemetry tbody').replaceChildren(...stage.ghosts.map((g, i) => {
    const tr = document.createElement('tr'), td = document.createElement('td'), dot = document.createElement('i');
    dot.style.background = g.color; td.append(dot, g.name); tr.append(td, ...Array.from({ length: 5 }, () => document.createElement('td')));
    tr.onclick = () => { stage.focus = i; chooseCamera(cam); };
    return tr;
  }));
  chooseCamera(cam === 'fpv' ? 'chase' : cam);
};
function leaveReplay() { stage.clear(); plane.visible = true; trails.forEach(t => { t.mesh.visible = true; t.clear(); }); $('#stage').hidden = true; chooseCamera(cam); }
function togglePlay() { stage.playing = !stage.playing; $('#play').textContent = stage.playing ? 'Pause' : 'Play'; }
$('#play').onclick = togglePlay;
$('#leave').onclick = leaveReplay;
$('#scrub').oninput = e => stage.seek(+e.target.value);
$('#scrub').onchange = e => e.target.blur();
$('#rate').onclick = () => { const r = [0.25, 0.5, 1, 2, 4]; stage.rate = r[(r.indexOf(stage.rate) + 1) % r.length]; $('#rate').textContent = `${stage.rate}×`; };
function updateStage() {
  $('#scrub').value = stage.time;
  setText($('#clock'), `${stage.time.toFixed(1)} / ${stage.duration.toFixed(1)} s`);
  [...$('#telemetry tbody').children].forEach((tr, i) => {
    const g = stage.ghosts[i], s = g.state, cells = tr.children;
    tr.setAttribute('aria-selected', String(i === stage.focus));
    const values = g.done && g.crashed ? ['crashed', '', '', '', ''] : [s.v.toFixed(1), s.p[2].toFixed(1), s.aoa.toFixed(1), s.g.toFixed(1), Math.round(s.thr * 100)];
    values.forEach((v, k) => setText(cells[k + 1], String(v)));
  });
}

// --- Frame loop -------------------------------------------------------------
const euler = q => {                                     // same formulas as physics.euler_from_quat, degrees
  const [w, x, y, z] = q, d = 180 / Math.PI;
  return [Math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)) * d, -Math.asin(THREE.MathUtils.clamp(2 * (w * y - z * x), -1, 1)) * d, Math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)) * d];
};
let last = performance.now(), fps = 60, slow = 0, uiTick = 0;

function frame(now) {
  const dt = Math.min(0.1, (now - last) / 1000); last = now;
  fps += (1 / Math.max(dt, 1e-3) - fps) * 0.05;
  controls.mode = store.mode;
  const stick = controls.poll(dt);
  sendControls(now, stick);

  let shown = null;
  if (stage.active) { stage.update(dt, camera); shown = stage.ghosts[stage.focus].state; }
  else {
    shown = liveState(latest?.paused ? 0 : dt);
    if (shown) {
      plane.position.set(...shown.p); plane.quaternion.set(shown.q[1], shown.q[2], shown.q[3], shown.q[0]);
      const ended = latest.crashed || latest.landed, moving = latest.paused || ended ? 0 : dt;
      const model = { eL: shown.e[0], eR: shown.e[1], rpmL: ended ? 0 : shown.rpm[0], rpmR: ended ? 0 : shown.rpm[1] };
      if (catapult) { catapult.visible = latest.start === 'catapult'; catapult.userData.hook(plane.position, latest.tow); }
      (mesh === 'cad' && cad ? cad : parametric).update(model, moving);
      parametric.wingtips.forEach((w, i) => trails[i].push(vA.copy(w).applyQuaternion(plane.quaternion).add(plane.position)));
    }
  }
  updateCamera(dt);
  if (stage.active) for (const g of stage.ghosts) if (g !== stage.ghosts[stage.focus]) g.model.group.visible = true;
  world.update(camera, focusPosition(), latest?.wind ?? [0, 0, 0], now / 1000);
  renderer.render(scene, camera);

  if (shown) {
    const [roll, pitch, yaw] = euler(shown.q);
    hud.draw({ ...shown, alt: shown.p[2], eL: shown.e[0], eR: shown.e[1], roll, pitch, yaw, crashed: !stage.active && (latest.crashed || latest.landed || latest.waiting) }, { fov: cam === 'fpv' ? camera.fov : null, time: now / 1000 });
  }
  if (++uiTick % 3 === 0) updateUi(stick);

  // Drop the resolution if the GPU cannot keep up
  slow = fps < 45 ? slow + dt : 0;
  if (slow > 2.5 && pixelRatio > 0.75) { pixelRatio = Math.max(0.75, pixelRatio - 0.25); slow = 0; resize(); }
}

let highSince = 0;                                      // when the throttle was raised while waiting on the catapult
function updateUi(stick) {
  highSince = latest?.waiting && stick.throttle >= 0.5 ? highSince || performance.now() : 0;
  everLinked ||= !!latest;
  const link = $('#link');
  link.classList.toggle('up', linked);
  setText(link, linked ? `${Math.round(fps)} fps, ${{ gamepad: 'controller', keyboard: 'keyboard', none: 'no input yet' }[controls.source]}` : 'offline');
  if (latest) { press('#modes', 'mode', latest.mode); press('#winds', 'wind', latest.wind_level); press('#starts', 'start', latest.start); setText($('#start-note'), START_NOTES[latest.start]); }
  const rec = $('#record'); rec.setAttribute('aria-pressed', String(recording)); setText(rec, recording ? 'Stop recording' : 'Record'); rec.disabled = stage.active;
  updateSetup(stick);
  if (stage.active) { updateStage(); banner(''); }
  else banner(!linked || !latest ? 'offline' : latest.crashed ? 'crash' : latest.landed ? 'landed' : !started ? 'ready' : paused ? 'paused' : latest.waiting ? (highSince && performance.now() - highSince > 400 ? 'lower' : 'launch') : '');
}

// --- Start ------------------------------------------------------------------
connect();
chooseCamera(CAMERAS.includes(store.cam) ? store.cam : 'chase');
world.rings.visible = store.rings;
try {
  const cfg = await (await fetch('/api/config')).json();
  hud.stallDeg = cfg.alpha_stall_deg; hud.elevonMax = cfg.elevon_max_deg; cadUrl = cfg.cad;
  scene.add(catapult = createCatapult(cfg.catapult));
  catapult.visible = false;
} catch { /* the banner already says the server is unreachable */ }
$('#meshes').hidden = $('#meshes').previousElementSibling.hidden = !cadUrl;
chooseMesh(store.mesh === 'cad' && cadUrl ? 'cad' : 'parametric');
renderer.setAnimationLoop(frame);

// Handy in the browser console and for automated checks
window.awras = { controls, stage, camera, plane, renderer, scene, world, get state() { return latest; }, get fps() { return fps; }, chooseCamera, chooseMesh, frame };
