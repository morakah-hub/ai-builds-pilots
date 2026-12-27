// AWRAS in 3D: a parametric, animated model plus a loader for your own CAD mesh.
//
// Body frame matches the physics: x forward, y left, z up, metres, origin at the
// CG. Dimensions were measured on the Onshape export (assets/awras.glb).
import * as THREE from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';

const CG_AFT = 0.0675;                    // CG behind the wing root leading edge
const HALF_SPAN = 0.425, ROOT_Y = 0.055;
const SWEEP = Math.tan(THREE.MathUtils.degToRad(15.84));
const TE = [[0, 0.350], [0.055, 0.350], [0.146, 0.324], [0.394, 0.2525], [0.425, 0.245]];
const ELEVON = { y0: 0.146, y1: 0.394, x0: 0.250, x1: 0.2153 };   // hinge line, aft of root LE
const MOTOR_Y = 0.100, PROP_X = -0.376, PROP_R = 0.0889;          // 7 inch, 3 blades
const LENS_X = 0.219;                                             // camera glass, ahead of root LE

// MH60 section measured on the CAD root rib: [x/c, upper z/c, lower z/c]
const MH60 = [[0, 0, 0], [0.004, 0.0098, -0.0072], [0.0125, 0.0172, -0.0121], [0.025, 0.0246, -0.0167], [0.05, 0.0360, -0.0227],
  [0.1, 0.0501, -0.0296], [0.15, 0.0580, -0.0332], [0.2, 0.0632, -0.0345], [0.25, 0.0658, -0.0346], [0.3, 0.0664, -0.0339],
  [0.35, 0.0654, -0.0327], [0.4, 0.0633, -0.0310], [0.45, 0.0600, -0.0290], [0.5, 0.0560, -0.0267], [0.55, 0.0508, -0.0244],
  [0.6, 0.0447, -0.0221], [0.65, 0.0379, -0.0198], [0.7, 0.0307, -0.0175], [0.75, 0.0234, -0.0150], [0.8, 0.0161, -0.0126],
  [0.85, 0.0094, -0.0102], [0.9, 0.0037, -0.0078], [0.95, -0.0004, -0.0053], [1, -0.0014, -0.0026]];

// Fuselage stations: [x ahead of root LE, half width, bottom z, top z]
const FUSELAGE = [[0.2060, 0.026, -0.0080, 0.0040], [0.2045, 0.033, -0.0120, 0.0075], [0.2000, 0.0385, -0.0165, 0.0105],
  [0.190, 0.0420, -0.0200, 0.0130], [0.175, 0.0448, -0.0220, 0.0160], [0.150, 0.0482, -0.0227, 0.0205], [0.100, 0.0531, -0.0227, 0.0288],
  [0.050, 0.0557, -0.0221, 0.0343], [0.000, 0.0562, -0.0207, 0.0347], [-0.050, 0.0558, -0.0170, 0.0302], [-0.100, 0.0552, -0.0145, 0.0268],
  [-0.200, 0.0550, -0.0128, 0.0234], [-0.300, 0.0550, -0.0120, 0.0203], [-0.345, 0.0545, -0.0118, 0.0184], [-0.350, 0.0520, -0.0100, 0.0165]];

const lerpTable = (table, x, col = 1) => {
  for (let i = 1; i < table.length; i++) {
    const [a, b] = [table[i - 1], table[i]];
    if (x <= b[0] || i === table.length - 1) {
      return a[col] + (b[col] - a[col]) * THREE.MathUtils.clamp((x - a[0]) / (b[0] - a[0]), 0, 1);
    }
  }
};
const leadingEdge = y => Math.max(0, y - ROOT_Y) * SWEEP;
const trailingEdge = y => lerpTable(TE, y);
const hinge = y => THREE.MathUtils.mapLinear(y, ELEVON.y0, ELEVON.y1, ELEVON.x0, ELEVON.x1);

/** Loft a surface through rows of [x, y, z, u, v] points. */
function loft(rows) {
  const n = rows[0].length, pos = [], uv = [], idx = [];
  for (const row of rows) for (const p of row) { pos.push(p[0], p[1], p[2]); uv.push(p[3] ?? 0, p[4] ?? 0); }
  for (let i = 0; i < rows.length - 1; i++) {
    for (let j = 0; j < n - 1; j++) {
      const a = i * n + j, b = a + 1, c = a + n, d = c + 1;
      idx.push(a, c, b, b, c, d);
    }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
  g.setIndex(idx);
  g.computeVertexNormals();
  return g;
}

/** Flat cap over a closed outline of [x, y, z]. */
function cap(outline) {
  const c = outline.reduce((s, p) => [s[0] + p[0], s[1] + p[1], s[2] + p[2]], [0, 0, 0]).map(v => v / outline.length);
  return loft([outline, outline.map(() => c)]);
}

// Livery UVs are the planform seen from above with the nose up.
const planUV = (aft, y) => [(HALF_SPAN - y) / (2 * HALF_SPAN), 1 - aft / 0.36];
const vertex = (aft, y, z) => [CG_AFT - aft, y, z, ...planUV(aft, y)];

/** Points along the wing skin at span station y, between two aft positions. */
function skin(y, side, from, to, upper) {
  const le = leadingEdge(y), chord = trailingEdge(y) - le, pts = [];
  for (let i = 0; i <= 26; i++) {
    const t = i / 26, f = (from + (to - from) * t * t - le) / chord;     // points bunch at the nose
    pts.push(vertex(le + f * chord, side * y, lerpTable(MH60, THREE.MathUtils.clamp(f, 0, 1), upper ? 1 : 2) * chord));
  }
  return pts;
}

function wingGeometry(side) {
  const top = [], bottom = [], edges = [];
  const panels = [[0.03, ELEVON.y0, false], [ELEVON.y0, ELEVON.y1, true], [ELEVON.y1, HALF_SPAN, false]];
  for (const [y0, y1, cut] of panels) {
    const rows = { top: [], bottom: [] };
    for (let i = 0; i <= 6; i++) {
      const y = y0 + (y1 - y0) * i / 6, end = cut ? hinge(y) - 0.0015 : trailingEdge(y);
      rows.top.push(skin(y, side, leadingEdge(y), end, true));
      rows.bottom.push(skin(y, side, leadingEdge(y), end, false));
    }
    top.push(loft(rows.top)); bottom.push(loft(rows.bottom));
    for (const k of [0, 6]) edges.push(cap([...rows.top[k], ...[...rows.bottom[k]].reverse()]));
    if (cut) edges.push(loft([rows.top.map(r => r.at(-1)), rows.bottom.map(r => r.at(-1))]));   // hinge face
  }
  // Rounded tip
  const tip = [];
  for (let i = 0; i <= 5; i++) {
    const a = i / 5 * Math.PI / 2;
    const up = skin(HALF_SPAN, side, leadingEdge(HALF_SPAN), trailingEdge(HALF_SPAN), true);
    const lo = skin(HALF_SPAN, side, leadingEdge(HALF_SPAN), trailingEdge(HALF_SPAN), false);
    tip.push([...up, ...lo.reverse()].map(p => [p[0], p[1] + side * 0.006 * Math.sin(a), p[2] * Math.cos(a), p[3], p[4]]));
  }
  top.push(loft(tip));
  return { top: mergeGeometries(top), bottom: mergeGeometries(bottom), edges: mergeGeometries(edges) };
}

function elevonGeometry(side) {
  const rows = { top: [], bottom: [] }, origin = [CG_AFT - ELEVON.x0, side * ELEVON.y0, 0];
  const local = p => [p[0] - origin[0], p[1] - origin[1], p[2] - origin[2], p[3], p[4]];
  for (let i = 0; i <= 6; i++) {
    const y = ELEVON.y0 + 0.0015 + (ELEVON.y1 - ELEVON.y0 - 0.003) * i / 6, h = hinge(y), te = trailingEdge(y);
    const apex = vertex(h + 0.0005, side * y, 0);                        // V-shaped nose, taped hinge
    rows.top.push([apex, ...skin(y, side, h + 0.006, te, true)].map(local));
    rows.bottom.push([apex, ...skin(y, side, h + 0.006, te, false)].map(local));
  }
  const ends = [0, 6].map(k => cap([...rows.top[k], ...[...rows.bottom[k]].reverse()]));
  return { top: loft(rows.top), bottom: loft(rows.bottom), edges: mergeGeometries(ends), origin };
}

function fuselageGeometry(from, to) {
  const table = [...FUSELAGE].reverse(), rows = [], steps = Math.max(3, Math.round((from - to) / 0.008));
  const xs = [];
  for (let i = 0; i <= steps; i++) xs.push(from + (to - from) * i / steps);
  for (const [x] of FUSELAGE) if (x < from && x > to) xs.push(x);
  for (const x of xs.sort((a, b) => b - a)) {
    const w = lerpTable(table, x, 1), lo = lerpTable(table, x, 2), hi = lerpTable(table, x, 3);
    const row = [], mid = (hi + lo) / 2, h = (hi - lo) / 2;
    for (let j = 0; j <= 40; j++) {
      const a = j / 40 * 2 * Math.PI, c = Math.cos(a), s = Math.sin(a), e = 2 / 4.2;       // superellipse
      row.push([CG_AFT + x, Math.sign(c) * Math.abs(c) ** e * w, mid + Math.sign(s) * Math.abs(s) ** e * h, j / 40, x]);
    }
    rows.push(row);
  }
  return rows;
}

function propBlades() {
  const blades = [];
  for (const flip of [0, 2 * Math.PI / 3, 4 * Math.PI / 3]) {
    const rows = [];
    for (let i = 0; i <= 12; i++) {
      const t = i / 12, r = 0.007 + t * (PROP_R - 0.007);
      const chord = 0.021 * Math.sin(Math.PI * Math.min(0.93, 0.22 + 0.78 * t) ** 0.8) + 0.004;
      const pitch = Math.atan2(0.127, 2 * Math.PI * Math.max(r, 0.02)), row = [];
      for (let j = 0; j <= 6; j++) {
        const c = (j / 6 - 0.45) * chord, camber = 0.0014 * Math.sin(Math.PI * j / 6);
        const p = new THREE.Vector3(c * Math.sin(pitch) + camber, r, c * Math.cos(pitch));
        p.applyAxisAngle(new THREE.Vector3(1, 0, 0), flip);
        row.push([p.x, p.y, p.z]);
      }
      rows.push(row);
    }
    blades.push(loft(rows));
  }
  return mergeGeometries(blades);
}

let blurTexture;
function propBlur() {
  if (blurTexture) return blurTexture;
  const c = document.createElement('canvas');
  c.width = c.height = 256;
  const g = c.getContext('2d');
  g.translate(128, 128);
  const ring = g.createRadialGradient(0, 0, 12, 0, 0, 126);
  ring.addColorStop(0, 'rgba(30,32,36,.75)'); ring.addColorStop(0.7, 'rgba(60,64,70,.34)');
  ring.addColorStop(0.93, 'rgba(70,74,80,.40)'); ring.addColorStop(0.95, 'rgba(255,255,255,.55)'); ring.addColorStop(1, 'rgba(255,255,255,0)');
  g.fillStyle = ring; g.beginPath(); g.arc(0, 0, 126, 0, 7); g.fill();
  g.globalCompositeOperation = 'destination-out';
  for (const a of [0.6, 0.6 + 2 * Math.PI / 3, 0.6 + 4 * Math.PI / 3]) { // soft gaps sell the rotation
    const gap = g.createConicGradient(a, 0, 0);
    gap.addColorStop(0, 'rgba(0,0,0,0)'); gap.addColorStop(0.12, 'rgba(0,0,0,.45)'); gap.addColorStop(0.24, 'rgba(0,0,0,0)');
    g.fillStyle = gap; g.beginPath(); g.arc(0, 0, 126, 0, 7); g.fill();
  }
  blurTexture = new THREE.CanvasTexture(c);
  blurTexture.userData.shared = true;                                    // one texture for every aircraft
  return blurTexture;
}

/** Paint the livery: a planform picture, nose up, as seen from above (or below). */
function livery(accent, below) {
  const W = 2048, H = 868, k = W / 0.85, c = document.createElement('canvas');
  c.width = W; c.height = H;
  const g = c.getContext('2d');
  const X = y => (HALF_SPAN - y) * k, Y = aft => aft / 0.36 * H;
  const poly = (pts, fill) => { g.fillStyle = fill; g.beginPath(); pts.forEach(([y, a], i) => g[i ? 'lineTo' : 'moveTo'](X(y), Y(a))); g.fill(); };
  const base = below ? '#2b3036' : '#f3f3ef', ink = '#23282e';
  g.fillStyle = base; g.fillRect(0, 0, W, H);
  for (const s of [1, -1]) {
    if (below) {                                                        // dark belly, bold bars: tells you which side you see
      poly([[s * 0.20, 0], [s * 0.255, 0], [s * 0.215, 0.36], [s * 0.16, 0.36]], '#f3f3ef');
      poly([[s * 0.285, 0], [s * 0.45, 0], [s * 0.45, 0.36], [s * 0.245, 0.36]], accent);
    } else {
      poly([[s * 0.325, 0], [s * 0.45, 0], [s * 0.45, 0.36], [s * 0.275, 0.36]], accent);
      poly([[s * 0.300, 0], [s * 0.314, 0], [s * 0.264, 0.36], [s * 0.250, 0.36]], ink);
      poly([[s * 0.05, 0], [s * 0.082, 0], [s * 0.066, 0.36], [s * 0.05, 0.36]], ink);
      const y0 = ELEVON.y0, y1 = ELEVON.y1;                             // elevon outline
      poly([[s * y0, ELEVON.x0], [s * y1, ELEVON.x1], [s * y1, 0.26], [s * y0, 0.33]], accent);
      g.strokeStyle = ink; g.lineWidth = 5;
      g.beginPath(); g.moveTo(X(s * y0), Y(ELEVON.x0)); g.lineTo(X(s * y1), Y(ELEVON.x1)); g.stroke();
    }
    g.strokeStyle = below ? 'rgba(255,255,255,.10)' : 'rgba(35,40,46,.16)'; g.lineWidth = 2;
    for (const y of [0.146, 0.24, 0.394]) { g.beginPath(); g.moveTo(X(s * y), 0); g.lineTo(X(s * y), H); g.stroke(); }
    g.beginPath(); g.moveTo(X(s * 0.055), Y(0.14)); g.lineTo(X(s * 0.425), Y(0.166)); g.stroke();    // spar
  }
  if (!below) {
    g.fillStyle = ink; g.textAlign = 'center'; g.textBaseline = 'middle';
    g.font = '700 104px "B612", sans-serif'; g.fillText('AWRAS', X(0.176), Y(0.135));
    g.font = '700 84px "B612 Mono", monospace'; g.fillText('1.3', X(-0.176), Y(0.135));
  }
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 8;
  return t;
}

const spin = (rpm, dt) => Math.min(rpm * 2 * Math.PI / 60, 46) * dt;     // capped: faster would only alias

/** Build the animated aircraft. Returns { group, update(state, dt), wingtips }. */
export function createAwras({ accent = '#ff6a1f' } = {}) {
  const group = new THREE.Group();
  const paint = (color, roughness = 0.5, extra = {}) => new THREE.MeshStandardMaterial({ color, roughness, side: THREE.DoubleSide, ...extra });
  const mat = {
    top: paint('#ffffff', 0.48, { map: livery(accent, false) }), bottom: paint('#ffffff', 0.55, { map: livery(accent, true) }),
    white: paint('#f3f3ef'), dark: paint('#2a2f35', 0.42), black: paint('#0b0d10', 0.3), accent: paint(accent, 0.45),
    metal: paint('#aeb4ba', 0.3, { metalness: 0.85 }), glass: paint('#0a1524', 0.04, { metalness: 0.4 }),
  };
  const add = (geometry, material, parent = group) => {
    const m = new THREE.Mesh(geometry, material);
    m.castShadow = m.receiveShadow = true;
    parent.add(m);
    return m;
  };

  // Wing and elevons
  const elevons = {};
  for (const [name, side] of [['L', 1], ['R', -1]]) {
    const w = wingGeometry(side);
    add(w.top, mat.top); add(w.bottom, mat.bottom); add(w.edges, mat.dark);
    const e = elevonGeometry(side), pivot = new THREE.Group();
    pivot.position.set(...e.origin);
    add(e.top, mat.top, pivot); add(e.bottom, mat.bottom, pivot); add(e.edges, mat.dark, pivot);
    group.add(pivot);
    // Hinge axis, always pointing towards +y. Trailing edge down is a negative turn about it.
    const axis = new THREE.Vector3(ELEVON.x0 - ELEVON.x1, side * (ELEVON.y1 - ELEVON.y0), 0).multiplyScalar(side).normalize();
    elevons[name] = { pivot, axis };
    const horn = add(new THREE.BoxGeometry(0.012, 0.002, 0.014), mat.black, pivot);
    horn.position.set(-0.010, side * 0.06, 0.010);
    const servo = add(new THREE.BoxGeometry(0.023, 0.012, 0.007), mat.black);
    servo.position.set(CG_AFT - 0.196, side * 0.206, 0.0125);
    const lamp = add(new THREE.SphereGeometry(0.0045, 12, 8), new THREE.MeshBasicMaterial({ color: side > 0 ? '#ff2a2a' : '#22ff66' }));
    lamp.position.set(CG_AFT - leadingEdge(HALF_SPAN) - 0.012, side * (HALF_SPAN + 0.002), 0.002);
    lamp.castShadow = false;
  }

  // Fuselage: dark nose, accent ring, white body
  for (const [from, to, m] of [[0.206, 0.112, mat.dark], [0.112, 0.098, mat.accent], [0.098, -0.300, mat.white], [-0.300, -0.350, mat.dark]]) {
    const rows = fuselageGeometry(from, to);
    add(loft(rows), m);
    if (from === 0.206) add(cap(rows[0]), m);
    if (to === -0.350) add(cap(rows.at(-1)), m);
  }
  const hatch = add(new THREE.BoxGeometry(0.115, 0.062, 0.0016), mat.dark);
  hatch.position.set(CG_AFT + 0.018, 0, 0.0352);
  const hatchBar = add(new THREE.BoxGeometry(0.012, 0.062, 0.0018), mat.accent);
  hatchBar.position.set(CG_AFT + 0.060, 0, 0.0354);
  const antenna = add(new THREE.CylinderGeometry(0.0013, 0.0013, 0.05, 6), mat.black);
  antenna.position.set(CG_AFT - 0.26, 0, 0.044); antenna.rotation.set(Math.PI / 2, 0, -0.5);

  // Pi camera in the nose
  const tube = (r0, r1, len, m, x, y = 0, z = 0, parent = group) => {
    const c = add(new THREE.CylinderGeometry(r1, r0, len, 28), m, parent);
    c.rotation.z = -Math.PI / 2; c.position.set(x, y, z);
    return c;
  };
  const cx = CG_AFT + LENS_X;
  const board = add(new THREE.BoxGeometry(0.008, 0.026, 0.017), mat.black); board.position.set(cx - 0.013, 0, -0.001);
  tube(0.0088, 0.0088, 0.013, mat.black, cx - 0.0065); tube(0.0092, 0.0092, 0.002, mat.metal, cx - 0.004); tube(0.0062, 0.0056, 0.001, mat.glass, cx + 0.0003);

  // Nacelles, props, dorsal and ventral fins
  const props = {}, blades = propBlades();
  for (const [name, side] of [['L', 1], ['R', -1]]) {
    const y = side * MOTOR_Y;
    tube(0.0145, 0.0085, 0.075, mat.dark, CG_AFT - 0.313, y, -0.0005);
    tube(0.0165, 0.0165, 0.012, mat.black, CG_AFT - 0.3565, y, -0.0005);
    tube(0.0170, 0.0170, 0.009, mat.accent, CG_AFT - 0.3672, y, -0.0005);
    const hub = new THREE.Group();
    hub.position.set(CG_AFT + PROP_X, y, -0.0005);
    tube(0.0050, 0.0072, 0.013, mat.metal, -0.001, 0, 0, hub);
    const bladeMat = paint('#1a1d21', 0.35, { transparent: true });
    const blade = add(blades, bladeMat, hub);
    if (side < 0) hub.scale.y = -1;                                      // counter-rotating pair
    const disc = new THREE.Mesh(new THREE.CircleGeometry(PROP_R, 48), new THREE.MeshBasicMaterial({ map: propBlur(), transparent: true, depthWrite: false, side: THREE.DoubleSide, opacity: 0 }));
    disc.rotation.y = Math.PI / 2;
    hub.add(disc);
    group.add(hub);
    props[name] = { hub, bladeMat, disc, side, blade };

    for (const up of [1, -1]) {
      const s = new THREE.Shape([[-0.226, 0], [-0.2705, 0.0875], [-0.274, 0.089], [-0.309, 0.089], [-0.311, 0.087], [-0.311, 0]].map(([x, z]) => new THREE.Vector2(CG_AFT + x, z)));
      const g = new THREE.ExtrudeGeometry(s, { depth: 0.0026, bevelEnabled: true, bevelSize: 0.0012, bevelThickness: 0.0012, bevelSegments: 2 });
      g.translate(0, 0, -0.0013); g.rotateX(up * Math.PI / 2);
      add(g, up > 0 ? mat.accent : mat.dark).position.set(0, y, 0);
      const flash = add(new THREE.BoxGeometry(0.036, 0.0056, 0.010), up > 0 ? mat.white : mat.accent);
      flash.position.set(CG_AFT - 0.290, y, up * 0.074);
    }
  }

  const update = ({ eL = 0, eR = 0, rpmL = 0, rpmR = 0 }, dt) => {
    elevons.L.pivot.quaternion.setFromAxisAngle(elevons.L.axis, -THREE.MathUtils.degToRad(eL));
    elevons.R.pivot.quaternion.setFromAxisAngle(elevons.R.axis, -THREE.MathUtils.degToRad(eR));
    for (const [k, rpm] of [['L', rpmL], ['R', rpmR]]) {
      const p = props[k], blur = THREE.MathUtils.smoothstep(rpm, 1200, 6500);
      p.hub.rotation.x += p.side * spin(rpm, dt);
      p.bladeMat.opacity = 1 - 0.78 * blur;
      p.disc.material.opacity = blur * 0.75;
    }
  };
  update({}, 0);
  return { group, update, wingtips: [new THREE.Vector3(CG_AFT - 0.2, HALF_SPAN, 0), new THREE.Vector3(CG_AFT - 0.2, -HALF_SPAN, 0)] };
}

/** Camera position for the nose view, body frame. */
export const LENS = new THREE.Vector3(CG_AFT + LENS_X + 0.004, 0, 0);

// ---------------------------------------------------------------------------
// CAD drop-in
// ---------------------------------------------------------------------------
/**
 * Load a .glb or .stl, scale it to the real span, orient it and place its CG.
 * GLB bodies whose names contain "elevon" or "prop" are animated.
 * Bodies are merged by material, which turns thousands of CAD faces into a few draw calls.
 */
export async function loadCad(url, span = 0.85) {
  const parts = [];                                                       // { geometry, color, name }
  if (/\.stl($|\?)/i.test(url)) {
    const { STLLoader } = await import('three/addons/loaders/STLLoader.js');
    const geometry = await new STLLoader().loadAsync(url);
    parts.push({ geometry, color: new THREE.Color('#dfe3e6'), name: '' });
  } else {
    const { GLTFLoader } = await import('three/addons/loaders/GLTFLoader.js');
    const { scene } = await new GLTFLoader().loadAsync(url);
    scene.updateMatrixWorld(true);
    scene.traverse(o => {
      if (!o.isMesh) return;
      const g = new THREE.BufferGeometry();
      for (const k of ['position', 'normal']) if (o.geometry.attributes[k]) g.setAttribute(k, o.geometry.attributes[k].clone());
      if (o.geometry.index) g.setIndex(o.geometry.index.clone());
      if (!g.attributes.normal) g.computeVertexNormals();
      g.applyMatrix4(o.matrixWorld);
      let name = '';
      for (let n = o; n; n = n.parent) name += ' ' + (n.name || '');
      parts.push({ geometry: g, color: o.material.color.clone(), name: name.toLowerCase() });
    });
  }
  if (!parts.length) throw new Error('the file contains no mesh');

  // Orientation: the span is the longest side, thickness the shortest. The nose
  // end is the narrower one (props and wing sit at the back).
  const box = new THREE.Box3();
  for (const p of parts) { p.geometry.computeBoundingBox(); box.union(p.geometry.boundingBox); }
  const size = box.getSize(new THREE.Vector3()).toArray(), centre = box.getCenter(new THREE.Vector3());
  const order = [0, 1, 2].sort((a, b) => size[b] - size[a]), [spanAxis, longAxis, upAxis] = order;
  const reach = [0, 0];
  for (const { geometry: { attributes: { position: a } } } of parts) {
    for (let i = 0; i < a.count; i++) {
      const p = [a.getX(i), a.getY(i), a.getZ(i)], l = (p[longAxis] - centre.getComponent(longAxis)) / size[longAxis];
      if (Math.abs(l) > 0.42) reach[+(l > 0)] = Math.max(reach[+(l > 0)], Math.abs(p[spanAxis] - centre.getComponent(spanAxis)));
    }
  }
  const unit = (axis, s) => new THREE.Vector3().setComponent(axis, s);
  const fwd = unit(longAxis, reach[1] < reach[0] ? 1 : -1), up = unit(upAxis, 1), left = up.clone().cross(fwd);
  const k = span / size[spanAxis];
  const toBody = new THREE.Matrix4().makeBasis(fwd, left, up).transpose().scale(new THREE.Vector3(k, k, k));
  toBody.multiply(new THREE.Matrix4().makeTranslation(-centre.x, -centre.y, -centre.z));
  const place = new THREE.Matrix4().makeTranslation(CG_AFT + (LENS_X - 0.3837) / 2, 0, 0.003);    // same overall length as the real one
  for (const p of parts) p.geometry.applyMatrix4(place.clone().multiply(toBody));

  // Sort bodies into static, elevon and prop groups
  const buckets = new Map();
  for (const p of parts) {
    p.geometry.computeBoundingBox();
    const side = p.geometry.boundingBox.getCenter(new THREE.Vector3()).y > 0 ? 'L' : 'R';
    let role = /elevon/.test(p.name) ? 'elevon' + side : /prop/.test(p.name) ? 'prop' + side : 'static';
    if (!p.geometry.index) role += ' raw';
    const key = role + p.color.getHexString();
    if (!buckets.has(key)) buckets.set(key, { role: role.split(' ')[0], color: p.color, list: [] });
    buckets.get(key).list.push(p.geometry);
  }
  const group = new THREE.Group(), nodes = {}, verts = {};
  for (const b of buckets.values()) {
    const g = mergeGeometries(b.list, false);
    b.list.forEach(x => x.dispose());
    const m = new THREE.Mesh(g, new THREE.MeshStandardMaterial({ color: b.color, roughness: 0.55, side: THREE.DoubleSide }));
    g.computeBoundingSphere();
    m.castShadow = g.boundingSphere.radius > 0.05;                        // tiny parts (screws, lens) can hold most of the triangles
    m.receiveShadow = true;
    if (b.role === 'static') { group.add(m); continue; }
    (nodes[b.role] ??= []).push(m);
    const a = g.attributes.position, v = verts[b.role] ??= [];
    for (let i = 0; i < a.count; i++) v.push(new THREE.Vector3().fromBufferAttribute(a, i));
  }
  const moving = {};
  for (const [role, meshes] of Object.entries(nodes)) {
    const v = verts[role], pivot = new THREE.Group(), side = role.endsWith('L') ? 1 : -1;
    let axis = new THREE.Vector3(1, 0, 0);
    if (role.startsWith('prop')) {
      for (const p of v) pivot.position.addScaledVector(p, 1 / v.length);
    } else {                                                              // hinge = foremost point at each end
      const ys = v.map(p => Math.abs(p.y)), lo = Math.min(...minmax(ys)), hi = Math.max(...minmax(ys)), front = [null, null];
      v.forEach((p, i) => {
        const e = ys[i] < lo + 0.05 * (hi - lo) ? 0 : ys[i] > hi - 0.05 * (hi - lo) ? 1 : -1;
        if (e >= 0 && (!front[e] || p.x > front[e].x)) front[e] = p;
      });
      pivot.position.copy(front[0]);
      axis = front[1].clone().sub(front[0]).multiplyScalar(side).normalize();
    }
    for (const m of meshes) { m.geometry.translate(-pivot.position.x, -pivot.position.y, -pivot.position.z); pivot.add(m); }
    group.add(pivot);
    moving[role] = { pivot, axis };
  }
  const update = ({ eL = 0, eR = 0, rpmL = 0, rpmR = 0 }, dt) => {
    for (const [role, deg] of [['elevonL', eL], ['elevonR', eR]]) moving[role]?.pivot.quaternion.setFromAxisAngle(moving[role].axis, -THREE.MathUtils.degToRad(deg));
    if (moving.propL) moving.propL.pivot.rotation.x += spin(rpmL, dt);
    if (moving.propR) moving.propR.pivot.rotation.x -= spin(rpmR, dt);
  };
  return { group, update, animated: Object.keys(moving).length > 0 };
}

function minmax(a) {
  let lo = Infinity, hi = -Infinity;
  for (const v of a) { if (v < lo) lo = v; if (v > hi) hi = v; }
  return [lo, hi];
}
