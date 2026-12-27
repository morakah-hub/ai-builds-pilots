// Scenery: sky, terrain, airfield, trees, reference rings, plus the smoke-trail
// ribbon. World axes match the physics: x East, y North, z Up.
// The physics ground is flat everywhere; hills start 1.8 km out and are only visual.
import * as THREE from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';

export const SUN = new THREE.Vector3(-0.42, -0.62, 0.60).normalize();
const HAZE = new THREE.Color('#c3d8e8');
const FIELD = { w: 420, h: 150, cy: 22 };            // area covered by the painted airfield, m
export const RUNWAY = { length: 300, width: 14 };
export const PILOT_SPOT = new THREE.Vector3(0, -17, 1.75);

/** Small deterministic random generator, so the scenery never changes. */
function rng(seed) {
  return () => { seed = (seed + 0x6d2b79f5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}

const NOISE = /* glsl */`
  float hash(vec2 p){ p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
  float noise(vec2 p){ vec2 i = floor(p), f = fract(p); f = f*f*(3.-2.*f);
    return mix(mix(hash(i), hash(i+vec2(1,0)), f.x), mix(hash(i+vec2(0,1)), hash(i+vec2(1,1)), f.x), f.y); }
  float fbm(vec2 p){ float a = .5, s = 0.; for (int i = 0; i < 5; i++){ s += a*noise(p); p = mat2(1.6,1.2,-1.2,1.6)*p; a *= .5; } return s; }`;

function makeSky() {
  const m = new THREE.Mesh(new THREE.SphereGeometry(8000, 48, 24), new THREE.ShaderMaterial({
    side: THREE.BackSide, depthWrite: false, fog: false, toneMapped: false,
    uniforms: { sun: { value: SUN }, haze: { value: HAZE }, time: { value: 0 } },
    vertexShader: 'varying vec3 d; void main(){ d = position; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.); }',
    fragmentShader: `varying vec3 d; uniform vec3 sun, haze; uniform float time; ${NOISE}
      void main(){
        vec3 v = normalize(d); float h = max(v.z, 0.);
        vec3 c = mix(haze, vec3(.33,.58,.86), smoothstep(0., .32, h));
        c = mix(c, vec3(.11,.32,.68), smoothstep(.25, 1., h));
        float s = max(dot(v, sun), 0.);
        c += vec3(1.,.86,.62) * (.22*pow(s, 6.) + .35*pow(s, 60.));
        if (v.z > .015) {
          vec2 p = v.xy / (v.z + .09) * 1.7 + time * .0025;
          float n = fbm(p) , cover = smoothstep(.50, .78, n) * smoothstep(.015, .16, v.z);
          float lit = clamp((n - fbm(p + sun.xy * .22)) * 2.4 + .72, .45, 1.);
          c = mix(c, mix(vec3(.66,.73,.82), vec3(1.,.99,.96), lit), cover * .88);
        }
        c += vec3(1.,.95,.82) * smoothstep(.99955, .9998, s) * 3.;
        gl_FragColor = vec4(c, 1.);
        #include <colorspace_fragment>
      }`,
  }));
  m.frustumCulled = false; m.renderOrder = -10;
  return m;
}

/** Runway, taxiway and markings painted on one canvas and draped by the ground shader. */
function paintAirfield(anisotropy) {
  const k = 4096 / FIELD.w, c = document.createElement('canvas');
  c.width = 4096; c.height = Math.round(FIELD.h * k);
  const g = c.getContext('2d'), X = x => (x + FIELD.w / 2) * k, Y = y => (FIELD.h / 2 - (y - FIELD.cy)) * k;
  const rect = (x, y, w, h, fill) => { g.fillStyle = fill; g.fillRect(X(x - w / 2), Y(y + h / 2), w * k, h * k); };
  const L = RUNWAY.length, W = RUNWAY.width, asphalt = '#5c6064', white = '#eceae2', yellow = '#e0a92a', rnd = rng(4);
  const road = (path, w, stroke) => { g.strokeStyle = stroke; g.lineWidth = w * k; g.lineJoin = 'round'; g.lineCap = 'butt'; g.beginPath(); path.forEach(([x, y], i) => g[i ? 'lineTo' : 'moveTo'](X(x), Y(y))); g.stroke(); };
  const taxi = [[-138, 4], [-138, 22], [-130, 30], [130, 30], [138, 22], [138, 4]], link = [[0, 4], [0, 52]];

  // Paved areas, with a soft worn edge
  for (const [grow, col] of [[1.6, 'rgba(120,112,88,.45)'], [0.7, 'rgba(105,100,88,.8)'], [0, asphalt]]) {
    road(taxi, 6 + grow * 2, col); road(link, 6 + grow * 2, col);
    rect(0, 62, 90 + grow * 2, 26 + grow * 2, col); rect(0, 0, L + grow * 2, W + grow * 2, col);
  }
  // Patches, joints and tyre marks
  for (let i = 0; i < 70; i++) rect((rnd() - 0.5) * L, (rnd() - 0.5) * (W - 3), 2 + rnd() * 9, 1 + rnd() * 2.5, `rgba(${rnd() > 0.5 ? '40,43,46' : '130,132,132'},${0.05 + rnd() * 0.12})`);
  for (let x = -L / 2 + 10; x < L / 2; x += 10) rect(x, 0, 0.12, W, 'rgba(30,32,35,.35)');
  for (const e of [-1, 1]) for (let i = 0; i < 46; i++) rect(e * (L / 2 - 26 - rnd() * 40), (rnd() - 0.5) * 6, 6 + rnd() * 16, 0.18, 'rgba(18,19,21,.22)');

  // Markings
  for (const s of [-1, 1]) rect(0, s * (W / 2 - 0.45), L - 2, 0.35, white);
  for (let x = -96; x <= 96; x += 12) rect(x, 0, 7, 0.4, white);
  for (const e of [-1, 1]) {
    for (let i = 0; i < 8; i++) rect(e * (L / 2 - 6.5), (i - 3.5) * 1.55, 9, 0.8, white);
    for (const s of [-1, 1]) rect(e * (L / 2 - 46), s * 3, 12, 1.5, white);
    g.save(); g.translate(X(e * (L / 2 - 20)), Y(0)); g.rotate(e * -Math.PI / 2); g.fillStyle = white;
    g.font = `700 ${8.5 * k}px "B612", sans-serif`; g.textAlign = 'center'; g.textBaseline = 'middle';
    g.scale(0.8, 1); g.fillText(e < 0 ? '09' : '27', 0, 0); g.restore();
  }
  road(taxi, 0.22, yellow); road(link, 0.22, yellow);
  for (const x of [-138, 0, 138]) for (const d of [0, 0.7]) rect(x, W / 2 + 1.6 + d, 6, 0.28, yellow);
  for (let i = 0; i < 6; i++) { const x = -37.5 + i * 15; g.strokeStyle = yellow; g.lineWidth = 0.18 * k; g.strokeRect(X(x - 5), Y(72), 10 * k, 10 * k); }
  // Pilot line on the south side
  rect(0, -15, 24, 0.25, white); rect(0, -18, 24, 5, 'rgba(150,140,112,.55)');

  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = anisotropy;
  return t;
}

const hillHeight = (() => {
  const h = (x, y) => { const s = Math.sin(x * 127.1 + y * 311.7) * 43758.5453; return s - Math.floor(s); };
  const n = (x, y) => { const i = Math.floor(x), j = Math.floor(y), f = x - i, g = y - j, u = f * f * (3 - 2 * f), v = g * g * (3 - 2 * g);
    return (h(i, j) * (1 - u) + h(i + 1, j) * u) * (1 - v) + (h(i, j + 1) * (1 - u) + h(i + 1, j + 1) * u) * v; };
  return (x, y) => {
    const r = Math.hypot(x, y), rise = THREE.MathUtils.smoothstep(r, 1800, 5200);
    if (!rise) return 0;
    let s = 0, a = 0.55, k = 1 / 1500;
    for (let i = 0; i < 5; i++) { s += a * (1 - Math.abs(2 * n(x * k + 9, y * k + 4) - 1)); a *= 0.45; k *= 2.1; }
    return rise * s * 760;
  };
})();

function makeGround(anisotropy) {
  // Polar grid: fine near the field, coarse at the horizon
  const rings = 90, seg = 220, pos = [0, 0, 0], idx = [];
  for (let i = 1; i <= rings; i++) {
    const r = 9000 * (i / rings) ** 1.9;
    for (let j = 0; j < seg; j++) { const a = j / seg * 2 * Math.PI, x = r * Math.cos(a), y = r * Math.sin(a); pos.push(x, y, hillHeight(x, y)); }
  }
  for (let j = 0; j < seg; j++) idx.push(0, 1 + j, 1 + (j + 1) % seg);
  for (let i = 0; i < rings - 1; i++) for (let j = 0; j < seg; j++) {
    const a = 1 + i * seg + j, b = 1 + i * seg + (j + 1) % seg; idx.push(a, a + seg, b, b, a + seg, b + seg);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); g.setIndex(idx); g.computeVertexNormals();

  const mat = new THREE.MeshLambertMaterial({ color: '#ffffff' });
  const airfield = paintAirfield(anisotropy);
  mat.onBeforeCompile = s => {
    s.uniforms.airfield = { value: airfield };
    s.vertexShader = s.vertexShader.replace('#include <common>', '#include <common>\nvarying vec3 wp;')
      .replace('#include <begin_vertex>', '#include <begin_vertex>\nwp = (modelMatrix * vec4(position, 1.)).xyz;');
    s.fragmentShader = s.fragmentShader.replace('#include <common>', `#include <common>
      varying vec3 wp; uniform sampler2D airfield; ${NOISE}
      vec3 farmland(vec2 p){
        // Skewed rows of fields, each with its own crop colour and plough direction
        vec2 q = mat2(.96,.28,-.28,.96) * p / vec2(310., 210.); q.x += .37 * floor(q.y);
        vec2 id = floor(q), f = fract(q); float h = hash(id + 3.7), a = hash(id + 9.1) * 3.14;
        vec3 c = h < .30 ? vec3(.150,.245,.062) : h < .55 ? vec3(.215,.290,.085) : h < .74 ? vec3(.400,.355,.130) : h < .88 ? vec3(.110,.200,.070) : vec3(.270,.200,.110);
        float w = dot(p, vec2(cos(a), sin(a))), blur = fwidth(w);
        c *= 1. + .10 * sin(w * 1.1) * (1. - smoothstep(.6, 2.6, blur));
        vec2 e = min(f, 1. - f) * vec2(310., 210.); float hedge = 1. - smoothstep(2.5, 6., min(e.x, e.y) + 3. * noise(p * .3));
        return mix(c, vec3(.060,.115,.035), hedge * .8);
      }`)
      .replace('#include <color_fragment>', `#include <color_fragment>
        vec2 p = wp.xy; float px = length(fwidth(p));
        float fine = 1. - smoothstep(.05, .5, px), mid = 1. - smoothstep(.5, 5., px);
        vec3 grass = mix(vec3(.140,.250,.055), vec3(.225,.330,.090), fbm(p * .045));
        float mow = smoothstep(-.12, .12, sin(p.y * .5236)) * (1. - smoothstep(1., 6., px));
        grass *= 1. + .13 * (mow - .5);
        float inField = 1. - smoothstep(-6., 10., max(abs(p.x) - 236., abs(p.y - 22.) - 104.) + 8. * noise(p * .05));
        vec3 c = mix(farmland(p), grass, inField);
        c *= .84 + .32 * mix(.5, noise(p * .9), mid);
        c *= .74 + .52 * mix(.5, noise(p * 9.) * .6 + noise(p * 31.) * .4, fine);
        vec2 uv = (p - vec2(0., ${FIELD.cy}.)) / vec2(${FIELD.w}., ${FIELD.h}.) + .5;
        vec4 t = texture2D(airfield, clamp(uv, 0., 1.));
        t.a *= step(abs(uv.x - .5), .499) * step(abs(uv.y - .5), .499);
        vec3 paved = t.rgb / max(t.a, .001) * .92; paved *= .86 + .28 * mix(.5, noise(p * 14.) * .5 + noise(p * 47.) * .5, fine);
        c = mix(c, paved, t.a);
        float rock = smoothstep(120., 420., wp.z + 160. * fbm(p * .004));
        c = mix(c, mix(vec3(.085,.150,.060), vec3(.300,.290,.260), rock), smoothstep(8., 60., wp.z));
        diffuseColor.rgb = c;`);
  };
  const m = new THREE.Mesh(g, mat);
  m.receiveShadow = true;
  return m;
}

/** Tint a geometry with one vertex colour, then merge many into one draw call. */
function tint(g, color) {
  g = g.index ? g.toNonIndexed() : g;
  g.deleteAttribute('uv');
  const c = new THREE.Color(color), a = new Float32Array(g.attributes.position.count * 3);
  for (let i = 0; i < a.length; i += 3) { a[i] = c.r; a[i + 1] = c.g; a[i + 2] = c.b; }
  g.setAttribute('color', new THREE.BufferAttribute(a, 3));
  return g;
}
const box = (w, d, h, x, y, z, color, rot = 0) => tint(new THREE.BoxGeometry(w, d, h).rotateZ(rot).translate(x, y, z + h / 2), color);
const post = (r0, r1, h, x, y, z, color, n = 12) => tint(new THREE.CylinderGeometry(r1, r0, h, n).rotateX(Math.PI / 2).translate(x, y, z + h / 2), color);

function softDisc() {
  const c = document.createElement('canvas'); c.width = c.height = 64;
  const g = c.getContext('2d'), r = g.createRadialGradient(32, 32, 4, 32, 32, 32);
  r.addColorStop(0, 'rgba(8,14,6,.62)'); r.addColorStop(0.55, 'rgba(8,14,6,.42)'); r.addColorStop(1, 'rgba(8,14,6,0)');
  g.fillStyle = r; g.fillRect(0, 0, 64, 64);
  return new THREE.CanvasTexture(c);
}

function makeTrees(scene) {
  const rnd = rng(11), spots = [];
  const clear = (x, y) => Math.abs(x) > 262 || y > 128 || y < -84;
  const place = (x, y, s = 1) => { if (clear(x, y)) spots.push([x, y, s * (0.75 + rnd() * 0.6), rnd()]); };
  for (let i = 0; i < 46; i++) {                                          // copses
    const a = rnd() * 2 * Math.PI, r = 150 + 900 * rnd() ** 1.4, n = 6 + rnd() * 20, spread = 10 + rnd() * 26;
    for (let j = 0; j < n; j++) place(r * Math.cos(a) + (rnd() + rnd() - 1) * spread * 1.6, r * Math.sin(a) + (rnd() + rnd() - 1) * spread);
  }
  for (let x = -250; x <= 250; x += 8 + rnd() * 5) { place(x, 136 + rnd() * 8); if (rnd() > 0.55) place(x, -92 - rnd() * 10, 0.8); }
  for (let y = -80; y <= 130; y += 9 + rnd() * 6) { place(-272 - rnd() * 8, y); if (Math.abs(y) > 34) place(274 + rnd() * 8, y); }

  const blob = (r, x, y, z, color, sz = 1) => {
    const g = new THREE.IcosahedronGeometry(r, 1), p = g.attributes.position;
    for (let i = 0; i < p.count; i++) { const k = 1 + 0.16 * Math.sin(p.getX(i) * 5.1 + p.getY(i) * 7.7 + p.getZ(i) * 6.3); p.setXYZ(i, p.getX(i) * k, p.getY(i) * k, p.getZ(i) * k * sz); }
    g.computeVertexNormals();
    return tint(g.translate(x, y, z), color);
  };
  const broad = mergeGeometries([post(0.28, 0.16, 3.2, 0, 0, 0, '#5b4633', 7), blob(2.3, 0, 0, 5.0, '#4d7030', 0.95), blob(1.6, 1.2, 0.6, 4.1, '#42642a'), blob(1.5, -1.1, -0.7, 4.4, '#557a35'), blob(1.4, 0.1, 0.3, 6.8, '#5f8a3b')]);
  const cone = (r, h, z, c) => tint(new THREE.ConeGeometry(r, h, 9).rotateX(Math.PI / 2).translate(0, 0, z + h / 2), c);
  const pine = mergeGeometries([post(0.2, 0.14, 1.6, 0, 0, 0, '#4a3a2b', 7), cone(2.0, 3.6, 1.2, '#2c4d2b'), cone(1.55, 3.2, 3.2, '#325731'), cone(1.0, 2.9, 5.3, '#3a6338')]);
  const material = new THREE.MeshLambertMaterial({ vertexColors: true, flatShading: true });
  const kinds = [[broad, spots.filter(s => s[3] < 0.62)], [pine, spots.filter(s => s[3] >= 0.62)]];
  const m = new THREE.Matrix4(), q = new THREE.Quaternion(), up = new THREE.Vector3(0, 0, 1), col = new THREE.Color();
  for (const [g, list] of kinds) {
    const inst = new THREE.InstancedMesh(g, material, list.length);
    list.forEach(([x, y, s, r], i) => {
      inst.setMatrixAt(i, m.compose(new THREE.Vector3(x, y, -0.05), q.setFromAxisAngle(up, r * 40), new THREE.Vector3(s, s, s * (0.9 + 0.3 * ((r * 7) % 1)))));
      inst.setColorAt(i, col.setHSL(0.24 + 0.05 * ((r * 13) % 1), 0.12, 0.80 + 0.16 * ((r * 29) % 1)));
    });
    inst.frustumCulled = false;
    scene.add(inst);
  }
  // Baked shadows, stretched away from the sun
  const shade = new THREE.InstancedMesh(new THREE.PlaneGeometry(1, 1), new THREE.MeshBasicMaterial({ map: softDisc(), transparent: true, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -4, polygonOffsetUnits: -40 }), spots.length);
  const dir = Math.atan2(-SUN.y, -SUN.x), len = Math.hypot(SUN.x, SUN.y) / SUN.z;
  spots.forEach(([x, y, s], i) => { const d = 3.4 * s * len; shade.setMatrixAt(i, m.compose(new THREE.Vector3(x + Math.cos(dir) * d, y + Math.sin(dir) * d, 0.05), q.setFromAxisAngle(up, dir), new THREE.Vector3(10.5 * s, 5.6 * s, 1))); });
  shade.frustumCulled = false;
  scene.add(shade);
}

function makeStructures(scene) {
  const g = [];
  // Hangar and clubhouse, north of the apron
  g.push(box(26, 16, 5.2, -24, 88, 0, '#dcdfe0'), box(20, 0.3, 4.4, -24, 79.9, 0, '#3d4852'));
  for (let i = 0; i < 9; i++) g.push(box(0.12, 0.34, 4.4, -33.2 + i * 2.3, 79.86, 0, '#566370'));
  for (let i = 0; i < 14; i++) { const a = Math.PI * i / 13, b = Math.PI * (i + 1) / 13; if (i < 13) { const y = 8 * (Math.cos(a) + Math.cos(b)) / 2, z = 5.2 + 3.2 * (Math.sin(a) + Math.sin(b)) / 2, l = Math.hypot(8 * (Math.cos(a) - Math.cos(b)), 3.2 * (Math.sin(b) - Math.sin(a))); g.push(tint(new THREE.BoxGeometry(26.6, l + 0.1, 0.2).rotateX(-Math.atan2(3.2 * (Math.sin(b) - Math.sin(a)), 8 * (Math.cos(a) - Math.cos(b)))).translate(-24, 88 + y, z), i % 2 ? '#c4552a' : '#cf5f32')); } }
  g.push(box(14, 8, 3.2, 16, 86, 0, '#e9e4d6'), box(15.4, 9.6, 0.35, 16, 85.6, 3.2, '#4b5259'), box(5, 0.2, 1.5, 13, 81.95, 1, '#35566e'), box(1.4, 0.2, 2.3, 19.5, 81.95, 0, '#6b4a34'));
  g.push(box(3.4, 3.4, 9, 36, 88, 0, '#e6e3da'), box(4.6, 4.6, 2.3, 36, 88, 9, '#3c5a6d'), box(5.2, 5.2, 0.4, 36, 88, 11.3, '#c4552a'));
  // Pilot station: safety fence, start tables, bench
  for (let i = 0; i <= 8; i++) g.push(post(0.035, 0.035, 1.05, -12 + i * 3, -13.6, 0, '#d8dadb', 8));
  for (const z of [0.5, 0.98]) g.push(box(24, 0.04, 0.05, 0, -13.6, z, '#c4552a'));
  for (const x of [-9, 9]) g.push(box(1.8, 0.75, 0.06, x, -19.5, 0.8, '#b98f5c'), box(0.08, 0.6, 0.8, x - 0.75, -19.5, 0, '#6c727a'), box(0.08, 0.6, 0.8, x + 0.75, -19.5, 0, '#6c727a'));
  // Runway edge lights
  for (let x = -150; x <= 150; x += 25) for (const s of [-1, 1]) g.push(post(0.09, 0.07, 0.24, x, s * 7.7, 0, '#f0efe8', 8));
  // Race pylons, 14 m, banded
  for (const [x, y] of [[-100, 40], [0, 100], [100, 40]]) for (let i = 0; i < 7; i++) g.push(post(0.62 - i * 0.06, 0.56 - i * 0.06, 2, x, y, i * 2, i % 2 ? '#f4f2ec' : '#d3402c', 14));
  const solid = new THREE.Mesh(mergeGeometries(g), new THREE.MeshLambertMaterial({ vertexColors: true }));
  solid.receiveShadow = true;
  scene.add(solid);

  // Windsock
  const mast = new THREE.Mesh(post(0.07, 0.04, 6, 0, 0, 0, '#e8e8e4'), solid.material);
  mast.position.set(-34, -15, 0);
  const sock = new THREE.Group(), segments = [];
  sock.position.set(-34, -15, 5.8);
  for (let i = 0; i < 5; i++) {
    const s = new THREE.Mesh(new THREE.CylinderGeometry(0.42 - 0.055 * (i + 1), 0.42 - 0.055 * i, 0.55, 16, 1, true).rotateZ(-Math.PI / 2).translate(0.275, 0, 0), new THREE.MeshLambertMaterial({ color: i % 2 ? '#ffffff' : '#ff6a1f', side: THREE.DoubleSide }));
    if (i) { s.position.x = 0.55; segments[i - 1].add(s); } else sock.add(s);
    segments.push(s);
  }
  scene.add(mast, sock);
  return { sock, segments };
}

/** Name tag with a constant size on screen, pinned just above a ghost. */
export function nameTag(text, color) {
  const c = document.createElement('canvas'), g = c.getContext('2d'), font = '700 30px "B612", sans-serif';
  g.font = font;
  c.width = Math.ceil(g.measureText(text).width) + 36; c.height = 74;
  g.font = font; g.textAlign = 'center'; g.textBaseline = 'middle';
  g.fillStyle = 'rgba(15,21,27,.82)'; g.beginPath(); g.roundRect(0, 0, c.width, 50, 9); g.fill();
  g.fillStyle = color; g.beginPath(); g.moveTo(c.width / 2 - 11, 52); g.lineTo(c.width / 2 + 11, 52); g.lineTo(c.width / 2, 70); g.fill();
  g.fillText(text, c.width / 2, 27);
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: new THREE.CanvasTexture(c), sizeAttenuation: false, depthTest: false, transparent: true, fog: false, toneMapped: false }));
  s.center.set(0.5, 0); s.renderOrder = 5; s.userData.aspect = c.width / c.height;
  return s;
}

/** The two-rail bungee catapult. `c` comes from /api/config. */
export function createCatapult(c) {
  const group = new THREE.Group(), wood = '#c9a26c', parts = [], tilt = -c.angle;
  const rail = g => g.rotateY(tilt).translate(c.x, c.y, c.z);
  for (const s of [-1, 1]) {
    parts.push(rail(tint(new THREE.BoxGeometry(c.rail + 0.35, 0.09, 0.04).translate(c.rail / 2 - 0.17, s * 0.23, -0.075), wood)));
    const x = c.x + (c.rail - 0.15) * Math.cos(c.angle), h = c.z + (c.rail - 0.15) * Math.sin(c.angle) - 0.10;
    parts.push(post(0.008, 0.008, h, x, c.y + s * 0.23, 0, '#3a3d40', 8));
  }
  parts.push(post(0.02, 0.02, 0.25, c.x + c.stake, c.y, 0, '#3a3d40', 8));
  const mesh = new THREE.Mesh(mergeGeometries(parts), new THREE.MeshLambertMaterial({ vertexColors: true }));
  mesh.castShadow = mesh.receiveShadow = true;
  const cord = new THREE.Mesh(new THREE.CylinderGeometry(0.006, 0.006, 1, 6).translate(0, 0.5, 0), new THREE.MeshLambertMaterial({ color: '#1c1e20' }));
  group.add(mesh, cord);
  const stake = new THREE.Vector3(c.x + c.stake, c.y, 0.2), dir = new THREE.Vector3(), yAxis = new THREE.Vector3(0, 1, 0);
  /** Stretch the cord from the stake to the aircraft while it is hooked on. */
  group.userData.hook = (p, attached) => {
    cord.visible = attached;
    if (!attached) return;
    dir.copy(p).sub(stake);
    cord.position.copy(stake); cord.scale.y = dir.length(); cord.quaternion.setFromUnitVectors(yAxis, dir.normalize());
  };
  return group;
}

function label(text) {
  const c = document.createElement('canvas'); c.width = 256; c.height = 96;
  const g = c.getContext('2d'); g.font = '700 58px "B612 Mono", monospace'; g.textAlign = 'center'; g.textBaseline = 'middle';
  g.lineWidth = 10; g.strokeStyle = 'rgba(16,28,40,.55)'; g.strokeText(text, 128, 48); g.fillStyle = '#fff'; g.fillText(text, 128, 48);
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: new THREE.CanvasTexture(c), transparent: true, depthWrite: false, fog: false }));
  s.scale.set(16, 6, 1);
  return s;
}

function makeRings() {
  const group = new THREE.Group();
  for (const [z, color] of [[25, '#ffffff'], [50, '#ffe2a6'], [100, '#ffb488']]) {
    const ring = new THREE.Mesh(new THREE.TorusGeometry(165, 0.16, 6, 180), new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.55, fog: false }));
    ring.position.set(0, 40, z);
    group.add(ring);
    for (let i = 0; i < 4; i++) { const a = i * Math.PI / 2 + 0.3, l = label(`${z} m`); l.position.set(165 * Math.cos(a), 40 + 165 * Math.sin(a), z + 5); group.add(l); }
  }
  return group;
}

export function createWorld(renderer) {
  const scene = new THREE.Scene();
  scene.fog = new THREE.FogExp2(HAZE, 0.00026);
  const sky = makeSky();
  scene.add(sky, makeGround(renderer.capabilities.getMaxAnisotropy()));
  makeTrees(scene);
  const wind = makeStructures(scene), rings = makeRings();
  scene.add(rings);

  const sun = new THREE.DirectionalLight('#fff1da', 3.0);
  sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048);
  Object.assign(sun.shadow.camera, { left: -9, right: 9, top: 9, bottom: -9, near: 1, far: 900 });
  sun.shadow.bias = -0.0002; sun.shadow.normalBias = 0.004;
  scene.add(sun, sun.target, new THREE.HemisphereLight('#bcd8f5', '#a9a88c', 1.7));

  // Soft sky reflections on the aircraft
  const pmrem = new THREE.PMREMGenerator(renderer), env = new THREE.Scene(), envSky = makeSky();
  env.add(envSky, new THREE.Mesh(new THREE.CircleGeometry(7000, 32).translate(0, 0, -400), new THREE.MeshBasicMaterial({ color: '#93a06a' })));
  scene.environment = pmrem.fromScene(env, 0.02, 1, 9000).texture;
  scene.environmentIntensity = 0.45;

  const w = new THREE.Vector3();
  return {
    scene, rings,
    /** focus: point the shadow map follows; wind: [east, north, up] in m/s */
    update(camera, focus, windNow, time) {
      sky.position.copy(camera.position);
      sky.material.uniforms.time.value = time;
      sun.target.position.copy(focus);
      sun.position.copy(focus).addScaledVector(SUN, 40);
      w.set(...windNow);
      const speed = Math.hypot(w.x, w.y);
      if (speed > 0.2) wind.sock.rotation.z = Math.atan2(w.y, w.x);
      const droop = THREE.MathUtils.lerp(1.35, 0.06, Math.min(1, speed / 7));
      wind.segments.forEach((s, i) => { s.rotation.y = (i ? 0.10 : 0.6) * droop * 1.4 + 0.05 * Math.sin(time * (5 + speed) + i) * Math.min(1, speed / 3); });
    },
  };
}

/** Camera-facing ribbon that widens and fades like smoke. */
export class Trail {
  constructor(color, points = 320, width = 1) {
    this.n = points; this.data = [];
    const g = this.geometry = new THREE.BufferGeometry();
    this.pos = new Float32Array(points * 6); this.dir = new Float32Array(points * 6); this.info = new Float32Array(points * 4);
    const idx = [];
    for (let i = 0; i < points; i++) {
      this.info[i * 4] = -1; this.info[i * 4 + 2] = 1;
      if (i) { const a = (i - 1) * 2; idx.push(a, a + 1, a + 2, a + 2, a + 1, a + 3); }
    }
    g.setAttribute('position', new THREE.BufferAttribute(this.pos, 3).setUsage(THREE.DynamicDrawUsage));
    g.setAttribute('dir', new THREE.BufferAttribute(this.dir, 3).setUsage(THREE.DynamicDrawUsage));
    g.setAttribute('info', new THREE.BufferAttribute(this.info, 2).setUsage(THREE.DynamicDrawUsage));   // side, age 0..1
    g.setIndex(idx);
    this.mesh = new THREE.Mesh(g, new THREE.ShaderMaterial({
      transparent: true, depthWrite: false, side: THREE.DoubleSide, uniforms: { color: { value: new THREE.Color(color) }, width: { value: width } },
      vertexShader: `attribute vec3 dir; attribute vec2 info; varying vec2 v; uniform float width;
        void main(){ v = info; vec4 p = viewMatrix * vec4(position, 1.); vec3 d = normalize((viewMatrix * vec4(dir, 0.)).xyz + 1e-5);
          vec3 s = cross(d, normalize(p.xyz)); float l = length(s); p.xyz += (l > .01 ? s / l : vec3(1., 0., 0.)) * info.x * width * (.014 + .26 * sqrt(info.y));
          gl_Position = projectionMatrix * p; }`,
      fragmentShader: `varying vec2 v; uniform vec3 color;
        void main(){ float a = (1. - v.x * v.x) * pow(1. - v.y, 1.3) * .72;
          gl_FragColor = vec4(mix(color, vec3(1.), .30 + .45 * v.y), a);
          #include <colorspace_fragment>
        }`,
    }));
    this.mesh.frustumCulled = false;
  }
  clear() { this.data.length = 0; this._write(); }
  /**
   * Newest point first. The head follows `p` exactly; behind it, points are laid
   * every half metre, so the trail looks the same at any frame rate. A jump of
   * more than 20 m (reset, replay scrub) starts a new trail.
   */
  push(p) {
    const { data } = this;
    if (data.length && data[0].distanceToSquared(p) > 400) data.length = 0;
    if (data.length < 2) { data.unshift(p.clone()); if (data.length === 2) this._write(); return; }
    data[0].copy(p);
    const from = data[1].clone(), steps = Math.floor(from.distanceTo(p) / 0.5);
    for (let k = 1; k <= steps; k++) data.splice(1, 0, from.clone().lerp(p, 0.5 * k / from.distanceTo(p)));
    if (data.length > this.n) data.length = this.n;
    this._write();
  }
  _write() {
    const { pos, dir, info, data, n } = this;
    for (let i = 0; i < data.length; i++) {
      const p = data[i], a = data[Math.max(0, i - 1)], b = data[Math.min(data.length - 1, i + 1)];
      for (let s = 0; s < 2; s++) {
        const k = (i * 2 + s) * 3;
        pos[k] = p.x; pos[k + 1] = p.y; pos[k + 2] = p.z;
        dir[k] = a.x - b.x; dir[k + 1] = a.y - b.y; dir[k + 2] = a.z - b.z;
        info[(i * 2 + s) * 2 + 1] = i / n;
      }
    }
    this.geometry.setDrawRange(0, Math.max(0, data.length - 1) * 6);
    for (const k of ['position', 'dir', 'info']) this.geometry.attributes[k].needsUpdate = true;
  }
}
