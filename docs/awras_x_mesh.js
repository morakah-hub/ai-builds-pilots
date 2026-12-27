// AWRAS-X: Sleek swept delta-canard twin-tail RC fighter mesh for the Laser-Tag Dogfight Arena.
// Body frame matches physics: x forward, y left, z up, metres, origin at CG.
import * as THREE from 'three';

function extrudeSymShape(pts2d, depth, mat) {
  const shape = new THREE.Shape();
  shape.moveTo(pts2d[0][0], pts2d[0][1]);
  for (let i = 1; i < pts2d.length; i++) shape.lineTo(pts2d[i][0], pts2d[i][1]);
  shape.closePath();
  const geo = new THREE.ExtrudeGeometry(shape, { depth, bevelEnabled: true, bevelThickness: 0.004, bevelSize: 0.004, bevelSegments: 2 });
  geo.translate(0, 0, -depth / 2);
  const mesh = new THREE.Mesh(geo, mat);
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  return mesh;
}

export function createAwrasX({ accent = '#38bdf8' } = {}) {
  const group = new THREE.Group();
  const bodyMat = new THREE.MeshStandardMaterial({ color: '#1e293b', roughness: 0.35, metalness: 0.45 });
  const trimMat = new THREE.MeshStandardMaterial({ color: accent, emissive: accent, emissiveIntensity: 0.35, roughness: 0.25, metalness: 0.3 });
  const canopyMat = new THREE.MeshStandardMaterial({ color: '#0f172a', emissive: accent, emissiveIntensity: 0.22, roughness: 0.08, metalness: 0.85 });
  const glowMat = new THREE.MeshBasicMaterial({ color: accent });

  // Needle-nose fuselage (along +x)
  const noseGeo = new THREE.ConeGeometry(0.052, 0.46, 12);
  noseGeo.rotateZ(-Math.PI / 2);
  noseGeo.scale(1, 0.72, 1.0);
  const nose = new THREE.Mesh(noseGeo, bodyMat);
  nose.position.set(0.28, 0, 0.005);
  nose.castShadow = true;
  group.add(nose);

  const midGeo = new THREE.BoxGeometry(0.46, 0.115, 0.058);
  const mid = new THREE.Mesh(midGeo, bodyMat);
  mid.position.set(-0.14, 0, 0.004);
  mid.castShadow = true;
  group.add(mid);

  // Tinted fighter canopy
  const canGeo = new THREE.SphereGeometry(0.048, 14, 10);
  canGeo.scale(2.6, 0.82, 0.65);
  const canopy = new THREE.Mesh(canGeo, canopyMat);
  canopy.position.set(0.14, 0, 0.036);
  group.add(canopy);

  // Nose laser-tag emitter lens
  const emitter = new THREE.Mesh(new THREE.SphereGeometry(0.016, 10, 8), glowMat);
  emitter.position.set(0.51, 0, 0.004);
  group.add(emitter);

  // Main swept delta wing (0.96 m span: y in [-0.48, +0.48])
  const wingPts = [
    [0.14, 0.05], [0.02, 0.24], [-0.18, 0.48], [-0.30, 0.48], [-0.34, 0.05],
    [-0.34, -0.05], [-0.30, -0.48], [-0.18, -0.48], [0.02, -0.24], [0.14, -0.05],
  ];
  group.add(extrudeSymShape(wingPts, 0.014, bodyMat));

  // Accent leading-edge stripes
  for (const s of [-1, 1]) {
    const stripePts = [[0.09, s * 0.07], [-0.17, s * 0.46], [-0.21, s * 0.46], [0.04, s * 0.07]];
    const st = extrudeSymShape(stripePts, 0.018, trimMat);
    group.add(st);
  }

  // Forward swept canards
  const canardPts = [
    [0.30, 0.04], [0.22, 0.19], [0.16, 0.19], [0.20, 0.04],
    [0.20, -0.04], [0.16, -0.19], [0.22, -0.19], [0.30, -0.04],
  ];
  const canards = extrudeSymShape(canardPts, 0.009, trimMat);
  canards.position.z = 0.012;
  group.add(canards);

  // Twin canted V-vertical tails
  const finShape = new THREE.Shape();
  finShape.moveTo(0.0, 0.0);
  finShape.lineTo(-0.16, 0.0);
  finShape.lineTo(-0.22, 0.135);
  finShape.lineTo(-0.12, 0.135);
  finShape.closePath();
  const finGeo = new THREE.ExtrudeGeometry(finShape, { depth: 0.008, bevelEnabled: false });
  finGeo.translate(0, 0, -0.004);
  for (const s of [-1, 1]) {
    const fin = new THREE.Mesh(finGeo, bodyMat);
    fin.rotation.x = Math.PI / 2 + s * 0.34;
    fin.position.set(-0.20, s * 0.095, 0.018);
    fin.castShadow = true;
    group.add(fin);
  }

  // Animated left & right elevons
  const elevonPivots = [];
  for (const s of [1, -1]) { // [0]=Left (+y), [1]=Right (-y)
    const piv = new THREE.Group();
    piv.position.set(-0.32, s * 0.25, 0.0);
    const blade = new THREE.Mesh(new THREE.BoxGeometry(0.065, 0.26, 0.009), trimMat);
    blade.position.x = -0.032;
    piv.add(blade);
    group.add(piv);
    elevonPivots.push(piv);
  }

  // Twin rear thruster nozzles + dynamic afterburner glow cones
  const burners = [];
  for (const s of [-1, 1]) {
    const noz = new THREE.Mesh(new THREE.CylinderGeometry(0.022, 0.028, 0.06, 12).rotateZ(Math.PI / 2), bodyMat);
    noz.position.set(-0.38, s * 0.046, 0.004);
    group.add(noz);

    const flame = new THREE.Mesh(
      new THREE.ConeGeometry(0.024, 0.20, 10).rotateZ(Math.PI / 2),
      new THREE.MeshBasicMaterial({ color: accent, transparent: true, opacity: 0.85 })
    );
    flame.position.set(-0.50, s * 0.046, 0.004);
    group.add(flame);
    burners.push(flame);
  }

  return {
    group,
    update({ eL = 0, eR = 0, rpmL = 0, rpmR = 0 } = {}) {
      elevonPivots[0].rotation.y = THREE.MathUtils.degToRad(eL);
      elevonPivots[1].rotation.y = THREE.MathUtils.degToRad(eR);
      const thr = THREE.MathUtils.clamp((rpmL + rpmR) / 38000, 0.15, 1.2);
      for (const f of burners) {
        f.scale.set(0.4 + 1.4 * thr, 0.7 + 0.4 * thr, 0.7 + 0.4 * thr);
      }
    },
  };
}
