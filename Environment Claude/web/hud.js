// Flight instruments, drawn on one transparent canvas over the 3D view.
const INK = 'rgba(15,21,27,.74)', LINE = 'rgba(255,255,255,.16)', TEXT = '#f4f6f5', DIM = '#a9b7c0', ACCENT = '#ff7a33', WARN = '#ff3b30', GOOD = '#7fd6a0';
const NUM = '"B612 Mono", ui-monospace, monospace', LABEL = '"B612", system-ui, sans-serif';
const D2R = Math.PI / 180;

export class Hud {
  constructor(canvas) { this.canvas = canvas; this.g = canvas.getContext('2d'); this.stallDeg = 13; this.elevonMax = 25; }

  resize(w, h, dpr) {
    this.w = w; this.h = h;
    this.canvas.width = Math.round(w * dpr); this.canvas.height = Math.round(h * dpr);
    this.dpr = dpr;
  }

  text(s, x, y, size, color = TEXT, align = 'left', font = NUM, weight = 400) {
    const g = this.g;
    g.font = `${weight} ${size}px ${font}`; g.textAlign = align; g.textBaseline = 'alphabetic'; g.fillStyle = color;
    g.fillText(s, x, y);
  }

  /** s: { v, alt, vz, aoa, g, thr, eL, eR, roll, pitch, yaw, beta, stick, crashed }, fov: vertical FPV angle or null */
  draw(s, { fov = null, time = 0 } = {}) {
    const g = this.g;
    g.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    g.clearRect(0, 0, this.w, this.h);
    if (!s) return;
    this.stalled = s.aoa > this.stallDeg && !s.crashed;
    if (fov) this.ladder(s, fov);
    const W = 748, H = 132, k = Math.min(1, (this.w - 20) / W);
    this.stripTop = this.h - (H + 14) * k;
    g.save();
    g.translate(this.w / 2 - W * k / 2, this.stripTop); g.scale(k, k);
    g.fillStyle = INK; g.beginPath(); g.roundRect(0, 0, W, H, 10); g.fill();
    if (this.stalled && Math.floor(time * 6) % 2) { g.strokeStyle = WARN; g.lineWidth = 3; g.stroke(); }
    this.surfaces(s, 84, H / 2);
    this.speed(s, 184);
    fov ? this.compass(s, W / 2, H / 2, 54) : this.ball(s, W / 2, H / 2, 56);
    this.altitude(s, 448);
    this.gauges(s, 588, H);
    g.restore();
    if (this.stalled && Math.floor(time * 6) % 2) {
      g.fillStyle = WARN; g.beginPath(); g.roundRect(this.w / 2 - 74, this.stripTop - 50, 148, 38, 6); g.fill();
      this.text('STALL', this.w / 2, this.stripTop - 23, 22, '#fff', 'center', LABEL, 700);
    }
  }

  speed(s, x) {
    this.text('Airspeed', x, 28, 12, DIM, 'left', LABEL);
    this.text(s.v.toFixed(1), x + 78, 68, 33, s.v < 10.5 ? ACCENT : TEXT, 'right', LABEL, 700);
    this.text('m/s', x + 84, 68, 12, DIM, 'left', LABEL);
    this.text((s.v * 3.6).toFixed(0), x + 78, 98, 17, TEXT, 'right', LABEL);
    this.text('km/h', x + 84, 98, 12, DIM, 'left', LABEL);
  }

  altitude(s, x) {
    this.text('Altitude AGL', x, 28, 12, DIM, 'left', LABEL);
    this.text(s.alt.toFixed(s.alt < 99.95 ? 1 : 0), x + 78, 68, 33, s.alt < 5 ? ACCENT : TEXT, 'right', LABEL, 700);
    this.text('m', x + 84, 68, 12, DIM, 'left', LABEL);
    this.text((s.vz >= 0 ? '+' : '−') + Math.abs(s.vz).toFixed(1), x + 78, 98, 17, TEXT, 'right', LABEL);
    this.text('m/s', x + 84, 98, 12, DIM, 'left', LABEL);
  }

  /** Rear view of the aircraft: elevons move as you see them from the chase camera. */
  surfaces(s, x, y) {
    const g = this.g;
    this.text('Elevons', x - 66, 28, 12, DIM, 'left', LABEL);
    g.strokeStyle = LINE; g.lineWidth = 1;
    for (const [side, d] of [[-1, s.eL], [1, s.eR]]) {
      const cx = x + side * 46, h = 24 * d / this.elevonMax;
      g.strokeRect(cx - 14.5, y - 24.5, 29, 49);
      g.beginPath(); g.moveTo(cx - 18, y); g.lineTo(cx + 18, y); g.stroke();
      g.fillStyle = Math.abs(d) > this.elevonMax - 0.6 ? WARN : ACCENT;
      g.fillRect(cx - 14, y + Math.min(0, h), 28, Math.max(2, Math.abs(h)));
      this.text((d > 0 ? '+' : d < 0 ? '−' : '') + Math.abs(d).toFixed(0) + '°', cx, y + 42, 12, TEXT, 'center', LABEL);
    }
    g.fillStyle = TEXT; g.beginPath(); g.ellipse(x, y, 8, 6, 0, 0, 7); g.fill();
    g.fillRect(x - 28, y - 1, 56, 2);
  }

  ball(s, x, y, r) {
    const g = this.g, k = r / 32;                              // px per degree
    g.save();
    g.beginPath(); g.arc(x, y, r, 0, 7); g.clip();
    g.translate(x, y); g.rotate(-s.roll * D2R); g.translate(0, s.pitch * k);
    g.fillStyle = '#3d86c6'; g.fillRect(-300, -900, 600, 900);
    g.fillStyle = '#7a5836'; g.fillRect(-300, 0, 600, 900);
    g.fillStyle = '#fff'; g.fillRect(-300, -1, 600, 2);
    for (let d = -80; d <= 80; d += 10) if (d && Math.abs(d - s.pitch) < 34) { const w = d % 20 ? 10 : 18; g.fillRect(-w, -d * k - 0.75, 2 * w, 1.5); if (!(d % 20)) this.text(Math.abs(d), w + 4, -d * k + 4, 10, '#fff'); }
    g.restore();
    g.strokeStyle = 'rgba(255,255,255,.5)'; g.lineWidth = 1.5; g.beginPath(); g.arc(x, y, r, 0, 7); g.stroke();
    g.save(); g.translate(x, y); g.strokeStyle = ACCENT; g.lineWidth = 3.5; g.beginPath();
    g.moveTo(-32, 0); g.lineTo(-13, 0); g.lineTo(-7, 7); g.moveTo(32, 0); g.lineTo(13, 0); g.lineTo(7, 7); g.stroke();
    g.fillStyle = ACCENT; g.fillRect(-2, -2, 4, 4);
    g.rotate(-s.roll * D2R); g.fillStyle = '#fff'; g.beginPath(); g.moveTo(0, -r + 1); g.lineTo(-5, -r + 10); g.lineTo(5, -r + 10); g.fill();
    g.restore();
  }

  compass(s, x, y, r) {
    const g = this.g, hdg = (90 - s.yaw + 720) % 360;
    g.save(); g.translate(x, y);
    g.strokeStyle = LINE; g.lineWidth = 1.5; g.beginPath(); g.arc(0, 0, r, 0, 7); g.stroke();
    for (let d = 0; d < 360; d += 30) {
      g.save(); g.rotate((d - hdg) * D2R);
      if (d % 90) { g.fillStyle = DIM; g.fillRect(-0.75, -r + 4, 1.5, 8); } else this.text('NESW'[d / 90], 0, -r + 17, 14, d ? TEXT : ACCENT, 'center', LABEL, 700);
      g.restore();
    }
    g.fillStyle = ACCENT; g.beginPath(); g.moveTo(0, -r - 4); g.lineTo(-5, -r - 11); g.lineTo(5, -r - 11); g.fill();
    this.text(String(Math.round(hdg) % 360).padStart(3, '0'), 0, 7, 20, TEXT, 'center', NUM, 700);
    g.restore();
  }

  gauges(s, x, H) {
    const g = this.g, w = 66;
    // Angle of attack: scale -5..25 deg, red beyond the stall angle
    const row = (label, value, y, frac, color, mark) => {
      this.text(label, x, y, 12, DIM, 'left', LABEL);
      this.text(value, x + 144, y, 15, color === WARN ? WARN : TEXT, 'right', LABEL, 700);
      g.fillStyle = LINE; g.fillRect(x, y + 6, 144, 5);
      if (mark !== undefined) { g.fillStyle = 'rgba(255,59,48,.45)'; g.fillRect(x + 144 * mark, y + 6, 144 * (1 - mark), 5); }
      g.fillStyle = color; g.fillRect(x, y + 6, 144 * Math.max(0, Math.min(1, frac)), 5);
    };
    row('Angle of attack', s.aoa.toFixed(1) + '°', 28, (s.aoa + 5) / 30, s.aoa > this.stallDeg ? WARN : GOOD, (this.stallDeg + 5) / 30);
    row('Load', s.g.toFixed(1) + ' g', 64, Math.abs(s.g) / 8, Math.abs(s.g) > 6 ? WARN : TEXT);
    row('Throttle', Math.round(s.thr * 100) + '%', 100, s.thr, ACCENT);
  }

  /** Pitch ladder that lines up with the real horizon in the nose camera. */
  ladder(s, fov) {
    const g = this.g, f = this.h / 2 / Math.tan(fov * D2R / 2), y = d => -Math.tan((d - s.pitch) * D2R) * f;
    g.save(); g.translate(this.w / 2, this.h / 2);
    g.shadowColor = 'rgba(0,0,0,.55)'; g.shadowBlur = 3;
    g.save(); g.rotate(-s.roll * D2R);
    g.strokeStyle = '#fff'; g.lineWidth = 2;
    for (let d = -80; d <= 80; d += 10) {
      if (Math.abs(d - s.pitch) > fov * 0.36) continue;
      const w = d ? 62 : 170, gap = d ? 44 : 60;
      g.setLineDash(d < 0 ? [10, 7] : []);
      g.beginPath();
      for (const e of [-1, 1]) { g.moveTo(e * gap, y(d)); g.lineTo(e * (gap + w), y(d)); if (d) g.lineTo(e * (gap + w), y(d) + Math.sign(d) * 9); }
      g.stroke();
      if (d) for (const e of [-1, 1]) this.text(d, e * (gap + w + 24), y(d) + 5, 14, '#fff', 'center');
    }
    g.setLineDash([]); g.restore();
    // Bank scale
    const r = Math.min(this.w, this.h) * 0.36;
    for (const b of [-60, -45, -30, -20, -10, 0, 10, 20, 30, 45, 60]) { g.save(); g.rotate(b * D2R); g.fillStyle = '#fff'; g.fillRect(-1, -r - (b % 30 ? 8 : 14), 2, b % 30 ? 8 : 14); g.restore(); }
    g.save(); g.rotate(-s.roll * D2R); g.fillStyle = ACCENT; g.beginPath(); g.moveTo(0, -r + 3); g.lineTo(-7, -r + 15); g.lineTo(7, -r + 15); g.fill(); g.restore();
    // Boresight and flight-path marker (where the aircraft is actually going)
    g.strokeStyle = ACCENT; g.lineWidth = 3; g.beginPath(); g.moveTo(-30, 0); g.lineTo(-12, 0); g.moveTo(12, 0); g.lineTo(30, 0); g.moveTo(0, -2); g.lineTo(0, 2); g.stroke();
    const mx = Math.tan(Math.max(-60, Math.min(60, s.beta)) * D2R) * f, my = Math.tan(Math.max(-60, Math.min(60, s.aoa)) * D2R) * f;
    if (Math.hypot(mx, my) < r) { g.strokeStyle = GOOD; g.lineWidth = 2; g.beginPath(); g.arc(mx, my, 8, 0, 7); g.moveTo(mx - 8, my); g.lineTo(mx - 20, my); g.moveTo(mx + 8, my); g.lineTo(mx + 20, my); g.moveTo(mx, my - 8); g.lineTo(mx, my - 15); g.stroke(); }
    g.restore();
  }
}
