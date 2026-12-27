// Pilot input: RadioMaster Zorro (or any USB HID controller) and keyboard.
// Output is always { roll, pitch, throttle }: roll right +, nose up +, throttle 0..1.

const STORE = 'awras.controls.v1';
export const FUNCTIONS = ['roll', 'pitch', 'throttle', 'reset'];

// EdgeTX sends channels 1-8 as axes 0-7. In AETR order: 0 aileron, 1 elevator,
// 2 throttle, 3 rudder. Pushing the stick forward gives +1, so pitch is inverted.
const RADIO = { roll: { axis: 0, invert: false }, pitch: { axis: 1, invert: true }, throttle: { axis: 2, invert: false }, reset: { axis: -1, button: -1, invert: false } };
// Game controllers: right stick flies, left stick up/down is throttle.
const GAMEPAD = { roll: { axis: 2, invert: false }, pitch: { axis: 3, invert: false }, throttle: { axis: 1, invert: true }, reset: { axis: -1, button: 9, invert: false } };

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const copy = o => JSON.parse(JSON.stringify(o));

export class Controls {
  constructor(onAction) {
    this.onAction = onAction;               // 'reset' | 'pause' | 'camera' | 'rings' | 'record' | 'input'
    this.keys = new Set();
    this.source = 'none';
    this.pad = null;
    this.stick = { roll: 0, pitch: 0 };     // keyboard stick, moves smoothly
    this.throttle = 0.375;
    this.mode = 'direct';
    this.saved = { maps: {}, deadzone: 0.02, expo: 0.25, keyboardWUp: false };
    try { Object.assign(this.saved, JSON.parse(localStorage.getItem(STORE)) || {}); } catch { /* storage unavailable: use defaults */ }
    this._resetWas = true;
    this._padRest = null;
    this.wizard = null;
    addEventListener('keydown', e => this._key(e, true));
    addEventListener('keyup', e => this._key(e, false));
    addEventListener('blur', () => this.keys.clear());
    // Ctrl is a throttle key and Ctrl+W closes the tab: ask first
    addEventListener('beforeunload', e => { if (this.keys.has('ControlLeft') || this.keys.has('ControlRight')) e.preventDefault(); });
  }

  save() { try { localStorage.setItem(STORE, JSON.stringify(this.saved)); } catch { /* not persisted */ } }

  get map() {
    const id = this.pad?.id ?? 'none';
    return this.saved.maps[id] ??= copy(this.pad?.mapping === 'standard' ? GAMEPAD : RADIO);
  }
  resetMap() { if (this.pad) delete this.saved.maps[this.pad.id]; this.save(); }
  assignAxis(fn, axis) { const m = this.map[fn]; m.axis = axis; if (fn === 'reset') { m.button = -1; this._resetWas = true; } this.save(); }
  assignButton(button) { Object.assign(this.map.reset, { axis: -1, button }); this._resetWas = true; this.save(); }
  toggleInvert(fn) { this.map[fn].invert = !this.map[fn].invert; this._resetWas = true; this.save(); }

  /** A radio beats a plain gamepad when both are plugged in. */
  _find() {
    const pads = [...(navigator.getGamepads?.() ?? [])].filter(p => p && p.connected && p.axes.length >= 2);
    return pads.find(p => /radiomaster|zorro|edgetx|opentx|taranis|jumper|1209/i.test(p.id)) ?? pads[0] ?? null;
  }

  axis(fn) {
    const m = this.map[fn], v = this.pad?.axes[m.axis] ?? 0;
    return m.invert ? -v : v;
  }

  shape(v) {
    const d = this.saved.deadzone, e = this.saved.expo;
    const x = Math.abs(v) <= d ? 0 : Math.sign(v) * (Math.abs(v) - d) / (1 - d);
    return clamp((1 - e) * x + e * x ** 3, -1, 1);
  }

  /** Call once per frame. */
  poll(dt) {
    this.pad = this._find();
    if (this.pad) {
      const now = [...this.pad.axes];
      if (this._padRest?.length !== now.length) this._padRest = now;
      const moved = now.some((v, i) => Math.abs(v - this._padRest[i]) > 0.06) || this.pad.buttons.some(b => b.pressed);
      if (moved) { this._padRest = now; if (this.source !== 'gamepad') this.source = 'gamepad'; if (!this.wizard) this.onAction('input'); }
      this._pollReset();
      this._pollWizard(now);
    } else {
      this._padRest = null;
      if (this.source === 'gamepad') this.source = 'none';
    }
    return this.source === 'gamepad' ? this._fromPad() : this._fromKeys(dt);
  }

  _fromPad() {
    this.throttle = clamp((this.axis('throttle') + 1) / 2, 0, 1);
    const out = { roll: this.shape(this.axis('roll')), pitch: this.shape(this.axis('pitch')), throttle: this.throttle < 0.01 ? 0 : this.throttle };
    this.stick = { roll: out.roll, pitch: out.pitch };
    return out;
  }

  _pollReset() {
    const m = this.map.reset;
    const on = m.button >= 0 ? !!this.pad.buttons[m.button]?.pressed : m.axis >= 0 ? this.axis('reset') > 0.4 : false;
    if (on && !this._resetWas) this.onAction('reset');         // act on the flip, not on the position
    this._resetWas = on;
  }

  // --- 5-second auto-map: follow the prompts, move one control at a time ---
  startWizard() {
    if (!this.pad) return false;
    this.wizard = { step: 0, rest: [...this.pad.axes], used: [], wait: 0 };
    return true;
  }
  get wizardPrompt() {
    return this.wizard && [['roll', 'Push the ROLL stick fully RIGHT'], ['pitch', 'Pull the PITCH stick fully BACK (nose up)'], ['throttle', 'Throttle to MINIMUM, then to FULL']][this.wizard.step];
  }
  _pollWizard(now) {
    const w = this.wizard;
    if (!w) return;
    if (w.wait > 0) {                                           // let the last stick return before listening again
      const back = w.used.every(i => Math.abs(now[i] - w.rest[i]) < 0.35);
      if (back) w.wait = 0; else return;
    }
    const [fn] = this.wizardPrompt;
    for (let i = 0; i < now.length; i++) {
      if (w.used.includes(i)) continue;
      if (fn === 'throttle') { w.lo ??= [...now]; w.hi ??= [...now]; w.lo[i] = Math.min(w.lo[i], now[i]); w.hi[i] = Math.max(w.hi[i], now[i]); }
      const swing = fn === 'throttle' ? w.hi[i] - w.lo[i] : Math.abs(now[i] - w.rest[i]);
      if (swing < (fn === 'throttle' ? 1.5 : 0.6)) continue;
      const positive = fn === 'throttle' ? now[i] > (w.hi[i] + w.lo[i]) / 2 : now[i] > w.rest[i];
      Object.assign(this.map[fn], { axis: i, invert: !positive });
      w.used.push(i); w.step++; w.wait = 1;
      if (w.step === 3) { this.wizard = null; this.save(); }
      return;
    }
  }

  // --- Keyboard ---
  _key(e, down) {
    if (e.target.closest?.('input, select, textarea') && e.target.type !== 'range' && e.target.type !== 'checkbox') return;
    const flight = ['KeyW', 'KeyA', 'KeyS', 'KeyD', 'ArrowUp', 'ArrowDown', 'ShiftLeft', 'ShiftRight', 'ControlLeft', 'ControlRight'];
    if (flight.includes(e.code)) {
      e.preventDefault();
      if (down) { this.keys.add(e.code); this.source = 'keyboard'; this.onAction('input'); } else this.keys.delete(e.code);
      return;
    }
    if (!down || e.repeat || e.ctrlKey || e.metaKey || e.altKey) return;
    const action = { KeyR: 'reset', KeyP: 'pause', KeyC: 'camera', KeyG: 'rings', KeyV: 'record' }[e.code];
    if (action) { e.preventDefault(); this.onAction(action); }
  }

  _fromKeys(dt) {
    const k = c => (this.keys.has(c) ? 1 : 0), limit = this.mode === 'direct' ? 0.42 : 1;   // full elevon on a key is unflyable
    const target = { roll: (k('KeyD') - k('KeyA')) * limit, pitch: (k('KeyS') - k('KeyW')) * (this.saved.keyboardWUp ? -1 : 1) * limit };
    for (const a of ['roll', 'pitch']) {
      const rate = (target[a] ? 3.2 : 6) * limit * dt;
      this.stick[a] += clamp(target[a] - this.stick[a], -rate, rate);
    }
    const up = k('ShiftLeft') || k('ShiftRight') || k('ArrowUp'), dn = k('ControlLeft') || k('ControlRight') || k('ArrowDown');
    this.throttle = clamp(this.throttle + (up - dn) * 0.6 * dt, 0, 1);
    return { ...this.stick, throttle: this.throttle };
  }
}
