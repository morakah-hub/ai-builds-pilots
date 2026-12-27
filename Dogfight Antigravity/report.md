# Gemini Neon — AWRAS-X 1v1 Laser-Tag Dogfight Pilot Report

## 1. Architecture & Anti-Shortcut Compliance
`fighter_submission.py` implements **`PureNumpyGRUPilot`**, a **100% pure end-to-end recurrent neural network** running in NumPy over `weights/fighter.npz` (~487 KB, ~121K float32 parameters, zero PyTorch dependency at inference time, zero hand-coded flight laws, zero PIDs, zero firing heuristics, and zero post-network control clamps).

- **Standard Coordinate/Sensor Preprocessing (`35D -> 32D`):**
  - Drops world `(x, y)` for translation invariance; normalizes altitude `z`, `min(z, 40)/40`, vertical speed `vz`, and horizontal groundspeed.
  - Converts body->world quaternion `(w, x, y, z)` to the singularity-free, **yaw-invariant** world-up vector in body FLU coordinates `(r20, r21, r22)`.
  - Scales body velocities, angular rates, airspeed/alpha/beta, elevons, and passes nose-camera `[vis, u, v, size, age_norm]`, RWR `[sin, cos, alt_band, dist]`, blaster `[heat, ready]`, HP, and threat flag directly.
- **Recurrent Policy Network:**
  - `Linear(32 -> 128) -> LayerNorm -> SiLU`
  - `GRUCell(128 -> 128)` — learns target angular rates `(du/dt, dv/dt)` and closing velocity for **ballistic deflection lead** on `180 m/s` bolts, maintains target memory through 5% camera dropouts / brief FOV exits, and tracks defensive threat history.
  - Residual MLP head: `Linear(128 -> 128) -> LayerNorm -> SiLU + Residual(h) -> Linear(128 -> 4)`
  - Direct bounded output activations: `roll = tanh(o0)`, `pitch = tanh(o1)`, `throttle = sigmoid(o2)`, `fire = sigmoid(o3)`.
- **Export Parity & Inference Speed:**
  - PyTorch-to-NumPy sequential parity: **`2.12e-6` max abs diff**.
  - Local CPU inference latency: **`0.408 ms/step`** (2.4x faster than the `1.0 ms/step` budget), `torch_loaded = False`.

## 2. Training Pipeline (Asymmetric Recurrent PPO + PFSP Self-Play League)
Trained on the remote RTX 3060 Ti with `4` CPU workers (`32` concurrent `DogfightArena` instances, `~2,200–2,580 env steps/s`, total wall-clock `12.1 min`, `1.43M` RL steps + `89.6K` warm-start steps):

1. **Phase 0 — Privileged-Teacher DAgger Warm-Start (40s):**
   - Distilled a ballistic-lead teacher (which uses privileged relative velocity during training only) into the legal-obs GRU via 1 BC round (`44.8K` steps) + 2 DAgger rounds (`22.4K` steps at 70% and 90% student control) with truncated BPTT (`T=64`).
   - Reached `15/16` vs `ace` (`57.3%` accuracy) immediately, but only `4/16` (`25%`) vs an aggressive lead-shooting sparring opponent and `29.2%` league head-to-head.
2. **Phase 1 — Curriculum Asymmetric Recurrent PPO (0.7m – 2.1m):**
   - Hybrid action distribution: continuous `Normal` on unconstrained `(roll, pitch, throttle)` + discrete `Bernoulli(logits)` on `fire` for exact trigger policy gradients.
   - **Asymmetric Critic** (training-only, not exported) receives `22D` privileged relative kinematics, opponent HP/heat, aspect angle, and incoming bolt threat to cut variance in partially observable combat.
   - Win-focused reward (`+80` KO, `+35` hit, `-28` hit taken, `-85` crash) plus exact ballistic lead-point shaping and trigger discipline shaping.
   - Reached `12/12` (`100%`) vs `ace` (`+89.6` avg HP margin) by Update 24 (`0.20M` RL steps).
3. **Phase 2 — Prioritized Fictitious Self-Play (PFSP) League (2.1m – 12.1m):**
   - Maintained a rolling pool of snapshotted pure-NumPy GRU checkpoints (`ckpt_0032`..`ckpt_0160`) sampled proportionally to `(1 - win_rate)^1.8`, mixed with `ace`, a randomized ballistic-lead sparring opponent, and varied spawn scenarios (`75% neutral`, `15% random`, `10% defensive` where enemy starts on our tail).
   - Final **round-robin league tournament** (12 rounds per pair + 72 benchmark rounds per candidate) selected **`ckpt_0160.npz`** (1.31M RL steps) as overall `#1` champion (`67.3%` league H2H vs `29.2%` for post-BC, `0` crashes across all 64 neutral benchmark matches).

## 3. Evaluation Results (`weights/fighter.npz` = `ckpt_0160.npz`)

### Held-Out 16-Round Neutral Suite (Seeds `9100–9115`) + Defensive Suite
| Opponent | Win–Loss–Draw | Win Rate | Shot Accuracy (Hits / Shots) | Avg HP Diff | Crashes | Avg Duration |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`drone`** | 16–0–0 | **100.0%** | 18.6% (64 / 344) | +100.0 | 0 | 6.6 s |
| **`rookie`** | 16–0–0 | **100.0%** | 25.3% (64 / 253) | +93.8 | 0 | 4.2 s |
| **`ace`** | 16–0–0 | **100.0%** | 33.0% (64 / 194) | +93.8 | 0 | 2.6 s |
| **`sparring` (privileged lead-shooter)** | 11–4–1 | **68.8%** | 30.7% (59 / 192) | +18.8 | 0 | 2.7 s |
| **`ace` (defensive start, 8 rds)** | 6–1–1 | **75.0%** | 37.5% (27 / 72) | +56.3 | 1 | 6.8 s |

### Official Local Self-Verification (`python -m dogfight_arena.env`, Seeds `7000–7004`, 5 Rounds)
| Opponent | Score (W–L–D) | Shot Accuracy | Total HP (Us – Opp) | Avg KO Time |
| :--- | :---: | :---: | :---: | :---: |
| **`Scripted_Ace`** | **5–0–0** | **45.5%** (20 / 44) | **475 – 0** (only 1 hit taken!) | **2.0 s** |
| **`Scripted_Rookie`** | **5–0–0** | **45.5%** (20 / 44) | **475 – 0** | **2.0 s** |
| **`Scripted_Drone`** | **4–0–1** | 19.8% (16 / 81) | **500 – 100** | 5.0 s (KOs) |
