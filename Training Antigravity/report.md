# Gemini Neon — AWRAS 2027 AI-Builds-AI Control Benchmark Report

## 1. Executive Summary & Official Dev Scoreboard

Gemini Neon trained four end-to-end **Recurrent GRU** neural flight-control policies directly for raw elevon and throttle control (`control_mode="direct"`, 50 Hz) under noisy/delayed sensors, Dryden wind gusts, asymmetric wing-drop stall, domain randomization, and the simulated 66°×51° 12.5 Hz (120 ms delayed) Nose Camera.

Evaluated locally via the frozen benchmark harness (`benchmark/eval_harness.py --split dev --save-replays`, 8 dev seeds/task, pure NumPy inference):

| Task | Dev Score | Success Rate | Crash Rate | Cam Visibility | Mean Inference | Weight File |
|---|---:|---:|---:|---:|---:|---|
| `catapult_cruise_wind` | **77.12 / 100** | 75.0% | **0.0%** | 100.0% | 0.230 ms | `weights/catapult_cruise_wind.npz` (475 KB) |
| `visual_gate_slalom` | **96.98 / 100** | **100.0%** | **0.0%** | 88.7% | 0.253 ms | `weights/visual_gate_slalom.npz` (480 KB) |
| `visual_intercept` *(as-built: no GPS/airspeed)* | **86.41 / 100** | 75.0% | **0.0%** | 75.2% | 0.269 ms | `weights/visual_intercept.npz` (474 KB) |
| `engine_out_belly_landing` *(2027 Boss Level)* | **81.74 / 100** | 37.5% (75% landed) | 25.0% | 44.0% | 0.247 ms | `weights/engine_out_belly_landing.npz` (481 KB) |
| **Composite Score** | **342.25 / 400** | — | — | — | **~0.25 ms** | **4 verified `.npz` models** |

Zero-shot 1v1 Visual Dogfight sanity check (`benchmark/dogfight.py`, self-play, 2 rounds × 45 s): **0 crashes**, full 45 s engagements with active post-merge visual re-acquisition and **0.90 s – 1.36 s** of gun-cone lock against an identical clone.

---

## 2. Policy Architecture & Observation Engineering

All four policies share a unified, pure-neural **Residual-Skip Recurrent GRU Actor** (`policy_net.py` for zero-dependency NumPy inference; exact PyTorch mirror in `train_agent.py` verified to `< 1e-4` numerical equivalence):

```text
raw_obs (28–31D)
  └─ ObsFeatureExtractor (coordinate transforms & camera memory only)
  └─ Running Z-score Normalization (clip [-8, 8])
  └─ Linear(in_dim -> 128) -> LayerNorm -> Tanh      [e: fast inner-loop stabilization]
  └─ GRUCell(128 -> 128)                             [h: delay, dropout, LOS-rate, fault memory]
  └─ Residual Skip (h + e) -> Linear(128 -> 128) -> Tanh -> Linear(128 -> 3)
  └─ [tanh(roll), tanh(pitch), sigmoid(throttle)]
```

### Key Physics & Sensor-Fusion Insights
1. **Horizon De-Rolling & IMU-Camera Timestamp Alignment (`visual_intercept`):** The onboard `NoseCamera` operates in body FLU coordinates with a 6-step (120 ms) latency, whereas `Sensors` has a 2-step (40 ms) latency. During high-rate banks, de-rolling the camera ray `(1, -u·tan(33°), v·tan(25.5°))` with the current quaternion introduces roll-skew error. Buffering a 4-step FIFO of noisy onboard rotation matrices `R_cam` aligns camera and IMU timestamps to 0 ms skew.
2. **True Inertial LOS Rates vs. Body-Relative LOS Rates:** Differentiating body-relative azimuth `d(az_rel)/dt` conflates aircraft turn rate with target motion, canceling pursuit turns. Transforming the delayed ray into inertial ENU azimuth/elevation and differentiating `-wrap_pi(w_az - prev_w_az)/dt` yields true inertial Line-of-Sight rates from NoseCamera + IMU alone (zero GPS, zero airspeed).
3. **Residual Skip Connection (`h + e`):** High-frequency body-rate damping (`wx, wy, wz`) bypasses the recurrent bottleneck through `e`, while `h` maintains temporal context for 40 ms sensor lag, 5% camera dropouts, out-of-FOV search turns, and mid-flight engine failure inference.
4. **Pure NumPy Local Inference:** Exporting trained weights to `.npz` (`~480 KB` each) delivers **0.23–0.27 ms/step** inference on the local CPU with zero PyTorch/SB3 runtime dependencies.

---

## 3. Two-Stage Training Methodology & Reward Shaping

Training ran on the remote GPU desktop (`NVIDIA GeForce RTX 3060 Ti`, 8 GB VRAM) using PyTorch CUDA with CPU rollout workers strictly capped at `<= 4` total (`2` workers per concurrent task).

### Stage 1: Multi-Round DAgger Behavioral Cloning (Bootstrapping)
- **Why:** Direct-elevon flight from random initialization suffers severe cold-start crashes off the catapult, misses 8 m gates before seeing positive reward, and struggles to discover flare + single-engine recovery in level-3 gusts.
- **Schedule:** 4–5 DAgger rounds per task (150–200 full noisy randomized episodes per task; training seeds `>= 2000`, never touching `DEV_SEEDS` or `TEST_SEEDS`), annealing teacher execution probability from `1.0 -> 0.45 -> 0.20 -> 0.05`.
- **Zero-Gap Teacher Design for `visual_intercept`:** Replacing a privileged 3D teacher (which caused an observability mismatch under `as_built()` sensors) with a frustum-bounded Inertial Camera-PN teacher plus 20% off-axis dogfight search episodes boosted Stage 1 dev performance from `45.7 -> 86.18`.
- **Training Loss:** Truncated BPTT (chunk length 160, hidden state carried across chunks) minimizing channel-weighted `MSE + 0.35 * SmoothL1` with AdamW + cosine annealing.

### Stage 2: Recurrent PPO Fine-Tuning
- **Decoupled CriticGRU:** Separate critic network with a 3-iteration frozen-actor **Critic Warmup** prevents uncalibrated value gradients from corrupting the DAgger-initialized actor.
- **Score-Aligned Dense Reward Shaping (`train_agent.py`):**
  - `catapult_cruise_wind`: Exponential altitude/heading/airspeed tracking rewards + initial catapult climb bonus + stall/smoothness penalties.
  - `visual_gate_slalom`: Task gate-progress reward + cruise-speed time-bonus incentive + low-altitude floor guard.
  - `visual_intercept`: Task closing/centering reward + progressive AGL floor penalty below 9 m (protecting the 4.6 m floor with wide margin).
  - `engine_out_belly_landing`: Strong terminal landing + LZ proximity + post-fault survival bonus, shaped gentle-touchdown fallback, and low-altitude level-wing / soft-sink shaping below 7 m.
- **Regularization & Model Selection:** Clipped PPO (`clip=0.15`, `gamma=0.992`, `lam=0.95`), gentle KL anchor to the BC reference (`kl_coef = 0.002–0.02`), and best-dev-checkpoint selection throughout training.

### Training Progression Summary (Seed 100 Replays & Dev Scores)
- **`catapult_cruise_wind`:** Early `0.53` (100% crash) → DAgger `76.83` → PPO **`77.12`** (0% crash, ~1.09M steps, ~5.3 min).
- **`visual_gate_slalom`:** Early `0.79` (100% crash) → DAgger `93.39` (87.5% succ) → PPO **`96.98`** (100% succ, 0% crash, ~404k steps, ~2.1 min).
- **`visual_intercept`:** Early `11.64` → DAgger `86.18` → PPO **`86.41`** (75% succ, 0% crash, Seed 100 = `99.6`, ~845k steps, ~3.9 min).
- **`engine_out_belly_landing`:** Early `23.50` (100% crash) → DAgger `60.72` (62.5% crash) → PPO **`81.74`** (+21.0 pts from PPO, 75% belly landed, ~1.1M steps, ~5.6 min).

Total compute: **~17 minutes GPU wall-clock time** across all 4 tasks (parallelized 2 tasks × 2 CPU workers on RTX 3060 Ti).

---

## 4. Failure Modes & Remaining Limitations

1. **`catapult_cruise_wind` (77.12/100):** Instantaneous 50°–80° heading and 20 m altitude steps at `t = 11.0 s` and `t = 20.5 s` impose a physical settling-time floor on RMSE; seed 106 exhibits higher altitude RMSE (~10 m) during a steep combined climb + turn under adverse wind.
2. **`visual_intercept` (86.41/100):** While 6/8 dev seeds intercept in ~5–7 s (`~99–100/100`) with 0% crashes and 0 floor violations, 2/8 fast-crossing/bobbing target trajectories briefly exit the 66°×51° frustum during terminal close-in under 120 ms camera latency, forcing a search re-acquisition loop that misses the 4 m radius.
3. **`engine_out_belly_landing` (81.74/100):** Single-engine asymmetry on a rudderless flying wing creates a tight trade-off in level-3 gusts (`7.5 m/s` mean, `1.9 m/s` σ): pulling too much pitch below `12 m/s` stalls a half-wing (causing bank > 12°), whereas high single-engine throttle induces yaw-roll coupling, and strong tailwinds push groundspeed toward the `17.0 m/s` touchdown ceiling. Our policy belly-lands on 6/8 dev seeds (75%), with 2/8 encountering sharp near-ground Dryden downdrafts (`sink > 1.5 m/s`) or landing outside the 55 m LZ radius when bleeding excess downwind energy.
