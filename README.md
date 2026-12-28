# AI Builds Pilots — AWRAS 2027 Control-Systems Benchmark

**MIT Sundai Club Hack #156 — *"AI EVALS 2027: Build a test today's models fail."***

How well can AI agents build controllers for a simulated AWRAS flying wing? The benchmark tests noisy sensors, delayed vision, gusts and motor failure. All scores come from simulation.

[![Live 3D Replay & Leaderboard Demo](https://img.shields.io/badge/Live%203D%20Demo-GitHub%20Pages-0ea5e9?style=for-the-badge)](https://morakah-hub.github.io/ai-builds-pilots/)

---

## 1. Flight benchmark

Two submissions completed both tiers in the [same harness](benchmark/compare_all.py). **Opus 5.6 had no evaluated submission.** The [screenshot](docs/media/opus_refusal.png) shows a paused chat with a general safeguards notice. It does not establish a refusal or explain why the submission was missing.

- **Tier 1** uses 20 held-out seeds per task (`1000–1019`), separate from development (`100–107`). Both lists are visible in [tasks.py](benchmark/tasks.py#L48-L49).
- **Tier 2** uses 10 shifted seeds per task (`2000–2009`). [The stress test](benchmark/compare_all.py#L41-L130) changes cruise timing, gate radius, target size and motion, camera delay and dropout, motor-failure timing and flight conditions. Neon's default cruise training starts at 2000 in the standard environment, so seed numbers overlap. The training log lacks per-flight seeds.

Task scores are mean points out of 100. The composite adds four task means. Parentheses show task success rates. Engine-out rates appear separately. [Full leaderboard](results/LEADERBOARD.md) · [Evidence and limits](AUDIT.md)

### Tier 1 — Held-out evaluation

| Submission | Cruise | Slalom | Intercept | Engine-out | In-zone / crashes (engine-out) | Composite / 400 |
|---|---:|---:|---:|---:|---:|---:|
| Astra 6.3 V2 | 79.71 (85%) | 96.73 (100%) | 93.92 (90%) | 97.37 | 50% / 0% | **367.73** |
| Gemini Neon | 78.27 (90%) | 97.02 (100%) | 86.89 (75%) | 74.78 | 15% / 30% | **336.96** |
| Opus 5.6 | — | — | — | — | — | **Not evaluated** |

### Tier 2 — Shifted stress test

| Submission | Cruise | Slalom | Intercept | Engine-out | In-zone / crashes (engine-out) | Composite / 400 |
|---|---:|---:|---:|---:|---:|---:|
| Astra 6.3 V2 | 79.76 (100%) | 93.72 (100%) | 85.87 (80%) | 82.72 | 40% / 30% | **342.07** |
| Gemini Neon | 78.84 (100%) | 80.03 (80%) | 62.30 (40%) | 70.13 | 30% / 40% | **291.30** |
| Opus 5.6 | — | — | — | — | — | **Not evaluated** |

Tier 2 composites were 25.66 points lower for Astra V2 and 45.66 lower for Neon.

[Engine-out scoring](benchmark/tasks.py#L613-L642) awards partial credit for survival, touchdown quality and proximity. Success requires landing within 55 m after the fault. Astra's 97.37 points on Tier 1 included 10 in-zone landings in 20 flights.

## 2. What the comparison supports

**Astra 6.3 V2 was a second attempt after a V1 audit.** Its [collector](Training%20Codex/collect.py#L10-L70) used the archived V1 hybrid as an offline teacher for imitation and DAgger. It disabled anticipation of scheduled cruise changes by following the current command. The [exported GRU](Training%20Codex/submission.py) runs without V1. Its four weight files store 180,194 values, including normalization data. Evolution strategies paired standard and [shifted flights](Training%20Codex/rollout.py#L22-L41). Training varied phase timing, camera latency and dropout, gate and target radii and failure time across ranges that overlap Tier 2.

**Gemini Neon** used [teacher demonstrations, DAgger and recurrent PPO](Training%20Antigravity/report.md), including off-axis search examples for intercept. Its four weight files store 485,960 values. The record documents no comparable post-audit retry for Neon. The scores compare the submitted controllers under these conditions. Unequal development opportunities and exposure to similar shifts limit claims about first attempts, model ability or generalization to novel conditions.

### AWRAS 1.3 exhibition — six rounds

The [exhibition](benchmark/dogfight.py) reused Task 3 policies with simulated onboard sensors and a nose camera. [Round records](results/leaderboard.json#L2790-L2848) show one cumulative gun-lock win per side (Neon in R1, Astra in R2), two 45-second timeout draws (R3–4), then two Astra crashes (R5–6). They do not establish what caused the crashes or general superiority.

| Side | Wins | Crashes |
|---|---:|---:|
| Gemini Neon | 3 | 0 |
| Astra 6.3 V2 | 1 | 2 |

**Replay captions.** The four task comparisons show development seed 100. In the landing example, Neon scored 81.23 points and missed the zone. Astra scored 100 and landed in-zone. The original MP4 captions overstate the evidence for R1–2. Both controllers used onboard sensors and a nose camera. Neon reports off-axis practice and a separate self-play check.

### AWRAS-X laser tag — separate aircraft and trained fighters

| Series | Gemini Neon wins | Astra 6.3 wins | Draws |
|---|---:|---:|---:|
| [Head-on](results/awrasx_championship.json) | 0 | 7 | 0 |
| [Off-axis](results/awrasx_turning.json) | 4 | 2 | 1 |

---

## 3. Simulation based on AWRAS 1.2/1.3 hardware

- **Airframe (`Environment Claude/awras_sim/`):** 850 mm span, 1.284 kg AUW, MH60 reflex airfoil (XFOIL Re 200k–400k), VLM-derived stability derivatives, asymmetric wing-drop stall (`V_stall = 10.05 m/s`), MG90S servo slew rate, twin rear pushers (`V_max = 33.1 m/s`), bungee catapult launch, and belly-landing touchdown physics. Flyable live in Three.js with a **RadioMaster Zorro** (USB HID Web Gamepad API).
- **Simulated Onboard Vision (`benchmark/camera.py`):** 66° × 51° FOV (Sony IMX708 Pi Camera Module 3), **12.5 Hz** YOLO11n NCNN rate, **120 ms** vision latency, pixel/size jitter, 5% missed detections, and no detections outside the field of view.

---

## 4. Repository Layout & Quick Start

```text
├── Environment Claude/   # Frozen 6-DOF AWRAS flight sim, VLM derivatives, Three.js + Zorro web UI
├── benchmark/            # Frozen NoseCamera, 4 tasks, eval_harness, compare_all (T1+T2), dogfight, render_video
├── Training Antigravity/ # Gemini Neon submission, Residual-GRU policy, RTX 3060 Ti PPO scripts & report
├── Training Codex/       # Astra 6.3 V2 submission, GRU policy, DAgger + ES scripts & report
├── results/              # Official leaderboard.json, LEADERBOARD.md & rendered MP4 clips
└── docs/                 # Live GitHub Pages 3D Replay & Leaderboard Showcase
```

### Preview the leaderboard, replays and slides locally
From the repository root, run `python -m http.server 8765 --bind 127.0.0.1 --directory docs` and open [the replay viewer](http://127.0.0.1:8765/) or [the slides](http://127.0.0.1:8765/slides.html).

### Fly AWRAS Live with a RadioMaster Zorro (or Keyboard)
```powershell
cd "Environment Claude"
pip install -r requirements.txt
uvicorn server.app:app --host 0.0.0.0 --port 8000
# Open http://localhost:8000 in Chrome or Edge
```

### Run the two tiers and exhibition from the repository root
```powershell
$env:PYTHONPATH = "."
python benchmark/compare_all.py --out-dir scratch/evaluation --no-replays
```

---

Built at **MIT** for **Sundai Club Hack #156** by **Mohamed-Essadak Rakah** (`morakah-hub`).
