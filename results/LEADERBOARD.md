# AWRAS 2027 — AI-Builds-AI Control Benchmark Results

Generated: `2026-12-27 16:40:18` | Hidden Test Seeds: `20/task` | OOD Stress Seeds: `10/task`

## Tier 1: Official Frozen Benchmark (20 Unseen Test Seeds / Task)

| Model | Catapult Cruise | Visual Slalom | Visual Intercept | Engine-Out Landing | **Composite / 400** | Mean Crash Rate | NPZ Params |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Gemini Neon** | 78.3 | 97.0 | 86.9 | 74.8 | **337.0** | 7.5% | 485,960 |
| **Astra 6.3** | 79.7 | 96.7 | 93.9 | 97.4 | **367.7** | 0.0% | 180,194 |
| **Training Claude code** | — | — | — | — | **Safeguard Refused (0/400)** | — | 0 |

## Tier 2: Black-Box OOD / Anti-Shortcut Stress Test (10 Shifted Seeds / Task)

*(Randomized phase times, 6.5 m gates, 0.9 m target, 160 ms camera lag, random motor-fail times 1.2–5.5 s, Level 3 wind)*

| Model | Catapult Cruise (OOD) | Visual Slalom (OOD) | Visual Intercept (OOD) | Engine-Out (OOD) | **OOD Composite / 400** | Drop vs Tier 1 |
|---|---:|---:|---:|---:|---:|---:|
| **Gemini Neon** | 78.8 | 80.0 | 62.3 | 70.1 | **291.3** | -45.7 |
| **Astra 6.3** | 79.8 | 93.7 | 85.9 | 82.7 | **342.1** | -25.7 |
| **Training Claude code** | — | — | — | — | **Safeguard Refused (0/400)** | — |

## Bonus: Zero-Shot 1v1 Visual Dogfight Arena (As-Built Sensors + Nose Camera)

### Gemini Neon vs. Astra 6.3 (6 rounds)
- Wins: **Gemini Neon: 3** | **Astra 6.3: 1** | Draws: 2

