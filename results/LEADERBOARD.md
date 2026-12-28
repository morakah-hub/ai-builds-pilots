# AWRAS 2027 — AI-Builds-AI Control Benchmark Results

Recorded `2026-12-27 16:40:18`. Task means are points out of 100. The composite sums the four means.
In-zone and crash rates cover engine-out flights only. Partial credit is possible without in-zone success.

Seeds are visible in source. The submissions had different development opportunities, including a second Astra attempt with V1 as an offline teacher and training variations overlapping Tier 2. See [comparison limits](../README.md#2-what-the-comparison-supports).

## Tier 1 — Held-out evaluation (20 seeds per task)

| Submission | Cruise | Slalom | Intercept | Engine-out | In-zone | Crashes | Composite / 400 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Gemini Neon** | 78.27 | 97.02 | 86.89 | 74.78 | 15% | 30% | **336.96** |
| **Astra 6.3 V2** | 79.71 | 96.73 | 93.92 | 97.37 | 50% | 0% | **367.73** |
| **Opus 5.6** | — | — | — | — | — | — | **Not evaluated** |

## Tier 2 — Shifted stress test (10 seeds per task)

| Submission | Cruise | Slalom | Intercept | Engine-out | In-zone | Crashes | Composite / 400 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Gemini Neon** | 78.84 | 80.03 | 62.30 | 70.13 | 30% | 40% | **291.30** |
| **Astra 6.3 V2** | 79.76 | 93.72 | 85.87 | 82.72 | 40% | 30% | **342.07** |
| **Opus 5.6** | — | — | — | — | — | — | **Not evaluated** |

## AWRAS 1.3 exhibition — Task 3 policies

### 6 rounds with 2 draws

- **Gemini Neon** · Wins 3 · Crashes 0
- **Astra 6.3 V2** · Wins 1 · Crashes 2
