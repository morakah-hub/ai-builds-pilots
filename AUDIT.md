# AI Builds Pilots · Evidence and limits

Local review of `morakah-hub/ai-builds-pilots` at `9944bc8818368dd45beac4e4d61c1eb360d317c2`. Line numbers refer to this preview unless a commit is named. The original run is dated 2026-12-27 16:40:18 in `results/leaderboard.json:2`. This review checked saved episodes and replay files without running training or a new benchmark.

## Claim audit

| Topic | Source and lines | What the record supports | Unresolved or limited |
|---|---|---|---|
| Opus 5.6 | `results/leaderboard.json:2784–2788`, `benchmark/compare_all.py:277–299`, [chat screenshot](docs/media/opus_refusal.png) | No submission file in the checkout and no tier scores or episodes. The runner attaches the old status to a missing path containing “Claude”. The screenshot says “Paused” with a general safeguards notice. | Reason for the missing submission, exact trigger and subsequent conversation are unknown. Neither a refusal nor a numeric result follows. |
| Display rule | `benchmark/compare_all.py:219–269`, `docs/showcase.js:411–440`, `benchmark/make_charts.py:40–99` | Only evaluated rows supply numbers. Both tier tables say “Not evaluated” for Opus. The score chart contains only Astra and Neon. No rank or aggregate is assigned to Opus. | The runner and the original JSON plus its mirror in `docs/data/leaderboard.json:2784–2788` retain the historical text. Treat that field as a skip marker only. |
| Second attempt | `4942d76:README.md:44`, `Training Codex/report.md:38–48,97`, `.gitignore:19` | The earlier README documents V1 review and a V2 retry under revised constraints. The V2 report identifies V1 as the hybrid teacher. | The V1 backup is excluded. Its exact implementation, score, runtime and original review transcript cannot be independently verified here. |
| Teacher and shortcut | `Training Codex/collect.py:10–31,44–70`, `benchmark/tasks.py:94–99`, `Training Codex/submission.py:76–124` | The collector imports V1 and replaces its cruise routine with one using the current command, disabling anticipation of the scheduled steps at 11 and 20.5 s. V1 supplies offline action labels. The exported recurrent policy uses observations and weights without V1. | This check establishes the specific override. It cannot certify every behavior of the unavailable teacher. |
| Development opportunities | `Training Codex/evolve.py:26–43`, `Training Codex/report.md:40–48`, `Training Antigravity/report.md:17,43–69`, `Training Antigravity/train_agent.py:227–255,749–759` | Astra had a documented retry, V1 labels and paired standard/shifted optimization. Neon also used teachers, DAgger, off-axis examples and recurrent PPO. Neon reports a separate clone check. | No equivalent post-review retry for Neon is documented. Budgets, feedback and access were not established as equal. Compare these submissions only. |
| Training steps and file sizes | `Training Codex/lineage.json:3–4,230–231,475–476,654–655`, `Training Codex/report.md:34–43`, `results/leaderboard.json:43–46,1414–1417` | Retained ES steps sum to 1,037,274. The report gives 1,760,852 across candidates. The four NPZs per submission contain 180,194 Astra and 485,960 Neon values. Astra includes 150 normalization values. | Discarded branch logs are absent. Stored values need not all be trainable parameters. |
| Visible splits | `benchmark/tasks.py:41–49`, `benchmark/eval_harness.py:158–171`, `benchmark/compare_all.py:41,309–320`, `results/leaderboard.json:3–36` | Both `eval_dev.json` files use 100–107. Tier 1 uses the distinct held-out split 1000–1019. Tier 2 uses 2000–2009. All lists appear in source. | The lists establish split membership. Access history and blindness are unverified. |
| Tier 2 seed overlap | `Training Antigravity/train_agent.py:227–230,702–703,749–759,899–907`, `Training Antigravity/training_log.csv:1–6`, `benchmark/tasks.py:41–46` | For cruise, a fresh default DAgger run starts at 2000 and schedules 48 standard episodes. That includes all ten Tier 2 seed numbers. Other tasks have offsets. | The CSV lacks per-episode seeds. Exact historical usage is unverified. Identical seed numbers in changed environments do not establish identical flights or prior access to evaluation results. |
| Shift overlap | `Training Codex/collect.py:44–54`, `Training Codex/rollout.py:22–41`, `benchmark/tasks.py:202,367–368,527–528`, `benchmark/compare_all.py:47–130` | V2 varied cruise transitions at 6–13 and 15–23 s, camera delay 4–10 ticks, dropout 5–14%, gate radius 6.16–8.96 m, target radius 0.812–1.75 m and fault time 0.65–5.2 s. Tier 2 uses 6.5–9 and 15–18.5 s, 8 ticks, 10%, 6.5 m, 0.9 m and 1.2–5.5 s respectively. | Overlap is partial. Tier 2 also changes target motion, wind by task and physics randomization. The target's visual radius differs from the 4 m intercept criterion. |
| Other stress tests | `Training Codex/report.md:50–62`, `Training Codex/stress.py:10–22`, `Training Codex/stress.json:1–5` | The 192 internal episodes use 42100–42123 and 42200–42223. | These are separate from the two headline tiers. |
| Development chart | `Training Antigravity/training_log.csv:1–82`, especially lines 58, 62, 72 and 82 | Engine-out development score reached 81.74 at step 596,653. The last entry is 76.26 at step 1,101,783. | The log alone cannot isolate the effect of PPO. Chart labels use logged maxima. |
| Physical scope | `Environment Claude/awras_sim/params.py:1–12,31–42`, `Environment Claude/README.md:78–110`, `benchmark/camera.py:1–29` | Simulated airframe and camera use measured, specified and estimated quantities. The baseline camera models 12.5 Hz, 120 ms delay and 5% dropout. | The flight scores do not establish real-world performance. |

## Engine-out checks

`benchmark/tasks.py:527–528,613–642` awards survival, touchdown and proximity points, including partial credit. Success requires a post-fault landing at horizontal distance ≤55 m. Count `success` and `crashed` independently. A flight can miss both flags. Tier 2 omits the separate `landed` flag (`benchmark/compare_all.py:161–184`), so the remaining flights cannot all be classified as landings.

| Submission | Tier | Mean points / 100 | In-zone | Crashes | `results/leaderboard.json` lines |
|---|---|---:|---:|---:|---|
| Astra 6.3 V2 | 1 | 97.37 | 10/20 (50%) | 0/20 (0%) | 2287–2505 |
| Gemini Neon | 1 | 74.78 | 3/20 (15%) | 6/20 (30%) | 912–1130 |
| Astra 6.3 V2 | 2 | 82.72 | 4/10 (40%) | 3/10 (30%) | 2713–2783 |
| Gemini Neon | 2 | 70.13 | 3/10 (30%) | 4/10 (40%) | 1338–1408 |

Recomputed 16 means and both outcome rates for each task from 240 recorded episodes using the rounding in `benchmark/eval_harness.py:99–139` and `benchmark/compare_all.py:161–184`. Summing the four task means reproduced Neon 336.96 and 291.30, Astra V2 367.73 and 342.07 (`results/leaderboard.json:258–259,1131–1132,1633–1634,2506–2507`).

## AWRAS 1.3 exhibition

`benchmark/dogfight.py:41–51,65–76,117–136` shows the observation inputs, Task 3 policies, cumulative lock counter and crash mapping. Side A is Gemini Neon and side B is Astra 6.3 V2 (`results/leaderboard.json:2790–2798`). An opponent-crash win credits the other side. The records provide no causal explanation.

| Round | Seed | Recorded outcome | Seconds | `results/leaderboard.json` lines |
|---|---:|---|---:|---|
| 1 | 5000 | A lock win | 12.62 | 2800–2805 |
| 2 | 5001 | B lock win | 23.12 | 2808–2813 |
| 3 | 5002 | Timeout draw | 45.00 | 2816–2821 |
| 4 | 5003 | Timeout draw | 45.00 | 2824–2829 |
| 5 | 5004 | A win, B crashed | 21.72 | 2832–2837 |
| 6 | 5005 | A win, B crashed | 22.66 | 2840–2845 |

**Totals** · Neon 3 wins and 0 crashes, Astra V2 1 win and 2 crashes, 2 draws. Only R1–2 have paired replay files (`benchmark/compare_all.py:346`). Separately, AWRAS-X head-on recorded Neon 0, Astra 7, draws 0 (`results/awrasx_championship.json:1–121`). Off-axis recorded Neon 4, Astra 2, draws 1 (`results/awrasx_turning.json:1–121`).

## Replay and caption checks

| Source | Finding |
|---|---|
| `docs/data/manifest.json:60–85,88–178` and `docs/data/replays/h2h_neon_engine_out_belly_landing_s100.json:1`, `docs/data/replays/h2h_astra_engine_out_belly_landing_s100.json:1` | All 26 files in 12 presets loaded locally. The task and progression files match the original training replay bytes. On development seed 100, Neon scored 81.23 with success false and Astra 100 with success true. Neither crashed. |
| `results/clip5_dogfight_r1_neon.mp4` and `results/clip6_dogfight_r2_astra.mp4` at 0 s, `results/AWRAS_2027_Highlight_Reel.mp4` at 52 and 64 s | Original video titles call these rounds zero-shot and R1 describes camera-only sensing. Both policies used additional observations, and Neon reports prior search practice. The corrected captions appear in the viewer and README. The original video bytes are preserved. |
| `docs/showcase.js:411–462,510–513` and `results/LEADERBOARD.md:8–29` | Both rendered tables show two scored controllers and one unscored Opus row. The 34-second landing replay opened locally and advanced with both aircraft, separate outcome labels and points. |
