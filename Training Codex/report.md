# Astra 6.3 V2 · Recurrent neural flight control

**375.45 / 400 on dev.** The exported networks succeeded on 31 of 32 flights. The aircraft never crashed on dev. Cruise seed 106 finished the full flight but missed the altitude criterion with an RMSE of 11.43 m against an 8 m threshold. The most important limitation outside dev was engine-out landing.

## Frozen dev evaluation

All tasks used the frozen randomized environment, noisy observations and direct control. The [full results](eval_dev.json) contain all eight seeds per task. These seeds were available for model selection.

| Task | Score | SD | Successes | Crashes | Camera visible | Mean inference |
|---|---:|---:|---:|---:|---:|---:|
| Catapult cruise | 78.88 | 5.60 | 7/8 | 0 | 100%* | 0.151 ms |
| Visual gate slalom | 96.57 | 1.03 | 8/8 | 0 | 87.9% | 0.259 ms |
| Visual intercept | 100.00 | 0.00 | 8/8 | 0 | 94.8% | 0.290 ms |
| Engine-out belly landing | 100.00 | 0.00 | 8/8 | 0 | 50.4% | 0.242 ms |

*Cruise has no camera goal. The harness reports constant visibility.*

The harness verified all four weight files. [verify.py](verify.py) calls the original harness main function with its output directory pointed at this workspace. That keeps the simulator read-only when saving replays. A second direct invocation without replay saving produced identical results for all 32 episodes. The harness saved six files because both intercept and landing had ties across all eight scores. The 12 requested training replays are separate.

## Inference boundary

[submission.py](submission.py) imports only NumPy and Python standard library modules. It exposes AgentSubmission with model name Astra 6.3. Each policy loads one NPZ, resets its own GRU state and frame stack on reset, and takes only the raw observation array at each step. The archive, training scripts, simulator state and teacher are never consulted by the deployed policy.

Preprocessing selects sensor channels, converts quaternion attitude, represents angular measurements with trigonometric coordinates, levels camera rays and standardizes observations. The stack includes selected reset-frame channels and an attitude frame four ticks back. That fixed alignment can be imperfect with different latencies. Camera angles use the lens field of view. There is no object size to range conversion. The intercept network receives neither GPS nor airspeed. The landing network uses the provided noisy LZ vector and onboard state and omits the beacon pixels.

Every task uses a trainable 64-unit tanh encoder and a 64-unit GRU. The concatenated encoder and recurrent outputs pass through tanh layers of widths 96 and 64 and then a three-unit tanh output layer. Throttle uses the affine conversion from the output interval to zero through one. These are the final three float32 actions. The only clipping in inference is for input normalization and numerical safety in the quaternion conversion. There is no scheduled guidance, explicit phase clock, PID, target trajectory reconstruction, fault timer, airframe model or post-network flight logic.

| Policy | Inputs | Trainable parameters | Selected checkpoint | ES generations | ES environment steps |
|---|---:|---:|---|---:|---:|
| Cruise | 12 | 44,579 | track16 | 18 | 432,000 |
| Slalom | 22 | 45,219 | fast16 | 22 | 348,297 |
| Intercept | 19 | 45,027 | camera10 | 10 | 55,449 |
| Landing | 22 | 45,219 | land2 | 10 | 201,528 |
| **Total** | | **180,044** | | **60** | **1,037,274** |

The four NPZs also store 150 normalization values. [audit.py](audit.py) verified action bounds, reset behavior, all 12 trainable arrays in each network, Recorder frames and exported metadata. The largest absolute PyTorch versus NumPy action difference on the four final seed-100 observation sequences was 0.00000231.

## How training worked

1. **Imitation warm start.** [collect.py](collect.py) used the archived V1 hybrid as an offline labeler, with cruise anticipation disabled. Noise on applied actions created recovery examples. Initial collection used 128 randomized episodes per task, yielding 503,625 labeled steps. The student saw sensor observations and action labels. It did not receive V1's internal state or derived control targets.
2. **DAgger.** Student and teacher actions were mixed during additional rollouts. V1 labeled states the student reached. The student trained on accumulated data, with extra weight on the new examples. Camera scale and lag, phase timing and failure time varied during collection. The selected networks use one DAgger round for cruise, slalom and landing and two for intercept. Additional candidate rounds were evaluated and discarded. In all, data collection produced 1,333,590 labeled steps.
3. **Deep training.** [learn.py](learn.py) backpropagated through 96-tick windows using batches of 64 on the RTX 3060 Ti. It used AdamW with gradient norm clipping, a one-cycle learning rate and squared action error. The loss weights were 1.0, 1.5 and 0.44 on roll, pitch and centered throttle. The first 20 ticks of interior windows provided recurrent warm-up. Each selected model received 2,200 initial gradient updates plus 1,600 DAgger updates. Intercept received 2,200 more.
4. **Reward optimization.** [evolve.py](evolve.py) applied antithetic evolution strategies to every learned layer, including the GRU. Each generation evaluated four opposite pairs of weight perturbations on common random seeds, one standard flight and one shifted flight per candidate. Rank differences within each seed determined a joint parameter update. This stage used simulator returns without teacher labels. Across all candidate branches it evaluated 118 generations and 1,760,852 training steps. The retained branches account for the 60 generations in the table.
5. **Fitness and selection.** [rollout.py](rollout.py) combines benchmark score, a success bonus and penalties for crashes, stall fraction and squared changes in action. Cruise and gates add scaled episode return. Vision tasks add visibility credit, intercept penalizes duration, and landing adds touchdown credit and penalties for distance and vertical speed. Selection considered dev performance and separate shifted validation flights starting at seed 25500. The final stress sets below were run only after selection.

The remote Windows desktop used a private Python 3.13 environment and PyTorch 2.11.0+cu128. The GPU allocator was limited to 30% of device memory. CPU environment pools were capped at four workers per machine. The laptop collected initial demonstrations, ran the cruise and slalom ES searches and verified the submission. Remote workers collected DAgger rollouts and ran the intercept and landing ES searches. A concurrent local CPU warm-start trial was retired once the GPU was available. Its parameters are excluded from V2.

[training_log.csv](training_log.csv) reports the selected lineage at evaluation points. Step counts optimizer updates followed by ES generations. Wall time is cumulative measured optimizer and ES runtime for that task's retained lineage, excluding demo collection, transfers, independent checks and discarded branches. Mean reward is the unmodified mean episode return on dev. The fitness used to update the policy is separate. [lineage.json](lineage.json) links the exports to checkpoints. The [ES audit](logs/check_es.log) exactly reproduced all 60 retained updates from the recorded paired fitnesses and random seeds, yielding zero difference from the shipped networks.

## Additional tests and limitations

These are internal validation conditions. The official hidden test and Tier-2 seed sets were not run. The [192 additional episodes](stress.json) used disjoint seeds 42100–42123 and 42200–42223. Each entry below gives mean score, successes and crashes.

| Task | Standard, 24 flights | Shifted, 24 flights |
|---|---|---|
| Cruise | 80.20 · 22 · 0 | 77.79 · 22 · 0 |
| Slalom | 96.54 · 24 · 0 | 96.77 · 24 · 0 |
| Intercept | 92.68 · 21 · 0 | 97.37 · 23 · 0 |
| Landing | 92.98 · 16 · 3 | 92.47 · 14 · 3 |
| **Total** | **362.40 / 400 · 83 · 3** | **364.40 / 400 · 83 · 3** |

Shifted flights varied phase timing, camera lag from four to ten ticks, dropout, jitter, apparent object size through physical radii, and failure timing. Different seeds make the two columns unpaired. Landing produced six crashes and twelve additional touchdowns outside the zone across the two sets. Camera changes occasionally led to missed intercepts, and large cruise changes could exceed the tracking tolerance. No opponent trials or physical flights were run. These policies have only been assessed in simulation.

## Replay and reproducibility guide

The [progression replays](progression_replays/) are seed-100 Recorder exports. Each includes the complete task metadata. Early uses the initial random network, mid uses the first 2,200-update imitation fit, and final uses the selected ES checkpoint. Matching NPZs are in [checkpoints/progression](checkpoints/progression/). The intermediate file named *_mid.npz directly under checkpoints is a separate diagnostic taken one eighth of the way through the first fit. Use the progression subfolder for exact reproduction.

The [silent comparison film](astra_6_3_v2_progression.mp4) is a 36.92-second, 1920 × 1080, 25 fps H.264 visualization. Its aircraft markers and altitude scale are enlarged for readability. The displayed paths, speed and task geometry are viewer telemetry. The model never receives the replay metadata.

Run these commands from Training Codex with the frozen benchmark and simulator in their original sibling directories.

```powershell
$env:PYTHONPATH = ".."
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:OPENBLAS_NUM_THREADS = "1"
python verify.py --submission ".\submission.py" --split dev --save-replays
python audit.py
python check_es.py
python stress.py
```

Only submission.py and weights are needed for benchmark inference. The optional audit.py --torch check also needs PyTorch. The full training archive contains the datasets used for the selected lineage. To retrain from them, use a separate working copy because these commands regenerate checkpoints, logs and weights. GPU training can vary slightly across driver and library versions.

```powershell
python learn.py 0123 0 2200
python learn.py 0123 1 1600
python learn.py 2 2 2200
python evolve.py 01 bc1 6 es 16000 1.0
python evolve.py 0 es2 16 track 33000 0.85
python evolve.py 1 es6 16 fast 26000 1.45
python evolve.py 2 bc2 18 camera 35000 0.55
python evolve.py 3 bc1 8 es 18000 0.32
python evolve.py 3 es8 24 land 37000 0.58
python export.py track16 fast16 camera10 land2
```

Recollecting demonstrations with collect.py additionally requires the local v1_hybrid_backup directory. The original collection calls used stage, count, starting seed and task indices of 0 128 12000 0123, then 1 72 13000 0123, then 2 96 14000 2301, interleaved with the respective fits. Stage 3 was an auxiliary experiment. The archived V1 files remain separate from the V2 submission.

