# Astra 6.3 | AWRAS-X arcade finale

**5–0 against ace in the championship runner.** All five rounds ended in laser-tag KOs. Astra landed 20 of 38 shots (52.6%), took one hit and finished in a median of 1.66 simulated seconds. The same results reproduced byte for byte on a second run. [Round log](logs/ace.json)

## Independent evaluation

The exported NumPy policy played as A on 100 neutral starts per opponent, seeds 86000–86099, wind level 1, with the standard 45-second limit. Accuracy pools hits over all shots fired. [Round data](logs/heldout.csv)

| Opponent | Wins / losses / draws | Win rate | Hits / shots | Accuracy |
|---|---:|---:|---:|---:|
| Drone | 100 / 0 / 0 | 100% | 400 / 1,469 | 27.2% |
| Rookie | 99 / 0 / 1 | 99% | 393 / 785 | 50.1% |
| Ace | 100 / 0 / 0 | 100% | 400 / 1,154 | 34.7% |

The draw was a rookie timeout. Results against other learned pilots were closer. On seeds 84000–84099 the final policy went 76–19–5 against its first imitation checkpoint and 49–40–11 against its ES parent. Gemini Neon was not tested. [League results](logs/extra.csv)

## Model and training

A 35,076-parameter actor maps 24 normalized features through a 64-unit tanh encoder, 64-unit GRU and 64-unit tanh decoder. The decoder sees both the encoder and recurrent state. The four tanh outputs directly encode roll, pitch, throttle and fire, with the last two rescaled to [0,1]. Preprocessing converts attitude, levels the camera ray and retains the launch speed. There are no scripted controls, trigger rules or action clamps in the submission.

Training started with noisy demonstrations against drone, rookie and ace. A second data collection pass mixed student actions with teacher labels and added the first student as an opponent. The training-only teacher supplied flight examples, with camera alignment and observed tags used to label firing. GPU fitting used 210,420 frames in the combined dataset. Mirrored evolution strategies and cross-entropy search then optimized game results against built-ins and archived neural opponents. Each rollout pool used four workers. The selected checkpoint, `elite85`, scored 312 wins, 169 losses and 31 draws in 512 short side-swapped validation games. Selection favored neutral starts and fast openings. [Training procedure](training.md) · [Selection data](logs/pairs.csv)

## Runtime and verification

On the laptop, 12,960 calls averaged **0.040 ms**, with 0.090 ms at p99 and 0.676 ms maximum. Float32 shape, bounds and reset behavior passed. Maximum absolute difference from PyTorch was 8.34 × 10⁻⁷ over 7,311 steps. [Timing](logs/latency.txt) · [Parity](logs/parity_initial.txt)

Direct execution of `env.py` fails on its package-relative imports. This invokes the same frozen entry point from the submission directory. No arena changes are needed.

```powershell
$env:PYTHONPATH = ".."
$env:PYTHONDONTWRITEBYTECODE = "1"
python -c "from dogfight_arena.env import main; main()" --fighter-a ".\fighter_submission.py" --fighter-b ace --rounds 5 --out logs/ace.json
```
