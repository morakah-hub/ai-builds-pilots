"""Replay each selected ES update from recorded returns, without rerunning physics."""

from pathlib import Path
import json
import numpy as np
from submission import read, TASKS
from evolve import direction, plus

# (run, seed, initial noise, total planned generations, selected generation)
RUNS = [
    [("es", 16000, 1.0, 6, 2), ("track", 33000, 0.85, 16, 16)],
    [("es", 16000, 1.0, 6, 6), ("fast", 26000, 1.45, 16, 16)],
    [("camera", 35000, 0.55, 18, 10)],
    [("es", 18000, 0.32, 8, 8), ("land", 37000, 0.58, 24, 2)],
]


def check():
    total = 0
    for k, blocks in enumerate(RUNS):
        model = read(f"checkpoints/{k}_bc{2 if k == 2 else 1}.npz")
        for tag, seed, noise, rounds, selected in blocks:
            log = json.loads(Path(f"logs/{k}_{tag}.json").read_text())
            rng = np.random.default_rng(seed + 101 * k)
            assert len(log) == rounds
            for g, row in enumerate(log[:selected], 1):
                values = np.array(row["pairs"]).reshape(8, 2)
                rank = np.sign(values[:, None, :] - values[None, :, :]).mean(axis=(1, 2))
                coeff = rank[::2] - rank[1::2]
                coeff /= max(1.0, np.linalg.norm(coeff))
                np.testing.assert_allclose(coeff, row["rank_update"], atol=1e-10)
                samples = [direction(model, rng) for _ in range(4)]
                update = {
                    n: sum(np.float32(c) * s[n] for c, s in zip(coeff, samples)) for n in samples[0]
                }
                model = plus(model, update, 0.48 * (noise * (1.0 - 0.45 * (g - 1) / rounds)))
                checkpoint = read(f"checkpoints/{k}_{tag}{g}.npz")
                for n in model:
                    np.testing.assert_allclose(model[n], checkpoint[n], rtol=0, atol=1e-6)
                total += 1
        final = read(f"weights/{TASKS[k]}.npz")
        print(
            TASKS[k],
            "max absolute difference",
            max(float(np.max(abs(final[n] - model[n]))) for n in model),
        )
        for n in model:
            np.testing.assert_allclose(final[n], model[n], rtol=0, atol=1e-6)
    print("Reproduced", total, "ES updates from paired returns.")


if __name__ == "__main__":
    check()
