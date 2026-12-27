"""Antithetic evolution strategy on the direct policy, with on-policy environment rewards."""

import numpy as np
from multiprocessing import Pool
import time, json, sys
from submission import TASKS, read
from rollout import run, stats, DEV_SEEDS


def direction(base, rng):
    # Perturb all trained layers with fan-in scaling. Keep sensor normalization fixed.
    delta = {}
    for key, v in base.items():
        if key in ("mean", "scale"):
            continue
        scale = {"enc": 0.025, "gru": 0.019, "fc": 0.028, "deep": 0.038, "out": 0.055}[key.split(".")[0]]
        scale *= 1 / np.sqrt(v.shape[-1]) if v.ndim == 2 else 0.18
        delta[key] = rng.standard_normal(v.shape, dtype=np.float32) * np.float32(scale)
    return delta


def plus(base, dx, alpha):
    return {key: w + np.float32(alpha) * dx[key] if key in dx else w for key, w in base.items()}


def optimize(pool, k, initial, rounds, tag, seed, noise):
    rng = np.random.default_rng(seed + 101 * k)
    net = read(f"checkpoints/{k}_{initial}.npz")
    start = time.perf_counter()
    steps = 0
    log = []
    for g in range(1, rounds + 1):
        sigma = noise * (1.0 - 0.45 * (g - 1) / rounds)
        directions = [direction(net, rng) for _ in range(4)]
        variants = [plus(net, d, s * sigma) for d in directions for s in (1, -1)]
        args = [(k, seed + g * 10 + j, w, j == 1, None) for w in variants for j in (0, 1)]
        training = pool.map(run, args, chunksize=1)
        steps += sum(x["steps"] for x in training)
        values = np.array([r["fitness"] for r in training]).reshape(4, 2, 2)

        # Rank within a common environment seed. Signs are paired to remove seed difficulty.
        def ranks(f):
            h = f.ravel()
            return np.sign(h[:, None] - h[None, :]).mean(axis=1).reshape(4, 2)

        ranked = (ranks(values[:, :, 0]) + ranks(values[:, :, 1])) * 0.5
        diff = ranked[:, 0] - ranked[:, 1]
        diff /= max(1.0, float(np.linalg.norm(diff)))
        dx = {
            key: sum(np.float32(c) * d[key] for c, d in zip(diff, directions)) for key in directions[0]
        }
        net = plus(net, dx, 0.48 * sigma)
        name = f"{tag}{g}"
        np.savez(f"checkpoints/{k}_{name}.npz", **net)
        row = dict(
            task=TASKS[k],
            iteration=g,
            checkpoint=name,
            initial=initial,
            steps=steps,
            train=stats(training).tolist(),
            pairs=values.tolist(),
            rank_update=diff.tolist(),
        )
        if g in (1, rounds) or g % 2 == 0:
            dev = pool.map(run, [(k, s, net, False, None) for s in DEV_SEEDS])
            row["dev"] = stats(dev).tolist()
            row["episodes"] = dev
        row["elapsed"] = round(time.perf_counter() - start, 3)
        log.append(row)
        with open(f"logs/{k}_{tag}.json", "w") as f:
            json.dump(log, f, indent=2)
        print(
            k,
            name,
            steps,
            "train",
            np.round(row["train"], 3),
            "dev",
            np.round(row.get("dev", []), 3),
            row["elapsed"],
            flush=True,
        )


if __name__ == "__main__":
    with Pool(4) as pool:
        for k in map(int, sys.argv[1]):
            optimize(
                pool, k, sys.argv[2], int(sys.argv[3]), sys.argv[4], int(sys.argv[5]), float(sys.argv[6])
            )
