"""Closed-loop evaluations and replay capture. No privileged input to the actor."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
from pathlib import Path
from multiprocessing import Pool
import sys
import numpy as np
from benchmark.tasks import make_env, DEV_SEEDS
from benchmark.camera import CameraConfig, NoseCamera
from awras_sim import Recorder
from submission import Policy, read, TASKS


def run(arg):
    k, seed, path, shift, replay = arg
    task = TASKS[k]
    agent = Policy(k, read(path) if isinstance(path, (str, Path)) else path)
    env = make_env(task, randomize=True)
    rng = np.random.default_rng(seed + 292722)
    if shift:
        if k in (1, 2, 3):
            env.task.camera = NoseCamera(
                CameraConfig(
                    delay_steps=int(rng.integers(4, 11)),
                    dropout_prob=rng.uniform(0.05, 0.14),
                    uv_noise_std=rng.uniform(0.012, 0.024),
                )
            )
        if k == 1:
            env.task.GATE_RADIUS *= rng.uniform(0.77, 1.12)
        if k == 2:
            env.task.TARGET_RADIUS *= rng.uniform(0.58, 1.25)
        if k == 3:
            env.task.FAIL_TIME = rng.uniform(0.65, 5.2)
    o, _ = env.reset(seed=seed)
    if shift and k == 0:
        env.task._phases = [
            (s, *p[1:]) for s, p in zip([0.0, rng.uniform(6, 13), rng.uniform(15, 23)], env.task._phases)
        ]
    if replay:
        rec = Recorder(
            f"astra_6_3_{task}_{replay}",
            pilot="Astra 6.3",
            metadata={"stage": replay, "seed": seed, "model": "Astra 6.3", "version": 2},
        )
    reward = 0.0
    n = 0
    rough = 0.0
    prev = None
    while True:
        a = agent(o, reset=n == 0)
        o, r, end, timeout, info = env.step(a)
        if replay:
            rec.add(env.sim, a)
        reward += r
        n += 1
        if prev is not None:
            rough += float(np.square(a - prev).sum())
        prev = a
        if end or timeout:
            break
    if replay:
        rec.metadata.update(env.task.export_metadata())
        rec.metadata.update(score=info["score"], success=info["success"])
        p = rec.save("progression_replays")
        expected = p.with_name(rec.name + ".json")
        if p != expected:
            p.replace(expected)
    fit = (
        info["score"]
        + 7.0 * info["success"]
        - 12.0 * info["crashed"]
        - 5 * info["stall_frac"]
        - 6 * rough / n
    )
    if k == 0:
        fit += 0.35 * reward
    if k == 1:
        fit += 0.018 * reward + 1.8 * info["camera_visible_frac"]
    if k == 2:
        fit += 3 * info["camera_visible_frac"] - 0.23 * env.sim.t
    if k == 3:
        fit += (
            7 * info["landed"]
            - min(12.0, 0.055 * info["lz_dist_m"])
            - min(12.0, abs(float(env.sim.vel[2])) * 2)
        )
    return dict(seed=seed, shift=shift, task=task, reward=reward, fitness=fit, steps=n, **info)


def stats(rows):
    return np.array(
        [np.mean([r[key] for r in rows]) for key in ("reward", "score", "success", "crashed", "fitness")]
    )


if __name__ == "__main__":
    with Pool(4) as pool:
        for k in map(int, sys.argv[1]):
            file = sys.argv[2].format(k=k, name=TASKS[k])
            seeds = (
                DEV_SEEDS
                if len(sys.argv) < 4
                else range(int(sys.argv[3]), int(sys.argv[3]) + int(sys.argv[4]))
            )
            rows = pool.map(run, [(k, s, file, len(sys.argv) > 5, None) for s in seeds])
            print(
                k,
                file,
                np.round(stats(rows), 3),
                "episodes",
                [
                    (
                        r["seed"],
                        round(r["score"], 1),
                        "X" if r["crashed"] else "+" if r["success"] else "-",
                    )
                    for r in rows
                ],
                flush=True,
            )
