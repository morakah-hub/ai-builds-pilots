"""Observation-only demonstration and DAgger collection. V1 is a training labeler only."""

import os, sys

os.environ["OPENBLAS_NUM_THREADS"] = "1"
from pathlib import Path
from multiprocessing import Pool
import numpy as np
from benchmark.tasks import make_env, BENCHMARK_TASKS as TASKS
from v1_hybrid_backup.submission import AgentSubmission as Expert, clip, wrap, atan2


def cruise_now(self, o, bank, yaw):
    # No anticipation. Relabel cruise with exclusively the current observed command.
    e = wrap(atan2(o[23], o[24]) + yaw - self.yest)
    b = -clip(2.65 * e, -0.97, 0.97)
    climb = clip(1.26 * 30 * o[22], -5.0, 10.1)
    if self.n < 75:
        b = 0.0
        climb = min(climb, max(3.0, 0.51 * self.v))
    elif self.v < 15:
        climb = min(climb, max(0.0, 8.0 + 2.7 * (self.v - 15)))
    return b, climb, o[27] * 20


def episode(arg):
    k, seed, stage = arg
    name = TASKS[k]
    expert = Expert().load_policy(name)
    if k == 0:
        expert.cruise = cruise_now.__get__(expert)
    if stage:
        from submission import AgentSubmission

        agent = AgentSubmission().load_policy(name)
    env = make_env(name, randomize=True)
    rng = np.random.default_rng(70323 + seed)
    if stage >= 3 and k in (1, 2):
        from benchmark.camera import CameraConfig, NoseCamera

        env.task.camera = NoseCamera(
            CameraConfig(uv_noise_std=rng.uniform(0.012, 0.023), dropout_prob=rng.uniform(0.04, 0.13))
        )
    obs, _ = env.reset(seed=seed)
    if k == 0:
        env.task._phases = [
            (s, *p[1:]) for s, p in zip([0.0, rng.uniform(6, 13), rng.uniform(15, 23)], env.task._phases)
        ]
    if k == 3:
        env.task.FAIL_TIME = rng.uniform(0.75, 5.0)
    mag = rng.uniform(0.25, 1.0) if seed % 4 else 0.08
    offset = np.zeros(3)
    camera_scale = rng.uniform(0.6, 1.26) if seed % 3 else 1.0
    lag = int(rng.integers(0, 4)) if seed % 3 else 0
    if stage >= 3:
        mag *= 0.6
        camera_scale = rng.uniform(0.51, 1.15)
        lag = int(rng.choice([0, 0, 1, 2, 2, 3, 4]))
    data = []
    camera = []
    mix = 0.0
    for t in range(2000):
        label = expert(obs)
        x = obs.copy()
        if k in (1, 2):
            camera.append(obs[22:27])
            x[22:27] = camera[max(0, t - lag)]
            x[25] = min(1.0, x[25] * camera_scale)
        data.append(np.r_[x, label])
        if stage:
            student = agent(x, reset=t == 0)
            if t % 110 == 0:
                mix = (
                    rng.choice([0.25, 0.68, 0.92, 1.0])
                    if stage == 1
                    else rng.choice([0.7, 0.92, 1.0, 1.0])
                )
            if stage >= 3:
                mix *= 0.66 if seed % 3 == 0 else 0.94
            if hasattr(expert, "last_th"):
                expert.last_th = student[2]
            label = (1 - mix) * label + mix * student
        if t % 10 == 0:
            offset = rng.normal(size=3) * [0.133, 0.10, 0.116] * mag
        noise = offset + rng.normal(size=3) * [0.075, 0.061, 0.065] * mag
        a = label + noise * (0.38 if stage else 1.0)
        obs, _, end, trunc, info = env.step(a.clip([-1, -1, 0], 1))
        if stage >= 3 and k == 2 and t - expert.last_seen > 30 and t > 50:
            break
        if end or trunc:
            break
    return np.asarray(data, np.float32), info["score"]


if __name__ == "__main__":
    stage, count, start = map(int, sys.argv[1:4])
    Path("data").mkdir(exist_ok=True)
    with Pool(4) as pool:
        for k in map(int, sys.argv[4]):
            results = list(pool.imap(episode, [(k, start + i, stage) for i in range(count)]))
            arr = [r[0] for r in results]
            np.savez(f"data/{k}_{stage}.npz", data=np.vstack(arr), lengths=np.array(list(map(len, arr))))
            print(
                k,
                stage,
                len(arr),
                sum(map(len, arr)),
                round(np.mean([r[1] for r in results]), 2),
                flush=True,
            )
