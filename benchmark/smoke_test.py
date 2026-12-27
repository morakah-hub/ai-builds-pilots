"""Fast sanity test verifying all 4 frozen benchmark tasks, NoseCamera, and speed."""
from __future__ import annotations

import time
import numpy as np

from benchmark.tasks import BENCHMARK_TASKS, make_env


def main() -> None:
    for name in BENCHMARK_TASKS:
        env = make_env(name, randomize=True)
        obs, _ = env.reset(seed=100)
        assert np.all(np.isfinite(obs)), f"Non-finite reset obs on {name}"
        t0 = time.perf_counter()
        steps = 0
        done = False
        while not done:
            action = np.array([0.0, 0.0, 0.65], dtype=np.float32)
            obs, reward, terminated, truncated, info = env.step(action)
            assert np.all(np.isfinite(obs)), f"Non-finite step obs on {name}"
            assert np.isfinite(reward), f"Non-finite reward on {name}"
            steps += 1
            done = bool(terminated or truncated)
        dt = max(time.perf_counter() - t0, 1e-6)
        print(
            f"{name:26s} | obs_dim={obs.shape[0]:2d} | steps={steps:4d} ({steps/dt:6.0f} sps) "
            f"| naive_score={info['score']:5.1f} | crashed={str(info['crashed']):5s} "
            f"| landed={str(info['landed']):5s} | cam_vis={info['camera_visible_frac']:.2f}"
        )


if __name__ == "__main__":
    main()
