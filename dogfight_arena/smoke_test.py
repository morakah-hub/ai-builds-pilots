"""Smoke test for AWRAS-X Laser-Tag Dogfight Arena."""
from __future__ import annotations

import time
import numpy as np

from dogfight_arena.env import DogfightArenaEnv, run_championship_round
from dogfight_arena.opponents import make_opponent


def main() -> None:
    env = DogfightArenaEnv(opponent="drone", scenario="advantage")
    obs, _ = env.reset(seed=42)
    assert obs.shape == (35,), f"Expected 35D obs, got {obs.shape}"
    ace = make_opponent("ace")
    t0 = time.perf_counter()
    steps = 0
    done = False
    while not done:
        a = ace(obs, reset=(steps == 0))
        obs, r, term, trunc, info = env.step(a)
        steps += 1
        done = term or trunc
    dt = max(time.perf_counter() - t0, 1e-6)
    print(
        f"Ace vs Drone: {steps} steps ({steps/dt:.0f} sps) | winner={info['winner']} ({info['reason']}) "
        f"| HP={info['hp']} | shots={info['shots_fired']} | hits={info['hits_landed']}"
    )

    # Now test full Ace vs Rookie match with replay export
    res = run_championship_round(make_opponent("ace"), make_opponent("rookie"), "Ace", "Rookie", seed=7000)
    print(f"Ace vs Rookie: winner={res['winner']} ({res['reason']} @ {res['duration_s']}s) | HP {res['hp_a']:.0f}-{res['hp_b']:.0f} | Hits {res['hits_a']}/{res['shots_a']} vs {res['hits_b']}/{res['shots_b']}")


if __name__ == "__main__":
    main()
