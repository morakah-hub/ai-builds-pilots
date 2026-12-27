"""Fly five scripted demo flights and save them to ``replays/``.

They use a simple guidance rule on top of INAV angle mode. They exist to try
the multi-ghost viewer, not as benchmark baselines.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from awras_sim import AwrasEnv, FreeFlightTask, LaunchParams, Recorder, Start, WindParams  # noqa: E402


def clamp(v: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, v))


def follow(waypoints: list[tuple[float, float, float]], speed: float, reach: float = 14.0):
    """Policy that flies through waypoints in a loop."""
    i = [0]

    def policy(s) -> np.ndarray:
        target = np.array(waypoints[i[0]])
        d = target - s.pos
        if math.hypot(d[0], d[1]) < reach:
            i[0] = (i[0] + 1) % len(waypoints)
        heading = math.atan2(s.vel[1], s.vel[0])
        err = (math.atan2(d[1], d[0]) - heading + math.pi) % (2 * math.pi) - math.pi
        roll = clamp(-1.8 * err)
        pitch = clamp(0.03 * d[2] - 0.05 * s.vel[2])
        throttle = clamp(0.42 + 0.10 * (speed - s.airspeed) + 0.10 * abs(roll) + 0.02 * d[2], 0.0, 1.0)
        return np.array((roll, pitch, throttle))
    return policy


def aerobatics(s) -> np.ndarray:
    """Loop, then rolls, in direct mode."""
    t, (roll, _, _) = s.t, s.euler
    hold = lambda: np.array((clamp(-1.2 * roll), clamp(0.03 * (60 - s.pos[2]) - 0.06 * s.vel[2]), 0.6))
    if 3.0 < t < 5.6:
        return np.array((clamp(-0.4 * s.omega[0]), 0.62, 1.0))
    if 10.0 < t < 11.05 or 15.0 < t < 16.9:
        return np.array((1.0 if t < 12 else -1.0, 0.0, 0.75))
    return hold()


oval = [(90, 0, 25), (125, 40, 28), (90, 80, 30), (-90, 80, 30), (-125, 40, 28), (-90, 0, 25)]
slalom = [(-60, 14, 14), (-20, -14, 14), (20, 14, 14), (60, -14, 14), (110, 10, 18), (90, 65, 24), (-110, 65, 24), (-125, 20, 18)]
eight = [(60, 0, 30), (100, 40, 32), (60, 80, 34), (0, 40, 34), (-60, 0, 34), (-100, 40, 32), (-60, 80, 30), (0, 40, 30)]


def catapult_circuit():
    """Launch, climb out, then join the oval."""
    circuit = follow(oval, 18)
    return lambda s: np.array((clamp(-1.2 * s.euler[0]), 0.25, 1.0)) if s.t < 2.5 else circuit(s)


FLIGHTS = (
    ("demo-oval", follow(oval, 18), "inav_angle", 45, Start((-120, 0, 25), 0, 16), 0),
    ("demo-slalom", follow(slalom, 15, 12), "inav_angle", 45, Start((-120, 6, 18), 0, 15), 0),
    ("demo-figure-eight-wind", follow(eight, 17), "inav_angle", 45, Start((-120, -6, 32), 0, 16), 2),
    ("demo-aerobatics", aerobatics, "direct", 20, Start((-160, 12, 60), 0, 22), 0),
    ("demo-catapult", catapult_circuit(), "inav_angle", 45, Start((-120, 0, 0), launch=LaunchParams.catapult()), 1),
)

if __name__ == "__main__":
    for name, policy, mode, seconds, start, wind in FLIGHTS:
        env = AwrasEnv(FreeFlightTask(seconds, start), mode, wind=WindParams.level(wind))
        env.reset(seed=0)
        rec = Recorder(name, pilot="scripted", metadata={"control_mode": mode, "wind_level": wind})
        done = False
        while not done:
            action = policy(env.sim)
            _, _, crashed, timeout, _ = env.step(action)
            rec.add(env.sim, action)
            done = crashed or timeout
        (ROOT / "replays" / f"{name}.json").unlink(missing_ok=True)
        path = rec.save(ROOT / "replays")
        F = np.array(rec.frames)
        print(f"{path.name:32} {rec.frames[-1][0]:5.1f} s  crashed={rec.crashed}  alt {F[:,3].min():.0f}-{F[:,3].max():.0f} m"
              f"  V {F[:,11].min():.0f}-{F[:,11].max():.0f} m/s  x {F[:,1].min():.0f}..{F[:,1].max():.0f}  y {F[:,2].min():.0f}..{F[:,2].max():.0f}")
