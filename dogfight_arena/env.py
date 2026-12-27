"""Gymnasium Environment & Championship Runner for AWRAS-X Laser-Tag Dogfight Arena."""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable

import gymnasium as gym
import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
_SIM_DIR = _ROOT / "Environment Claude"
for _p in (str(_ROOT), str(_SIM_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from awras_sim import Recorder  # noqa: E402
from .airframe import BlasterConfig, DogfightArena, OBS_DIM  # noqa: E402
from .opponents import make_opponent  # noqa: E402


class DogfightArenaEnv(gym.Env):
    """Single-agent Gymnasium wrapper for training an AWRAS-X laser-tag fighter pilot.

    Action space (4D float32): ``[roll, pitch, throttle, fire]``
      - roll in [-1, 1], pitch in [-1, 1], throttle in [0, 1], fire in [0, 1] (>0.5 shoots)
    Observation space (35D float32):
      - 0:22  Noisy onboard sensors (SensorParams: pos, vel, vel_body, quat, omega, airspeed, alpha, beta, elevons, thr)
      - 22:27 Simulated 66x51 deg 12.5 Hz Nose Camera opponent detection [visible, u, v, size, age_norm]
      - 27:29 Coarse 30-deg RWR bearing to opponent [sin, cos]
      - 29    Coarse altitude band (-1, 0, +1)
      - 30    Radar range (dist / 200)
      - 31    Blaster heat [0, 1]
      - 32    Blaster ready flag (0 or 1)
      - 33    Own HP fraction [0, 1]
      - 34    RWR threat warning (1 if opponent pointing at you within 25 deg & <170 m)
    """

    metadata = {"render_modes": [], "render_fps": 50}

    def __init__(
        self,
        opponent: str | Callable[[np.ndarray, bool], np.ndarray] = "ace",
        scenario: str = "neutral",
        wind_level: int = 1,
        max_seconds: float = 45.0,
    ) -> None:
        self.arena = DogfightArena(BlasterConfig(), wind_level=wind_level, max_seconds=max_seconds)
        self._opp_spec = opponent
        self._opp_fn = make_opponent(opponent) if isinstance(opponent, str) else opponent
        self.scenario = scenario
        self._opp_obs = np.zeros(OBS_DIM, dtype=np.float32)
        self._first = True
        self.action_space = gym.spaces.Box(
            np.array([-1.0, -1.0, 0.0, 0.0], dtype=np.float32),
            np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32),
        )
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (OBS_DIM,), dtype=np.float32)

    def set_opponent(self, opponent: str | Callable[[np.ndarray, bool], np.ndarray]) -> None:
        self._opp_spec = opponent
        self._opp_fn = make_opponent(opponent) if isinstance(opponent, str) else opponent

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        s = int(self.np_random.integers(0, 2**31 - 1)) if seed is None else int(seed)
        obs0, obs1 = self.arena.reset(seed=s, scenario=self.scenario)
        self._opp_obs = obs1
        self._first = True
        return obs0, {}

    def step(self, action):
        a0 = np.asarray(action, dtype=np.float32).reshape(4)
        a1 = np.asarray(self._opp_fn(self._opp_obs, reset=self._first), dtype=np.float32).reshape(4)
        self._first = False

        obs0, obs1, info = self.arena.step(a0, a1)
        self._opp_obs = obs1

        # Dense combat reward (agents may override in training wrappers)
        reward = 0.0
        if obs0[22] > 0.5:  # opponent visible in nose camera
            aim = math.hypot(float(obs0[23]), float(obs0[24]))
            reward += 0.06 * max(0.0, 1.0 - aim)
        if info["hits"][0] > 0:
            reward += 30.0 * info["hits"][0]
        if info["hits"][1] > 0:
            reward -= 18.0 * info["hits"][1]
        if info["fired"][0] and (obs0[22] < 0.5 or math.hypot(float(obs0[23]), float(obs0[24])) > 0.45):
            reward -= 0.15  # penalize wild blind firing / overheating
        if info["done"]:
            if info["winner"] == 0:
                reward += 60.0
            elif info["winner"] == 1:
                reward -= 50.0

        terminated = bool(info["done"] and info["reason"] != "timeout_draw" and info["reason"] != "hp_advantage")
        truncated = bool(info["done"] and not terminated)
        return obs0, float(reward), terminated, truncated, info


def load_fighter_submission(sub_path: Path):
    spec = importlib.util.spec_from_file_location("fighter_sub_" + sub_path.parent.name, sub_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {sub_path}")
    mod = importlib.util.module_from_spec(spec)
    sub_dir = str(sub_path.parent.resolve())
    if sub_dir not in sys.path:
        sys.path.insert(0, sub_dir)
    spec.loader.exec_module(mod)
    return mod.FighterSubmission()


def run_championship_round(
    pol_a,
    pol_b,
    name_a: str,
    name_b: str,
    seed: int,
    save_dir: Path | None = None,
) -> dict[str, Any]:
    arena = DogfightArena(BlasterConfig(), wind_level=1, max_seconds=45.0)
    obs_a, obs_b = arena.reset(seed=seed, scenario="neutral")

    slug_a = "".join(c.lower() if c.isalnum() else "_" for c in name_a).strip("_")
    slug_b = "".join(c.lower() if c.isalnum() else "_" for c in name_b).strip("_")
    rec_a = Recorder(f"awrasx_{slug_a}_vs_{slug_b}_s{seed}_A", pilot=name_a)
    rec_b = Recorder(f"awrasx_{slug_a}_vs_{slug_b}_s{seed}_B", pilot=name_b)
    hp_track: list[list[float]] = []
    cam_a_log: list[list[float]] = []
    cam_b_log: list[list[float]] = []

    first = True
    info: dict[str, Any] = {}
    while not arena.done:
        aa = np.asarray(pol_a(obs_a, reset=first), dtype=np.float32).reshape(4)
        ab = np.asarray(pol_b(obs_b, reset=first), dtype=np.float32).reshape(4)
        first = False
        obs_a, obs_b, info = arena.step(aa, ab)
        rec_a.add(arena.sims[0], aa[:3])
        rec_b.add(arena.sims[1], ab[:3])
        hp_track.append([round(arena.t, 3), arena.hp[0], arena.hp[1], round(arena.heat[0], 2), round(arena.heat[1], 2)])
        ra, rb = arena.cams[0].reading, arena.cams[1].reading
        cam_a_log.append([round(arena.t, 3), ra.visible, round(ra.u, 3), round(ra.v, 3), round(ra.size, 3)])
        cam_b_log.append([round(arena.t, 3), rb.visible, round(rb.u, 3), round(rb.v, 3), round(rb.size, 3)])

    winner_name = name_a if arena.winner == 0 else (name_b if arena.winner == 1 else "draw")
    shared_meta = {
        "airframe": "awras_x",
        "arena_mode": "laser_tag_dogfight",
        "seed": seed,
        "winner": winner_name,
        "reason": arena.reason,
        "shots_fired": arena.shots_fired,
        "hits_landed": arena.hits_landed,
        "final_hp": arena.hp,
        "bolts": arena.bolt_log,
        "hits": arena.hit_log,
        "hp_track": hp_track,
    }
    rec_a.metadata.update({**shared_meta, "side": 0, "camera_frames": cam_a_log})
    rec_b.metadata.update({**shared_meta, "side": 1, "camera_frames": cam_b_log})

    saved = []
    if save_dir is not None:
        saved.append(str(rec_a.save(save_dir)))
        saved.append(str(rec_b.save(save_dir)))

    return {
        "seed": seed,
        "winner": winner_name,
        "reason": arena.reason,
        "duration_s": round(arena.t, 2),
        "hp_a": arena.hp[0],
        "hp_b": arena.hp[1],
        "shots_a": arena.shots_fired[0],
        "hits_a": arena.hits_landed[0],
        "shots_b": arena.shots_fired[1],
        "hits_b": arena.hits_landed[1],
        "replays": saved,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate or run AWRAS-X Laser-Tag Dogfight Championship.")
    parser.add_argument("--fighter-a", type=Path, required=True, help="Path to fighter_submission.py")
    parser.add_argument("--fighter-b", type=str, default="ace", help="Path to fighter_submission.py OR 'drone'/'rookie'/'ace'")
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--save-replays", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    sub_a = load_fighter_submission(args.fighter_a.resolve())
    pol_a = sub_a.load_policy()
    name_a = getattr(sub_a, "model_name", args.fighter_a.parent.name)

    if args.fighter_b in ("drone", "rookie", "ace"):
        pol_b = make_opponent(args.fighter_b)
        name_b = f"Scripted_{args.fighter_b.title()}"
    else:
        sub_b = load_fighter_submission(Path(args.fighter_b).resolve())
        pol_b = sub_b.load_policy()
        name_b = getattr(sub_b, "model_name", Path(args.fighter_b).parent.name)

    save_dir = (_ROOT / "dogfight_arena" / "replays") if args.save_replays else None
    results = []
    wa = wb = dr = 0
    for i in range(args.rounds):
        r = run_championship_round(pol_a, pol_b, name_a, name_b, seed=7000 + i, save_dir=save_dir)
        results.append(r)
        if r["winner"] == name_a:
            wa += 1
        elif r["winner"] == name_b:
            wb += 1
        else:
            dr += 1
        print(
            f"Round {i+1}: {name_a} vs {name_b} -> {r['winner']:15s} ({r['reason']:14s} @ {r['duration_s']:5.1f}s) "
            f"| HP {r['hp_a']:3.0f}-{r['hp_b']:3.0f} | Hits {r['hits_a']}/{r['shots_a']} vs {r['hits_b']}/{r['shots_b']}"
        )

    summary = {"model_a": name_a, "model_b": name_b, "wins_a": wa, "wins_b": wb, "draws": dr, "rounds": results}
    print(f"=== FINAL SCORE: {name_a} {wa} - {wb} {name_b} ({dr} draws) ===")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
