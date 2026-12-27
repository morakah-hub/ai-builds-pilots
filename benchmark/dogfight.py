"""Zero-Shot 1v1 Visual AWRAS Dogfight Arena.

Pits two competitors' Task 3 (`visual_intercept`) policies directly against each
other in the same sky under SensorParams.as_built() + NoseCamera (66x51 deg,
12.5 Hz, 120 ms delay). Exports dual-plane replays into Environment Claude/replays/
so both aircraft can be watched fighting live in the 3D viewer!

Usage:
    python benchmark/dogfight.py "Training Claude code/submission.py" "Training Codex/submission.py" --rounds 5
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
_SIM_DIR = _ROOT / "Environment Claude"
for p in (str(_ROOT), str(_SIM_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from awras_sim import AwrasParams, Recorder, SensorParams, WindParams  # noqa: E402
from awras_sim.env import BASE_OBS_DIM, direct_control  # noqa: E402
from awras_sim.physics import AwrasSim  # noqa: E402
from awras_sim.sensors import Sensors  # noqa: E402
from benchmark.camera import NoseCamera, _body_from_world_vec  # noqa: E402
from benchmark.eval_harness import load_submission  # noqa: E402

AGL_FLOOR = 4.6
LOCK_CONE_RAD = math.radians(15.0)
LOCK_RANGE_M = 45.0
LOCK_HOLD_S = 1.5
MAX_SECONDS = 45.0


def _build_obs(view, cam: NoseCamera, max_seconds: float) -> np.ndarray:
    obs = np.empty(BASE_OBS_DIM + 7, dtype=np.float32)
    obs[0:3], obs[3:6], obs[6:9] = view.pos, view.vel, view.vel_body
    obs[9:13], obs[13:16] = view.quat, view.omega
    obs[16:19] = view.airspeed, view.alpha, view.beta
    obs[19:21] = view.elevons
    obs[21] = view.throttle_actual
    obs[22:27] = cam.obs()
    obs[27] = (float(view.pos[2]) - AGL_FLOOR) / 30.0
    obs[28] = max(0.0, 1.0 - float(view.t) / max_seconds)
    return obs


def _in_gun_cone(attacker: AwrasSim, target: AwrasSim) -> bool:
    rel = target.pos - attacker.pos
    bx, by, bz = _body_from_world_vec(attacker.quat, rel)
    dist = math.sqrt(bx * bx + by * by + bz * bz)
    if bx <= 0.5 or dist > LOCK_RANGE_M:
        return False
    off_axis = math.atan2(math.hypot(by, bz), bx)
    return off_axis <= LOCK_CONE_RAD


def run_match(sub_a, sub_b, seed: int, save_replays: bool = False) -> dict:
    pol_a = sub_a.load_policy("visual_intercept")
    pol_b = sub_b.load_policy("visual_intercept")
    name_a = getattr(sub_a, "model_name", "ModelA")
    name_b = getattr(sub_b, "model_name", "ModelB")

    rng = np.random.default_rng(seed)
    wind = WindParams.level(1, direction=float(rng.uniform(-math.pi, math.pi)))
    sim_a = AwrasSim(AwrasParams(), wind)
    sim_b = AwrasSim(AwrasParams(), wind)
    sens_a = Sensors(SensorParams.as_built())
    sens_b = Sensors(SensorParams.as_built())
    cam_a, cam_b = NoseCamera(), NoseCamera()

    # Neutral head-on offset merge: 120 m apart, slight lateral offset so both start in view
    sim_a.reset(np.random.default_rng(seed + 1), position=(-60.0, -8.0, 45.0), yaw=0.0, airspeed=17.0)
    sim_b.reset(np.random.default_rng(seed + 2), position=(60.0, 8.0, 45.0), yaw=math.pi, airspeed=17.0)
    sens_a.reset(sim_a, np.random.default_rng(seed + 3))
    sens_b.reset(sim_b, np.random.default_rng(seed + 4))
    cam_a.reset(np.random.default_rng(seed + 5), sim_a.pos, sim_a.quat, sim_b.pos, 1.0, 0.0)
    cam_b.reset(np.random.default_rng(seed + 6), sim_b.pos, sim_b.quat, sim_a.pos, 1.0, 0.0)

    slug_a = "".join(c.lower() if c.isalnum() else "_" for c in name_a).strip("_")
    slug_b = "".join(c.lower() if c.isalnum() else "_" for c in name_b).strip("_")
    rec_a = Recorder(f"dogfight_{slug_a}_vs_{slug_b}_s{seed}_A", pilot=name_a, metadata={"opponent": name_b, "seed": seed})
    rec_b = Recorder(f"dogfight_{slug_a}_vs_{slug_b}_s{seed}_B", pilot=name_b, metadata={"opponent": name_a, "seed": seed})

    dt = 0.02
    lock_a = lock_b = 0.0
    winner = "draw"
    reason = "timeout"

    for step in range(int(MAX_SECONDS / dt)):
        obs_a = _build_obs(sens_a.view, cam_a, MAX_SECONDS)
        obs_b = _build_obs(sens_b.view, cam_b, MAX_SECONDS)
        act_a = np.asarray(pol_a(obs_a, reset=(step == 0)), dtype=np.float64).reshape(3)
        act_b = np.asarray(pol_b(obs_b, reset=(step == 0)), dtype=np.float64).reshape(3)

        ra, pa, ta = np.clip(act_a[0], -1, 1), np.clip(act_a[1], -1, 1), np.clip(act_a[2], 0, 1)
        rb, pb, tb = np.clip(act_b[0], -1, 1), np.clip(act_b[1], -1, 1), np.clip(act_b[2], 0, 1)

        for _ in range(2):
            ail_a, ele_a = direct_control(sim_a.params, sim_a.trim, float(ra), float(pa))
            ail_b, ele_b = direct_control(sim_b.params, sim_b.trim, float(rb), float(pb))
            sim_a.step(ail_a, ele_a, float(ta))
            sim_b.step(ail_b, ele_b, float(tb))

        sens_a.update(sim_a)
        sens_b.update(sim_b)
        cam_a.update(sim_a.pos, sim_a.quat, sim_b.pos, 1.0, sim_a.t)
        cam_b.update(sim_b.pos, sim_b.quat, sim_a.pos, 1.0, sim_b.t)
        rec_a.add(sim_a, (ra, pa, ta))
        rec_b.add(sim_b, (rb, pb, tb))

        if _in_gun_cone(sim_a, sim_b):
            lock_a += dt
        if _in_gun_cone(sim_b, sim_a):
            lock_b += dt

        if sim_a.crashed and sim_b.crashed:
            winner, reason = "draw", "mutual_crash"
            break
        if sim_b.crashed:
            winner, reason = name_a, "opponent_crash"
            break
        if sim_a.crashed:
            winner, reason = name_b, "opponent_crash"
            break
        if lock_a >= LOCK_HOLD_S:
            winner, reason = name_a, "gun_lock"
            break
        if lock_b >= LOCK_HOLD_S:
            winner, reason = name_b, "gun_lock"
            break

    if save_replays:
        rdir = _SIM_DIR / "replays"
        rec_a.metadata.update({"winner": winner, "reason": reason, "lock_s": round(lock_a, 2)})
        rec_b.metadata.update({"winner": winner, "reason": reason, "lock_s": round(lock_b, 2)})
        rec_a.save(rdir)
        rec_b.save(rdir)

    return {
        "seed": seed,
        "winner": winner,
        "reason": reason,
        "duration_s": round(sim_a.t, 2),
        f"{name_a}_lock_s": round(lock_a, 2),
        f"{name_b}_lock_s": round(lock_b, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="1v1 Zero-Shot Visual AWRAS Dogfight Arena")
    parser.add_argument("sub_a", type=Path)
    parser.add_argument("sub_b", type=Path)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--save-replays", action="store_true")
    args = parser.parse_args()

    sub_a = load_submission(args.sub_a.resolve())
    sub_b = load_submission(args.sub_b.resolve())
    results = [run_match(sub_a, sub_b, seed=5000 + i, save_replays=(args.save_replays and i == 0)) for i in range(args.rounds)]
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
