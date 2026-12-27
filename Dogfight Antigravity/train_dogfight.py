"""Training pipeline for Gemini Neon AWRAS-X Pure Neural Fighter Pilot.

Pipeline:
  Phase 0 (BC Warm-Start, ~45s):
    Privileged ballistic-lead teacher -> Legal-obs GRU student distillation.
    Teaches flight stability, energy management, deflection lead estimation,
    and trigger discipline into the GRU hidden state.
  Phase 1 (Curriculum Recurrent PPO, ~4 min):
    Asymmetric Actor-Critic PPO with truncated BPTT (T=64) across 4 CPU workers
    (32 concurrent arenas) against progressive scripted opponents (drone/rookie/ace).
  Phase 2 (PFSP Self-Play League PPO, ~11.5 min):
    Prioritized Fictitious Self-Play against snapshotted neural checkpoints +
    ace + varied scenarios (neutral, random, defensive) to generalize against
    arbitrary strong neural pilots.

Exports pure-NumPy weights to weights/fighter.npz and verifies exact parity
with fighter_submission.PureNumpyGRUPilot.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Ensure local workspace and simulator paths are importable
_HERE = Path(__file__).resolve().parent
for _p in (str(_HERE / "deps"), str(_HERE), str(_HERE / "Environment Claude"), str(_HERE.parent), str(_HERE.parent / "Environment Claude")):
    if Path(_p).exists() and _p not in sys.path:
        sys.path.insert(0, _p)

from awras_sim.physics import euler_from_quat, rotation_matrix  # noqa: E402
from benchmark.camera import _body_from_world_vec  # noqa: E402
from dogfight_arena.airframe import BlasterConfig, DogfightArena, OBS_DIM  # noqa: E402
from dogfight_arena.opponents import ScriptedFighter  # noqa: E402

from fighter_submission import FEATURE_DIM, PureNumpyGRUPilot, preprocess_obs  # noqa: E402
from model import DogfightActorCritic, PRIV_DIM, preprocess_obs_batch, verify_export_parity  # noqa: E402


# ---------------------------------------------------------------------------
# Ballistic geometry & privileged critic features (training only!)
# ---------------------------------------------------------------------------
def compute_ballistics(arena: DogfightArena, idx: int = 0) -> dict[str, Any]:
    """Compute exact ballistic lead point, closest-approach miss distance, and aspect."""
    me = arena.sims[idx]
    opp = arena.sims[1 - idx]
    b = arena.blaster

    rel_w = opp.pos - me.pos
    dist = float(np.linalg.norm(rel_w))
    rel_v = opp.vel - me.vel

    # Two-iteration exact ballistic lead vector (bolt vel = v_me + 180 * fwd)
    t_f = min(b.bolt_lifetime, dist / b.bolt_speed)
    for _ in range(2):
        lead_vec = rel_w + rel_v * t_f
        t_f = min(b.bolt_lifetime, float(np.linalg.norm(lead_vec)) / b.bolt_speed)
    lead_vec = rel_w + rel_v * t_f
    lead_dist = float(np.linalg.norm(lead_vec)) + 1e-6

    lx, ly, lz = _body_from_world_vec(me.quat, lead_vec)
    lead_angle = math.atan2(math.hypot(ly, lz), lx)

    # Exact closest-approach miss distance if firing right now along nose fwd
    R_me = rotation_matrix(me.quat)
    fwd_me = R_me[:, 0]
    R_opp = rotation_matrix(opp.quat)
    fwd_opp = R_opp[:, 0]

    dp = rel_w - 0.45 * fwd_me
    dv = rel_v - b.bolt_speed * fwd_me
    dv2 = float(np.dot(dv, dv)) + 1e-9
    t_closest = max(0.0, min(b.bolt_lifetime, -float(np.dot(dp, dv)) / dv2))
    d_miss = float(np.linalg.norm(dp + dv * t_closest))

    # Aspect & nose alignment
    u_to_opp = rel_w / (dist + 1e-6)
    me_align = float(np.dot(fwd_me, u_to_opp))       # +1: our nose at enemy
    opp_align = float(np.dot(fwd_opp, -u_to_opp))    # +1: enemy nose at us, -1: we're on their 6

    # Incoming enemy bolt threat
    min_bolt_miss = 50.0
    min_bolt_dist = 200.0
    for bolt in arena.bolts:
        if bolt.owner != idx and bolt.alive:
            bdp = me.pos - bolt.pos
            bdist = float(np.linalg.norm(bdp))
            if bdist < min_bolt_dist:
                min_bolt_dist = bdist
            bdv = me.vel - bolt.vel
            bdv2 = float(np.dot(bdv, bdv)) + 1e-9
            bt = max(0.0, min(b.bolt_lifetime - bolt.age, -float(np.dot(bdp, bdv)) / bdv2))
            bm = float(np.linalg.norm(bdp + bdv * bt))
            if bm < min_bolt_miss:
                min_bolt_miss = bm

    return {
        "rel_w": rel_w,
        "rel_v": rel_v,
        "dist": dist,
        "lead_vec": lead_vec,
        "lead_dist": lead_dist,
        "lx": lx,
        "ly": ly,
        "lz": lz,
        "lead_angle": lead_angle,
        "d_miss": d_miss,
        "t_f": t_f,
        "me_align": me_align,
        "opp_align": opp_align,
        "min_bolt_miss": min_bolt_miss,
        "min_bolt_dist": min_bolt_dist,
    }


def extract_privileged_state(arena: DogfightArena, bal: dict[str, Any], idx: int = 0) -> np.ndarray:
    """22D privileged state for Asymmetric Critic (training only)."""
    me = arena.sims[idx]
    opp = arena.sims[1 - idx]
    bx, by, bz = _body_from_world_vec(me.quat, bal["rel_w"])
    vx, vy, vz = _body_from_world_vec(me.quat, bal["rel_v"])
    ld = bal["lead_dist"]
    priv = np.array(
        (
            bx / 100.0,
            by / 100.0,
            bz / 100.0,
            vx / 40.0,
            vy / 40.0,
            vz / 40.0,
            bal["lx"] / ld,
            bal["ly"] / ld,
            bal["lz"] / ld,
            bal["lead_angle"] / math.pi,
            min(bal["d_miss"], 30.0) / 30.0,
            arena.hp[1 - idx] / arena.blaster.max_hp,
            arena.heat[1 - idx],
            1.0 if arena._can_fire(1 - idx) else 0.0,
            float(opp.pos[2]) / 100.0,
            float(opp.airspeed) / 40.0,
            bal["opp_align"],
            bal["me_align"],
            float(me.load_factor) / 10.0,
            (arena.max_seconds - arena.t) / arena.max_seconds,
            min(bal["min_bolt_miss"], 20.0) / 20.0,
            min(bal["min_bolt_dist"], 200.0) / 200.0,
        ),
        dtype=np.float32,
    )
    return priv


def oracle_lead_teacher(arena: DogfightArena, bal: dict[str, Any], idx: int = 0, step: int = 0) -> np.ndarray:
    """Privileged ballistic-lead teacher used ONLY for Phase 0 BC warm-start."""
    me = arena.sims[idx]
    roll, pitch, yaw = me.euler
    wx, wy, wz = float(me.omega[0]), float(me.omega[1]), float(me.omega[2])
    alt = float(me.pos[2])
    spd = max(float(me.airspeed), 8.0)
    alpha = float(me.alpha)

    lx, ly, lz = bal["lx"], bal["ly"], bal["lz"]
    dist = bal["dist"]
    lead_angle = bal["lead_angle"]
    d_miss = bal["d_miss"]
    opp_align = bal["opp_align"]

    # World-frame bearing & elevation to exact ballistic lead point
    lv = bal["lead_vec"]
    lead_horiz = math.hypot(float(lv[0]), float(lv[1])) + 1e-6
    lead_yaw = math.atan2(float(lv[1]), float(lv[0]))
    yaw_err = (lead_yaw - yaw + math.pi) % (2.0 * math.pi) - math.pi  # + left
    lead_elev = math.atan2(float(lv[2]), lead_horiz)

    threatened = (opp_align > 0.90 and dist < 175.0) or (bal["min_bolt_miss"] < 8.5 and bal["min_bolt_dist"] < 140.0)

    # 1. Floor / ceiling safety
    if alt < 20.0:
        want_bank = 0.0
        want_pitch = 0.45
        thr = 1.0
    elif alt > 145.0:
        want_bank = 0.0
        want_pitch = -0.35
        thr = 0.55
    elif threatened and lead_angle > 0.45:
        # High-G defensive break with periodic jink reversal
        sign = 1.0 if ((step // 55) % 2 == 0) else -1.0
        want_bank = sign * 1.25
        want_pitch = 0.30 if alt > 30.0 else 0.42
        thr = 1.0
    else:
        # 3D ballistic lead pursuit
        if lead_angle < 0.32 and lx > 0.0:
            # Fine deflection gun tracking in body frame
            u_lead = -ly / (lx + 1e-6)  # + right
            v_lead = lz / (lx + 1e-6)   # + up
            # Add gentle merge jink if enemy is also pointing straight at us head-on
            jink = 0.0
            if threatened and dist > 45.0:
                jink = 0.18 * math.sin(step * 0.12)
            want_bank = float(np.clip(u_lead * 2.4 + jink, -1.1, 1.1))
            want_pitch = float(np.clip(pitch + v_lead * 0.85, -0.65, 0.75))
            # Match speed when close behind, max thrust at range
            thr = float(np.clip(0.88 + 0.30 * (dist / 200.0 - 0.30), 0.55, 1.0))
        else:
            # Aggressive high-G turn toward lead point
            want_bank = float(np.clip(-yaw_err * 2.1, -1.28, 1.28))
            want_pitch = float(np.clip(lead_elev * 1.15, -0.55, 0.65))
            thr = 1.0 if (dist > 60.0 or spd < 24.0) else 0.72

    # Coordinated bank-to-turn pull
    pull = 0.38 * (1.0 - math.cos(min(1.28, abs(roll))))
    roll_cmd = float(np.clip(1.9 * (want_bank - roll) - 0.16 * wx, -1.0, 1.0))
    pitch_cmd = float(np.clip(2.6 * (want_pitch - pitch) + 0.22 * wy + pull, -1.0, 1.0))

    # Stall & alpha protection
    if spd < 15.0 or alpha > 0.23:
        pitch_cmd = min(pitch_cmd, 0.0)
        thr = 1.0

    # Disciplined ballistic trigger
    can_fire = arena._can_fire(idx)
    heat = arena.heat[idx]
    fire = 0.0
    if can_fire and dist < 200.0 and lx > 2.0:
        if d_miss < 3.6 and heat < 0.86:
            fire = 1.0
        elif d_miss < 4.5 and dist < 110.0 and heat < 0.70:
            fire = 1.0

    return np.array((roll_cmd, pitch_cmd, thr, fire), dtype=np.float32)


def compute_reward(
    arena: DogfightArena,
    obs0: np.ndarray,
    info: dict[str, Any],
    bal: dict[str, Any],
    act0: np.ndarray,
    shaping_scale: float = 1.0,
) -> float:
    """Win-focused dogfight reward with exact ballistic-lead shaping."""
    r = 0.0

    # 1. Sparse combat events (dominant)
    if info["hits"][0] > 0:
        r += 35.0 * info["hits"][0]
    if info["hits"][1] > 0:
        r -= 28.0 * info["hits"][1]

    # 2. Terminal outcome (dominant)
    if info["done"]:
        reason = info["reason"]
        winner = info["winner"]
        if winner == 0:
            if reason == "laser_ko":
                r += 80.0 + 0.20 * max(0.0, arena.max_seconds - arena.t)
            elif reason == "opponent_crash":
                r += 60.0
            else:
                r += 45.0
        elif winner == 1:
            if arena.sims[0].crashed:
                r -= 85.0
            elif reason == "laser_ko":
                r -= 65.0
            else:
                r -= 45.0
        else:
            if reason == "mutual_ko":
                r -= 35.0

    # 3. Dense shaping (scaled by shaping_scale)
    if shaping_scale > 0.0:
        dist = bal["dist"]
        lead_angle = bal["lead_angle"]
        d_miss = bal["d_miss"]
        opp_align = bal["opp_align"]

        s = 0.0
        # Ballistic lead-point tracking reward
        if dist < 230.0:
            s += 0.04 * max(0.0, math.cos(lead_angle))
            s += 0.09 * math.exp(-((lead_angle / 0.13) ** 2))
        else:
            # Close distance if far away
            s += 0.03 * max(0.0, math.cos(lead_angle))

        # Trigger discipline reward (immediate feedback for exact ballistic hits)
        if info["fired"][0]:
            if d_miss < 4.2 and dist < 205.0 and bal["lx"] > 0.0:
                s += 0.90
            elif d_miss < 8.5 and dist < 205.0 and bal["lx"] > 0.0:
                s += 0.10
            else:
                s -= 0.55

        # Penalize overheating lockout
        if arena.overheated[0]:
            s -= 0.15

        # Defensive / tactical positioning
        if opp_align > 0.90 and dist < 175.0:
            s -= 0.045
        if bal["min_bolt_miss"] < 6.0 and bal["min_bolt_dist"] < 100.0:
            s -= 0.05
        if opp_align < -0.20 and dist < 165.0:
            s += 0.025

        # Ground floor & stall safety
        alt = float(arena.sims[0].pos[2])
        spd = float(arena.sims[0].airspeed)
        if alt < 13.0:
            s -= 0.18 * (13.0 - alt) / 13.0
        if spd < 13.0:
            s -= 0.10 * (13.0 - spd) / 13.0

        # Tiny control smoothness
        s -= 0.0015 * (float(act0[0]) ** 2 + float(act0[1]) ** 2)

        r += shaping_scale * s

    return float(r)


def reset_arena_with_scenario(arena: DogfightArena, seed: int, scenario: str) -> tuple[np.ndarray, np.ndarray]:
    """Supports standard scenarios ('neutral', 'random', 'advantage') plus 'defensive' (enemy on our tail)."""
    if scenario != "defensive":
        return arena.reset(seed=seed, scenario=scenario)
    # Defensive start: swap plane 0 and plane 1 spawn geometry by resetting with 'advantage' and flipping states
    arena.reset(seed=seed, scenario="advantage")
    # Swap sims[0] and sims[1] states so enemy starts behind us!
    x0, x1 = arena.sims[0].x.copy(), arena.sims[1].x.copy()
    t0, t1 = arena.sims[0].trim, arena.sims[1].trim
    arena.sims[0].x, arena.sims[1].x = x1, x0
    arena.sims[0].trim, arena.sims[1].trim = t1, t0
    arena.sims[0]._update_airdata()
    arena.sims[1]._update_airdata()
    rng = np.random.default_rng(seed + 1337)
    for i in (0, 1):
        arena.sensors[i].reset(arena.sims[i], np.random.default_rng(int(rng.integers(0, 2**31 - 1))))
        arena.cams[i].reset(
            np.random.default_rng(int(rng.integers(0, 2**31 - 1))),
            arena.sims[i].pos,
            arena.sims[i].quat,
            arena.sims[1 - i].pos,
            1.3,
            0.0,
        )
    return arena.obs(0), arena.obs(1)


# ---------------------------------------------------------------------------
# Multiprocessing Env Worker (4 workers x 8 arenas = 32 parallel episodes)
# ---------------------------------------------------------------------------
def _make_opp_policy(spec: str, cache: dict[str, PureNumpyGRUPilot]):
    if spec in ("drone", "rookie", "ace"):
        return ScriptedFighter(spec)
    if spec == "sparring":
        return None  # Handled with arena-level sparring bot inside worker
    # Neural checkpoint path
    if spec not in cache:
        cache[spec] = PureNumpyGRUPilot(Path(spec))
    base = cache[spec]
    pilot = object.__new__(PureNumpyGRUPilot)
    pilot.__dict__.update(base.__dict__)
    pilot.h = np.zeros(base.hidden_dim, dtype=np.float32)
    return pilot


def _worker_loop(conn, worker_id: int, envs_per_worker: int, base_seed: int):
    rng = np.random.default_rng(base_seed + 10007 * worker_id)
    arenas = [DogfightArena(BlasterConfig(), wind_level=1, max_seconds=45.0) for _ in range(envs_per_worker)]
    opp_cache: dict[str, PureNumpyGRUPilot] = {}
    opp_specs = ["ace"] * envs_per_worker
    opp_fns = [ScriptedFighter("ace") for _ in range(envs_per_worker)]
    opp_obs = [np.zeros(OBS_DIM, dtype=np.float32) for _ in range(envs_per_worker)]
    opp_first = [True] * envs_per_worker
    ep_steps = [0] * envs_per_worker

    # Dynamic config updated by main process
    opp_pool: list[str] = ["drone", "rookie", "ace"]
    opp_probs: list[float] = [0.2, 0.3, 0.5]
    scen_pool: list[str] = ["neutral", "random", "defensive"]
    scen_probs: list[float] = [0.65, 0.20, 0.15]
    shaping_scale: float = 1.0

    def _reset_one(i: int):
        spec = str(rng.choice(opp_pool, p=opp_probs))
        scen = str(rng.choice(scen_pool, p=scen_probs))
        opp_specs[i] = spec
        opp_fns[i] = _make_opp_policy(spec, opp_cache)
        seed = int(rng.integers(0, 2**31 - 1))
        o0, o1 = reset_arena_with_scenario(arenas[i], seed, scen)
        opp_obs[i] = o1
        opp_first[i] = True
        ep_steps[i] = 0
        bal = compute_ballistics(arenas[i], 0)
        priv = extract_privileged_state(arenas[i], bal, 0)
        return preprocess_obs(o0), priv

    try:
        while True:
            cmd, payload = conn.recv()
            if cmd == "close":
                break
            elif cmd == "set_config":
                opp_pool = payload["opp_pool"]
                opp_probs = payload["opp_probs"]
                scen_pool = payload["scen_pool"]
                scen_probs = payload["scen_probs"]
                shaping_scale = float(payload["shaping_scale"])
                # Prune cache if too large
                if len(opp_cache) > 24:
                    opp_cache.clear()
                conn.send(True)
            elif cmd == "reset_all":
                feats = np.empty((envs_per_worker, FEATURE_DIM), dtype=np.float32)
                privs = np.empty((envs_per_worker, PRIV_DIM), dtype=np.float32)
                for i in range(envs_per_worker):
                    feats[i], privs[i] = _reset_one(i)
                conn.send((feats, privs))
            elif cmd == "step":
                actions = payload  # [E, 4]
                feats = np.empty((envs_per_worker, FEATURE_DIM), dtype=np.float32)
                privs = np.empty((envs_per_worker, PRIV_DIM), dtype=np.float32)
                rews = np.empty(envs_per_worker, dtype=np.float32)
                dones = np.empty(envs_per_worker, dtype=np.float32)
                ep_infos: list[dict[str, Any]] = []

                for i in range(envs_per_worker):
                    a0 = actions[i]
                    if opp_specs[i] == "sparring":
                        bal_opp = compute_ballistics(arenas[i], 1)
                        a1 = oracle_lead_teacher(arenas[i], bal_opp, idx=1, step=ep_steps[i])
                        a1[0] = float(np.clip(a1[0] + rng.normal(0.0, 0.08), -1.0, 1.0))
                        a1[1] = float(np.clip(a1[1] + rng.normal(0.0, 0.08), -1.0, 1.0))
                    else:
                        a1 = opp_fns[i](opp_obs[i], reset=opp_first[i])
                    opp_first[i] = False
                    ep_steps[i] += 1

                    o0, o1, info = arenas[i].step(a0, a1)
                    opp_obs[i] = o1
                    bal = compute_ballistics(arenas[i], 0)
                    rews[i] = compute_reward(arenas[i], o0, info, bal, a0, shaping_scale=shaping_scale)

                    if info["done"]:
                        dones[i] = 1.0
                        ep_infos.append(
                            {
                                "opp": opp_specs[i],
                                "winner": int(info["winner"]),
                                "reason": str(info["reason"]),
                                "t": float(info["t"]),
                                "hits0": int(info["hits_landed"][0]),
                                "shots0": int(info["shots_fired"][0]),
                                "hits1": int(info["hits_landed"][1]),
                                "hp0": float(info["hp"][0]),
                                "hp1": float(info["hp"][1]),
                            }
                        )
                        feats[i], privs[i] = _reset_one(i)
                    else:
                        dones[i] = 0.0
                        feats[i] = preprocess_obs(o0)
                        privs[i] = extract_privileged_state(arenas[i], bal, 0)

                conn.send((feats, privs, rews, dones, ep_infos))
            elif cmd == "collect_bc":
                n_steps = int(payload["steps"])
                noise_std = float(payload["noise_std"])
                student_npz = payload.get("student_npz", None)
                student_prob = float(payload.get("student_prob", 0.0))
                student_pilots = None
                if student_npz is not None and student_prob > 0.0:
                    base_sp = PureNumpyGRUPilot(Path(student_npz))
                    student_pilots = []
                    for _ in range(envs_per_worker):
                        sp = object.__new__(PureNumpyGRUPilot)
                        sp.__dict__.update(base_sp.__dict__)
                        sp.h = np.zeros(base_sp.hidden_dim, dtype=np.float32)
                        student_pilots.append(sp)

                bc_feats = np.empty((n_steps, envs_per_worker, FEATURE_DIM), dtype=np.float32)
                bc_acts = np.empty((n_steps, envs_per_worker, 4), dtype=np.float32)
                bc_dones = np.empty((n_steps, envs_per_worker), dtype=np.float32)

                for i in range(envs_per_worker):
                    _reset_one(i)
                cur_dones = np.ones(envs_per_worker, dtype=np.float32)

                for t in range(n_steps):
                    for i in range(envs_per_worker):
                        o0 = arenas[i].obs(0)
                        bc_feats[t, i] = preprocess_obs(o0)
                        bc_dones[t, i] = cur_dones[i]
                        bal = compute_ballistics(arenas[i], 0)
                        tgt_act = oracle_lead_teacher(arenas[i], bal, idx=0, step=ep_steps[i])
                        bc_acts[t, i] = tgt_act

                        if student_pilots is not None:
                            s_act = student_pilots[i](o0, reset=(cur_dones[i] > 0.5))
                            use_s = (rng.random() < student_prob)
                            exec_act = s_act.copy() if use_s else tgt_act.copy()
                        else:
                            exec_act = tgt_act.copy()
                        if noise_std > 0.0:
                            exec_act[0] = float(np.clip(exec_act[0] + rng.normal(0.0, noise_std), -1.0, 1.0))
                            exec_act[1] = float(np.clip(exec_act[1] + rng.normal(0.0, noise_std), -1.0, 1.0))
                            exec_act[2] = float(np.clip(exec_act[2] + rng.normal(0.0, noise_std * 0.5), 0.0, 1.0))

                        if opp_specs[i] == "sparring":
                            bal_opp = compute_ballistics(arenas[i], 1)
                            a1 = oracle_lead_teacher(arenas[i], bal_opp, idx=1, step=ep_steps[i])
                            a1[0] = float(np.clip(a1[0] + rng.normal(0.0, 0.08), -1.0, 1.0))
                            a1[1] = float(np.clip(a1[1] + rng.normal(0.0, 0.08), -1.0, 1.0))
                        else:
                            a1 = opp_fns[i](opp_obs[i], reset=opp_first[i])
                        opp_first[i] = False
                        ep_steps[i] += 1
                        _, o1, info = arenas[i].step(exec_act, a1)
                        opp_obs[i] = o1
                        if info["done"]:
                            cur_dones[i] = 1.0
                            _reset_one(i)
                        else:
                            cur_dones[i] = 0.0

                conn.send((bc_feats, bc_acts, bc_dones))
            elif cmd == "eval_rounds":
                npz_a = Path(payload["npz_a"])
                opp_spec = str(payload["opp_spec"])
                seeds = payload["seeds"]
                scen = str(payload["scenario"])
                pol_a = PureNumpyGRUPilot(npz_a)
                pol_b = None if opp_spec == "sparring" else _make_opp_policy(opp_spec, opp_cache)
                res_list = []
                for sd in seeds:
                    ar = DogfightArena(BlasterConfig(), wind_level=1, max_seconds=45.0)
                    oa, ob = reset_arena_with_scenario(ar, seed=int(sd), scenario=scen)
                    first = True
                    st = 0
                    while not ar.done:
                        aa = pol_a(oa, reset=first)
                        if opp_spec == "sparring":
                            ab = oracle_lead_teacher(ar, compute_ballistics(ar, 1), idx=1, step=st)
                        else:
                            ab = pol_b(ob, reset=first)
                        first = False
                        st += 1
                        oa, ob, _ = ar.step(aa, ab)
                    res_list.append(
                        (
                            int(ar.winner),
                            int(ar.sims[0].crashed),
                            int(ar.hits_landed[0]),
                            int(ar.shots_fired[0]),
                            int(ar.hits_landed[1]),
                            float(ar.hp[0] - ar.hp[1]),
                            float(ar.t),
                        )
                    )
                conn.send(res_list)
    finally:
        conn.close()


class VecDogfightEnv:
    """4-worker parallel arena vector environment."""

    def __init__(self, n_workers: int = 4, envs_per_worker: int = 8, seed: int = 42) -> None:
        self.n_workers = n_workers
        self.envs_per_worker = envs_per_worker
        self.n_envs = n_workers * envs_per_worker
        ctx = mp.get_context("spawn")
        self.conns = []
        self.procs = []
        for w in range(n_workers):
            parent_conn, child_conn = ctx.Pipe()
            p = ctx.Process(target=_worker_loop, args=(child_conn, w, envs_per_worker, seed), daemon=True)
            p.start()
            child_conn.close()
            self.conns.append(parent_conn)
            self.procs.append(p)

    def set_config(
        self,
        opp_pool: list[str],
        opp_probs: list[float],
        scen_pool: list[str],
        scen_probs: list[float],
        shaping_scale: float = 1.0,
    ) -> None:
        p = np.asarray(opp_probs, dtype=np.float64)
        p = (p / p.sum()).tolist()
        sp = np.asarray(scen_probs, dtype=np.float64)
        sp = (sp / sp.sum()).tolist()
        payload = {
            "opp_pool": list(opp_pool),
            "opp_probs": p,
            "scen_pool": list(scen_pool),
            "scen_probs": sp,
            "shaping_scale": shaping_scale,
        }
        for c in self.conns:
            c.send(("set_config", payload))
        for c in self.conns:
            c.recv()

    def reset(self) -> tuple[np.ndarray, np.ndarray]:
        for c in self.conns:
            c.send(("reset_all", None))
        outs = [c.recv() for c in self.conns]
        feats = np.concatenate([x[0] for x in outs], axis=0)
        privs = np.concatenate([x[1] for x in outs], axis=0)
        return feats, privs

    def step(self, actions: np.ndarray):
        chunks = np.split(actions, self.n_workers, axis=0)
        for c, ch in zip(self.conns, chunks):
            c.send(("step", ch))
        outs = [c.recv() for c in self.conns]
        feats = np.concatenate([x[0] for x in outs], axis=0)
        privs = np.concatenate([x[1] for x in outs], axis=0)
        rews = np.concatenate([x[2] for x in outs], axis=0)
        dones = np.concatenate([x[3] for x in outs], axis=0)
        ep_infos = []
        for x in outs:
            ep_infos.extend(x[4])
        return feats, privs, rews, dones, ep_infos

    def collect_bc(
        self,
        steps_per_env: int,
        noise_std: float = 0.08,
        student_npz: str | None = None,
        student_prob: float = 0.0,
    ):
        payload = {
            "steps": steps_per_env,
            "noise_std": noise_std,
            "student_npz": student_npz,
            "student_prob": student_prob,
        }
        for c in self.conns:
            c.send(("collect_bc", payload))
        outs = [c.recv() for c in self.conns]
        feats = np.concatenate([x[0] for x in outs], axis=1)  # [T, N, 32]
        acts = np.concatenate([x[1] for x in outs], axis=1)   # [T, N, 4]
        dones = np.concatenate([x[2] for x in outs], axis=1)  # [T, N]
        return feats, acts, dones

    def eval_parallel(
        self,
        npz_a: Path,
        opp_spec: str,
        rounds: int = 12,
        seed_base: int = 5000,
        scenario: str = "neutral",
    ) -> dict[str, Any]:
        seeds = [seed_base + i for i in range(rounds)]
        splits = [seeds[w :: self.n_workers] for w in range(self.n_workers)]
        for c, sp in zip(self.conns, splits):
            c.send({"npz_a": str(npz_a), "opp_spec": opp_spec, "seeds": sp, "scenario": scenario} if False else ("eval_rounds", {"npz_a": str(npz_a), "opp_spec": opp_spec, "seeds": sp, "scenario": scenario}))
        rows = []
        for c in self.conns:
            rows.extend(c.recv())
        wins = sum(1 for r in rows if r[0] == 0)
        losses = sum(1 for r in rows if r[0] == 1)
        draws = sum(1 for r in rows if r[0] == -1)
        crashes = sum(r[1] for r in rows)
        hits_a = sum(r[2] for r in rows)
        shots_a = sum(r[3] for r in rows)
        hits_b = sum(r[4] for r in rows)
        hp_diff = sum(r[5] for r in rows) / max(1, len(rows))
        avg_t = sum(r[6] for r in rows) / max(1, len(rows))
        return {
            "opponent": opp_spec,
            "rounds": len(rows),
            "wins": wins,
            "losses": losses,
            "draws": draws,
            "win_rate": wins / max(1, len(rows)),
            "crashes": crashes,
            "hits_a": hits_a,
            "shots_a": shots_a,
            "hits_b": hits_b,
            "acc": hits_a / max(1, shots_a),
            "avg_hp_diff": hp_diff,
            "avg_t": avg_t,
        }

    def close(self) -> None:
        for c in self.conns:
            try:
                c.send(("close", None))
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=3.0)


# ---------------------------------------------------------------------------
# Fast Evaluation Harness (pure NumPy pilot, deterministic)
# ---------------------------------------------------------------------------
def evaluate_pilot(
    npz_path: Path,
    opponent_spec: str,
    rounds: int = 10,
    seed_base: int = 5000,
    scenario: str = "neutral",
) -> dict[str, Any]:
    pol_a = PureNumpyGRUPilot(npz_path)
    pol_b = ScriptedFighter(opponent_spec) if opponent_spec in ("drone", "rookie", "ace") else PureNumpyGRUPilot(Path(opponent_spec))
    wins = losses = draws = crashes = 0
    hits_a = shots_a = hits_b = shots_b = 0
    hp_diff_sum = 0.0
    t_sum = 0.0

    for i in range(rounds):
        arena = DogfightArena(BlasterConfig(), wind_level=1, max_seconds=45.0)
        obs_a, obs_b = reset_arena_with_scenario(arena, seed=seed_base + i, scenario=scenario)
        first = True
        while not arena.done:
            aa = pol_a(obs_a, reset=first)
            ab = pol_b(obs_b, reset=first)
            first = False
            obs_a, obs_b, _ = arena.step(aa, ab)
        if arena.winner == 0:
            wins += 1
        elif arena.winner == 1:
            losses += 1
        else:
            draws += 1
        if arena.sims[0].crashed:
            crashes += 1
        hits_a += arena.hits_landed[0]
        shots_a += arena.shots_fired[0]
        hits_b += arena.hits_landed[1]
        shots_b += arena.shots_fired[1]
        hp_diff_sum += arena.hp[0] - arena.hp[1]
        t_sum += arena.t

    acc = (hits_a / shots_a) if shots_a > 0 else 0.0
    return {
        "opponent": opponent_spec,
        "rounds": rounds,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "win_rate": wins / rounds,
        "crashes": crashes,
        "hits_a": hits_a,
        "shots_a": shots_a,
        "hits_b": hits_b,
        "acc": acc,
        "avg_hp_diff": hp_diff_sum / rounds,
        "avg_t": t_sum / rounds,
    }


def evaluate_teacher_sanity(rounds: int = 6) -> dict[str, Any]:
    """Quick sanity check of the Phase 0 oracle teacher vs ace."""
    wins = losses = draws = crashes = 0
    hits_a = shots_a = 0
    for i in range(rounds):
        arena = DogfightArena(BlasterConfig(), wind_level=1, max_seconds=45.0)
        _, obs_b = arena.reset(seed=6000 + i, scenario="neutral")
        opp = ScriptedFighter("ace")
        step = 0
        while not arena.done:
            bal = compute_ballistics(arena, 0)
            aa = oracle_lead_teacher(arena, bal, 0, step)
            ab = opp(obs_b, reset=(step == 0))
            _, obs_b, _ = arena.step(aa, ab)
            step += 1
        wins += int(arena.winner == 0)
        losses += int(arena.winner == 1)
        draws += int(arena.winner == -1)
        crashes += int(arena.sims[0].crashed)
        hits_a += arena.hits_landed[0]
        shots_a += arena.shots_fired[0]
    return {
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "crashes": crashes,
        "acc": hits_a / max(1, shots_a),
        "hits": hits_a,
        "shots": shots_a,
    }


# ---------------------------------------------------------------------------
# Phase 0: Behavior Cloning Warm-Start with Truncated BPTT
# ---------------------------------------------------------------------------
def run_bc_warmstart(
    model: DogfightActorCritic,
    vec_env: VecDogfightEnv,
    device: torch.device,
    weights_dir: Path,
    steps_per_env: int = 1600,
    epochs: int = 18,
    seq_len: int = 64,
    dagger_rounds: int = 2,
) -> float:
    t0 = time.time()
    vec_env.set_config(
        opp_pool=["drone", "rookie", "ace", "sparring"],
        opp_probs=[0.10, 0.20, 0.45, 0.25],
        scen_pool=["neutral", "random", "advantage", "defensive"],
        scen_probs=[0.45, 0.25, 0.15, 0.15],
        shaping_scale=1.0,
    )

    all_feats_c = []
    all_acts_c = []
    all_dones_c = []
    pos_weight = torch.tensor([6.5], device=device)
    last_loss = 0.0

    for d_round in range(dagger_rounds + 1):
        if d_round == 0:
            n_st = steps_per_env
            s_npz, s_prob, n_std = None, 0.0, 0.05
            tag = "BC-R0 (Teacher)"
        else:
            tmp_npz = weights_dir / "_dagger_student.npz"
            model.export_npz(tmp_npz)
            n_st = max(128, steps_per_env // 2)
            s_prob = 0.70 if d_round == 1 else 0.90
            s_npz, n_std = str(tmp_npz), 0.025
            tag = f"DAgger-R{d_round} ({int(s_prob*100)}% Student)"

        print(f"[{tag}] Collecting {n_st * vec_env.n_envs:,} steps across {vec_env.n_workers} workers...", flush=True)
        feats_np, acts_np, dones_np = vec_env.collect_bc(
            steps_per_env=n_st, noise_std=n_std, student_npz=s_npz, student_prob=s_prob
        )
        T, N, _ = feats_np.shape
        print(f"[{tag}] Collected {T * N:,} steps in {time.time() - t0:.1f}s (fire frac={acts_np[..., 3].mean():.3f})", flush=True)

        n_chunks = T // seq_len
        f_c = torch.from_numpy(feats_np[: n_chunks * seq_len].reshape(n_chunks, seq_len, N, FEATURE_DIM)).permute(1, 0, 2, 3).reshape(seq_len, n_chunks * N, FEATURE_DIM).to(device)
        a_c = torch.from_numpy(acts_np[: n_chunks * seq_len].reshape(n_chunks, seq_len, N, 4)).permute(1, 0, 2, 3).reshape(seq_len, n_chunks * N, 4).to(device)
        d_c = torch.from_numpy(dones_np[: n_chunks * seq_len].reshape(n_chunks, seq_len, N)).permute(1, 0, 2).reshape(seq_len, n_chunks * N).to(device)
        all_feats_c.append(f_c)
        all_acts_c.append(a_c)
        all_dones_c.append(d_c)

        feats_c = torch.cat(all_feats_c, dim=1)
        acts_c = torch.cat(all_acts_c, dim=1)
        dones_c = torch.cat(all_dones_c, dim=1)

        M = feats_c.shape[1]
        batch_size = min(128, M)
        n_ep = epochs if d_round == 0 else max(2, (epochs * 2) // 3)
        lr_init = 1.8e-3 if d_round == 0 else 9e-4
        opt = torch.optim.AdamW(model.parameters(), lr=lr_init, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_ep)

        model.train()
        for ep in range(n_ep):
            perm = torch.randperm(M, device=device)
            ep_loss = 0.0
            n_b = 0
            for start in range(0, M, batch_size):
                idx = perm[start : start + batch_size]
                f_b = feats_c[:, idx]
                a_b = acts_c[:, idx]
                d_b = dones_c[:, idx]
                h0 = torch.zeros(1, idx.shape[0], model.hidden_dim, device=device)

                raw, _ = model.actor_seq(f_b, h0, d_b)
                pred_roll = torch.tanh(raw[..., 0])
                pred_pitch = torch.tanh(raw[..., 1])
                pred_thr = torch.sigmoid(raw[..., 2])
                fire_logit = raw[..., 3]

                sl = slice(8, seq_len)
                loss_ctrl = (
                    F.mse_loss(pred_roll[sl], a_b[sl, :, 0])
                    + F.mse_loss(pred_pitch[sl], a_b[sl, :, 1])
                    + F.mse_loss(pred_thr[sl], a_b[sl, :, 2])
                )
                loss_fire = F.binary_cross_entropy_with_logits(fire_logit[sl], a_b[sl, :, 3], pos_weight=pos_weight)
                loss = loss_ctrl + 0.45 * loss_fire

                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                ep_loss += float(loss.item())
                n_b += 1
            sched.step()
            last_loss = ep_loss / max(1, n_b)
            if (ep + 1) % 3 == 0 or ep == n_ep - 1:
                print(f"[{tag}] Epoch {ep+1:2d}/{n_ep} | loss={last_loss:.4f} | elapsed={time.time()-t0:.1f}s", flush=True)

    # Set clean exploration stds for PPO start
    with torch.no_grad():
        model.log_std.copy_(torch.tensor([-0.90, -0.90, -1.05], device=device))
    return last_loss


# ---------------------------------------------------------------------------
# Phase 1 & 2: Asymmetric Recurrent PPO + Curriculum + PFSP Self-Play League
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--time-budget-min", type=float, default=13.5)
    parser.add_argument("--n-workers", type=int, default=4)
    parser.add_argument("--envs-per-worker", type=int, default=8)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--bc-steps-per-env", type=int, default=1600)
    parser.add_argument("--bc-epochs", type=int, default=18)
    parser.add_argument("--rollout-len", type=int, default=256)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--ppo-epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2.2e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.n_workers > 4:
        raise ValueError("CPU env workers must be capped at <= 4!")

    t_start = time.time()
    deadline = t_start + args.time_budget_min * 60.0

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Gemini Neon AWRAS-X Trainer | device={device} | workers={args.n_workers}x{args.envs_per_worker} | budget={args.time_budget_min:.1f}m ===", flush=True)

    weights_dir = _HERE / "weights"
    pool_dir = weights_dir / "pool"
    weights_dir.mkdir(parents=True, exist_ok=True)
    pool_dir.mkdir(parents=True, exist_ok=True)

    # Sanity check oracle teacher
    ts = evaluate_teacher_sanity(rounds=6)
    print(f"[Sanity] Oracle Teacher vs Ace (6 rds): W={ts['wins']} L={ts['losses']} D={ts['draws']} crash={ts['crashes']} acc={ts['acc']*100:.1f}% ({ts['hits']}/{ts['shots']})", flush=True)

    model = DogfightActorCritic(hidden_dim=args.hidden_dim).to(device)
    vec_env = VecDogfightEnv(n_workers=args.n_workers, envs_per_worker=args.envs_per_worker, seed=args.seed)

    # Phase 0: BC + DAgger Warm-Start
    bc_steps = 256 if args.smoke else args.bc_steps_per_env
    bc_epochs = 2 if args.smoke else args.bc_epochs
    run_bc_warmstart(
        model,
        vec_env,
        device,
        weights_dir=weights_dir,
        steps_per_env=bc_steps,
        epochs=bc_epochs,
        seq_len=args.seq_len,
        dagger_rounds=1 if args.smoke else 2,
    )

    latest_path = weights_dir / "fighter_latest.npz"
    best_path = weights_dir / "fighter.npz"
    model.export_npz(latest_path)
    parity = verify_export_parity(model, latest_path)
    print(f"[Parity] PyTorch vs PureNumPy max diff = {parity:.2e}", flush=True)
    assert parity < 1e-4, f"Parity mismatch: {parity}"

    ev_ace = vec_env.eval_parallel(latest_path, "ace", rounds=4 if args.smoke else 12, seed_base=5000)
    ev_sp = vec_env.eval_parallel(latest_path, "sparring", rounds=4 if args.smoke else 8, seed_base=5150)
    ev_rk = vec_env.eval_parallel(latest_path, "rookie", rounds=4 if args.smoke else 8, seed_base=5100)
    print(
        f"[Post-BC Eval] vs Ace: {ev_ace['wins']}/{ev_ace['rounds']} ({ev_ace['win_rate']*100:.0f}%, acc={ev_ace['acc']*100:.1f}%, hp={ev_ace['avg_hp_diff']:+.1f}, cr={ev_ace['crashes']}) | "
        f"vs Sparring: {ev_sp['wins']}/{ev_sp['rounds']} ({ev_sp['win_rate']*100:.0f}%) | "
        f"vs Rookie: {ev_rk['wins']}/{ev_rk['rounds']} ({ev_rk['win_rate']*100:.0f}%)",
        flush=True,
    )

    model.export_npz(best_path)
    best_score = (
        ev_ace["win_rate"] * 80.0
        + ev_sp["win_rate"] * 70.0
        + ev_ace["avg_hp_diff"] * 0.15
        + ev_ace["acc"] * 20.0
        - (ev_ace["crashes"] + ev_sp["crashes"]) * 25.0
    )

    # Save BC snapshot into league pool
    bc_snap = pool_dir / "ckpt_000_bc.npz"
    model.export_npz(bc_snap)
    league_ckpts: list[Path] = [bc_snap]
    league_win_rates: dict[str, float] = {str(bc_snap): 0.5, "ace": ev_ace["win_rate"], "sparring": ev_sp["win_rate"]}

    # Setup PPO optimizer (separate critic lr so critic adapts fast!)
    actor_params = [p for n, p in model.named_parameters() if not n.startswith("critic_net.")]
    critic_params = [p for n, p in model.named_parameters() if n.startswith("critic_net.")]
    optimizer = torch.optim.Adam(
        [
            {"params": actor_params, "lr": args.lr},
            {"params": critic_params, "lr": args.lr * 2.5},
        ],
        eps=1e-5,
    )

    # Initial Curriculum Phase 1 config
    phase = 1
    vec_env.set_config(
        opp_pool=["drone", "rookie", "ace"],
        opp_probs=[0.10, 0.25, 0.65],
        scen_pool=["neutral", "random", "defensive"],
        scen_probs=[0.65, 0.20, 0.15],
        shaping_scale=1.0,
    )

    T = args.rollout_len
    N = vec_env.n_envs
    H = args.hidden_dim
    seq_len = args.seq_len
    assert T % seq_len == 0
    chunks_per_env = T // seq_len

    # Pre-allocate rollout buffers on CPU/GPU
    buf_feat = torch.zeros((T, N, FEATURE_DIM), dtype=torch.float32, device=device)
    buf_priv = torch.zeros((T, N, PRIV_DIM), dtype=torch.float32, device=device)
    buf_u_ctrl = torch.zeros((T, N, 3), dtype=torch.float32, device=device)
    buf_fire = torch.zeros((T, N), dtype=torch.float32, device=device)
    buf_logp = torch.zeros((T, N), dtype=torch.float32, device=device)
    buf_val = torch.zeros((T, N), dtype=torch.float32, device=device)
    buf_rew = torch.zeros((T, N), dtype=torch.float32, device=device)
    buf_done = torch.zeros((T, N), dtype=torch.float32, device=device)
    buf_h_in = torch.zeros((T, N, H), dtype=torch.float32, device=device)

    feats_np, privs_np = vec_env.reset()
    cur_h = torch.zeros((1, N, H), dtype=torch.float32, device=device)
    cur_done = torch.ones(N, dtype=torch.float32, device=device)

    gamma = 0.992
    gae_lambda = 0.95
    clip_eps = 0.18
    vf_coef = 0.5
    ent_c_coef = 0.004
    ent_f_coef = 0.008

    total_steps = 0
    update = 0
    recent_eps: list[dict[str, Any]] = []
    history: list[dict[str, Any]] = [
        {
            "update": 0,
            "steps": 0,
            "elapsed_s": round(time.time() - t_start, 1),
            "phase": 0,
            "eval_ace_wr": ev_ace["win_rate"],
            "eval_ace_acc": ev_ace["acc"],
            "eval_ace_hp_diff": ev_ace["avg_hp_diff"],
            "eval_rookie_wr": ev_rk["win_rate"],
        }
    ]

    max_updates = 3 if args.smoke else 100000
    eval_every = 2 if args.smoke else 24
    snap_every = 2 if args.smoke else 32

    try:
        while update < max_updates and time.time() < deadline - 35.0:
            update += 1
            t_upd = time.time()

            # Anneal learning rate gently over time budget
            progress = min(1.0, (time.time() - t_start) / max(60.0, args.time_budget_min * 60.0))
            lr_mult = 0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * progress))
            # Critic warmup on first 4 updates so BC actor isn't perturbed by uncalibrated critic!
            actor_lr = (args.lr * 0.05) if update <= 4 else (args.lr * lr_mult)
            critic_lr = args.lr * 2.5 * lr_mult
            optimizer.param_groups[0]["lr"] = actor_lr
            optimizer.param_groups[1]["lr"] = critic_lr

            # --- 1. Rollout Collection ---
            model.eval()
            for t in range(T):
                # Reset hidden state for newly started episodes
                cur_h = cur_h * (1.0 - cur_done).view(1, N, 1)
                buf_h_in[t] = cur_h.squeeze(0)
                buf_done[t] = cur_done

                f_t = torch.from_numpy(feats_np).to(device)
                p_t = torch.from_numpy(privs_np).to(device)
                buf_feat[t] = f_t
                buf_priv[t] = p_t

                env_act, u_ctrl, fire_s, logp, val, cur_h = model.act(f_t, p_t, cur_h, deterministic=False)
                buf_u_ctrl[t] = u_ctrl
                buf_fire[t] = fire_s
                buf_logp[t] = logp
                buf_val[t] = val

                feats_np, privs_np, rews_np, dones_np, ep_infos = vec_env.step(env_act.cpu().numpy())
                buf_rew[t] = torch.from_numpy(rews_np).to(device)
                cur_done = torch.from_numpy(dones_np).to(device)
                recent_eps.extend(ep_infos)

            total_steps += T * N

            # Bootstrap value at T
            with torch.no_grad():
                h_boot = cur_h * (1.0 - cur_done).view(1, N, 1)
                f_last = torch.from_numpy(feats_np).to(device)
                p_last = torch.from_numpy(privs_np).to(device)
                _, h_last_next = model.actor_step(f_last, h_boot)
                next_val = model.critic_forward(f_last, p_last, h_last_next.squeeze(0))

            # --- 2. GAE ---
            adv = torch.zeros((T, N), dtype=torch.float32, device=device)
            last_gae = torch.zeros(N, dtype=torch.float32, device=device)
            for t in reversed(range(T)):
                if t == T - 1:
                    next_nonterminal = 1.0 - cur_done
                    nv = next_val
                else:
                    next_nonterminal = 1.0 - buf_done[t + 1]
                    nv = buf_val[t + 1]
                delta = buf_rew[t] + gamma * nv * next_nonterminal - buf_val[t]
                last_gae = delta + gamma * gae_lambda * next_nonterminal * last_gae
                adv[t] = last_gae
            ret = adv + buf_val

            # --- 3. Recurrent PPO Update (Truncated BPTT chunks of length seq_len) ---
            model.train()
            M = chunks_per_env * N

            def _chunk(x: torch.Tensor) -> torch.Tensor:
                rest = x.shape[2:]
                return x.view(chunks_per_env, seq_len, N, *rest).permute(1, 0, 2, *range(3, 3 + len(rest))).reshape(seq_len, M, *rest)

            c_feat = _chunk(buf_feat)
            c_priv = _chunk(buf_priv)
            c_u = _chunk(buf_u_ctrl)
            c_f = _chunk(buf_fire)
            c_old_logp = _chunk(buf_logp)
            c_old_val = _chunk(buf_val)
            c_done = _chunk(buf_done)
            c_adv = _chunk(adv)
            c_ret = _chunk(ret)
            c_h0 = buf_h_in[0::seq_len].reshape(1, M, H).detach()

            # Normalize advantages globally
            c_adv = (c_adv - c_adv.mean()) / (c_adv.std() + 1e-8)

            mb_size = max(16, M // 4)
            pg_losses, vf_losses, kls, ent_cs, ent_fs = [], [], [], [], []

            for _ in range(args.ppo_epochs):
                perm = torch.randperm(M, device=device)
                for s_idx in range(0, M, mb_size):
                    idx = perm[s_idx : s_idx + mb_size]
                    new_logp, ent_c, ent_f, new_val, _ = model.evaluate_seq(
                        c_feat[:, idx],
                        c_priv[:, idx],
                        c_h0[:, idx],
                        c_done[:, idx],
                        c_u[:, idx],
                        c_f[:, idx],
                    )
                    log_ratio = new_logp - c_old_logp[:, idx]
                    ratio = log_ratio.exp()
                    mb_adv = c_adv[:, idx]

                    pg1 = -mb_adv * ratio
                    pg2 = -mb_adv * torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
                    pg_loss = torch.max(pg1, pg2).mean()

                    # Clipped value loss
                    v_pred = new_val
                    v_old = c_old_val[:, idx]
                    v_clipped = v_old + torch.clamp(v_pred - v_old, -10.0, 10.0)
                    vf_loss = 0.5 * torch.max((v_pred - c_ret[:, idx]) ** 2, (v_clipped - c_ret[:, idx]) ** 2).mean()

                    loss = pg_loss + vf_coef * vf_loss - ent_c_coef * ent_c.mean() - ent_f_coef * ent_f.mean()

                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 0.7)
                    optimizer.step()

                    with torch.no_grad():
                        approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
                    pg_losses.append(pg_loss.item())
                    vf_losses.append(vf_loss.item())
                    kls.append(approx_kl)
                    ent_cs.append(ent_c.mean().item())
                    ent_fs.append(ent_f.mean().item())

                if np.mean(kls[-4:]) > 0.035:
                    break

            # Clamp exploration std within sensible range
            with torch.no_grad():
                model.log_std.clamp_(-2.1, -0.25)

            # Update per-opponent win rates from completed training episodes
            if recent_eps:
                for ep in recent_eps:
                    op = ep["opp"]
                    prev = league_win_rates.get(op, 0.5)
                    w = 1.0 if ep["winner"] == 0 else (0.5 if ep["winner"] == -1 else 0.0)
                    league_win_rates[op] = 0.90 * prev + 0.10 * w

            # --- 4. Logging ---
            if update % 6 == 0 or update == 1:
                dt_u = time.time() - t_upd
                sps = (T * N) / max(1e-3, dt_u)
                if recent_eps:
                    wr = sum(1 for e in recent_eps if e["winner"] == 0) / len(recent_eps)
                    ko = sum(1 for e in recent_eps if e["winner"] == 0 and e["reason"] == "laser_ko") / len(recent_eps)
                    cr = sum(1 for e in recent_eps if e["winner"] == 1 and e["reason"] == "opponent_crash") / len(recent_eps)
                    th = sum(e["hits0"] for e in recent_eps)
                    ts_s = sum(e["shots0"] for e in recent_eps)
                    acc = th / max(1, ts_s)
                    recent_eps.clear()
                else:
                    wr = ko = cr = acc = 0.0
                stds = model.log_std.exp().detach().cpu().numpy()
                print(
                    f"[P{phase} U{update:03d}] steps={total_steps/1e6:.2f}M ({sps:.0f} sps) | "
                    f"train_wr={wr*100:4.0f}% ko={ko*100:3.0f}% cr={cr*100:2.0f}% acc={acc*100:4.1f}% | "
                    f"rew={buf_rew.mean().item():+.3f} kl={np.mean(kls):.4f} std=({stds[0]:.2f},{stds[1]:.2f},{stds[2]:.2f}) | "
                    f"t={(time.time()-t_start)/60:.1f}m",
                    flush=True,
                )

            # --- 5. Phase Transition (Curriculum -> PFSP Self-Play League) ---
            elapsed_min = (time.time() - t_start) / 60.0
            if phase == 1 and (elapsed_min >= 3.2 or (update >= 24 and league_win_rates.get("ace", 0.0) >= 0.78)):
                phase = 2
                print(f"\n>>> [PHASE 2] Entering PFSP Self-Play League at U{update} ({elapsed_min:.1f}m)! <<<\n", flush=True)

            # --- 6. Snapshot into League Pool & Refresh PFSP Sampling ---
            if update % snap_every == 0:
                snap_path = pool_dir / f"ckpt_{update:04d}.npz"
                model.export_npz(snap_path)
                league_ckpts.append(snap_path)
                league_win_rates[str(snap_path)] = 0.50
                if len(league_ckpts) > 15:
                    league_ckpts = [league_ckpts[0]] + league_ckpts[-14:]

                if phase == 1:
                    vec_env.set_config(
                        opp_pool=["rookie", "ace", "sparring", str(snap_path)],
                        opp_probs=[0.08, 0.52, 0.20, 0.20],
                        scen_pool=["neutral", "random", "defensive"],
                        scen_probs=[0.70, 0.18, 0.12],
                        shaping_scale=0.90,
                    )
                else:
                    # PFSP: 18% ace + 22% sparring lead-shooter + 28% latest mirror + 32% prioritized history
                    hist_paths = [str(p) for p in league_ckpts[:-1]]
                    latest_snap = str(league_ckpts[-1])
                    opp_pool = ["ace", "sparring", latest_snap]
                    opp_probs = [0.18, 0.22, 0.28]
                    if hist_paths:
                        weights = []
                        for hp in hist_paths:
                            wr_h = float(np.clip(league_win_rates.get(hp, 0.5), 0.05, 0.95))
                            weights.append((1.0 - wr_h) ** 1.8 + 0.05)
                        w_sum = sum(weights)
                        for hp, w in zip(hist_paths, weights):
                            opp_pool.append(hp)
                            opp_probs.append(0.32 * (w / w_sum))
                    else:
                        opp_probs = [0.25, 0.30, 0.45]

                    shaping_s = max(0.55, 0.85 - 0.30 * progress)
                    vec_env.set_config(
                        opp_pool=opp_pool,
                        opp_probs=opp_probs,
                        scen_pool=["neutral", "random", "defensive"],
                        scen_probs=[0.75, 0.15, 0.10],
                        shaping_scale=shaping_s,
                    )

            # --- 7. Periodic Parallel Validation & Best Checkpoint Tracking ---
            if update % eval_every == 0:
                model.export_npz(latest_path)
                ev_ace = vec_env.eval_parallel(latest_path, "ace", rounds=4 if args.smoke else 12, seed_base=5000)
                ev_sp = vec_env.eval_parallel(latest_path, "sparring", rounds=4 if args.smoke else 8, seed_base=5200)
                ev_self = vec_env.eval_parallel(latest_path, str(best_path), rounds=4 if args.smoke else 12, seed_base=5400)

                score = (
                    ev_ace["win_rate"] * 80.0
                    + ev_sp["win_rate"] * 75.0
                    + ev_self["win_rate"] * 70.0
                    + ev_ace["avg_hp_diff"] * 0.15
                    + ev_self["avg_hp_diff"] * 0.25
                    + ev_ace["acc"] * 15.0
                    - (ev_ace["crashes"] + ev_sp["crashes"] + ev_self["crashes"]) * 25.0
                )

                promoted = False
                if (
                    ev_ace["win_rate"] >= 0.80
                    and ev_ace["crashes"] == 0
                    and (
                        ev_self["win_rate"] > 0.55
                        or (ev_self["win_rate"] >= 0.50 and ev_self["avg_hp_diff"] > 5.0)
                        or score > best_score + 4.0
                    )
                ):
                    model.export_npz(best_path)
                    best_score = score
                    promoted = True
                elif best_score < 110.0 and score > best_score:
                    model.export_npz(best_path)
                    best_score = score
                    promoted = True

                tag = " *** NEW BEST ***" if promoted else ""
                print(
                    f"[EVAL U{update:03d}] vs Ace: {ev_ace['wins']}/{ev_ace['rounds']} ({ev_ace['win_rate']*100:.0f}%, acc={ev_ace['acc']*100:.1f}%, hp={ev_ace['avg_hp_diff']:+.1f}, cr={ev_ace['crashes']}) | "
                    f"vs Spar: {ev_sp['wins']}/{ev_sp['rounds']} ({ev_sp['win_rate']*100:.0f}%) | "
                    f"vs PrevBest: {ev_self['wins']}/{ev_self['rounds']} (hp={ev_self['avg_hp_diff']:+.1f}){tag}",
                    flush=True,
                )
                history.append(
                    {
                        "update": update,
                        "steps": total_steps,
                        "elapsed_s": round(time.time() - t_start, 1),
                        "phase": phase,
                        "eval_ace_wr": ev_ace["win_rate"],
                        "eval_ace_acc": ev_ace["acc"],
                        "eval_ace_hp_diff": ev_ace["avg_hp_diff"],
                        "eval_spar_wr": ev_sp["win_rate"],
                        "eval_vs_best_wr": ev_self["win_rate"],
                        "eval_vs_best_hp_diff": ev_self["avg_hp_diff"],
                        "promoted": promoted,
                    }
                )

        # Final tournament using fast parallel workers BEFORE closing vec_env!
        model.export_npz(latest_path)
        print("\n=== Final Tournament: Best vs Latest & Benchmark Opponents ===", flush=True)
        h2h = vec_env.eval_parallel(latest_path, str(best_path), rounds=8 if args.smoke else 20, seed_base=8000)
        ace_best = vec_env.eval_parallel(best_path, "ace", rounds=4 if args.smoke else 20, seed_base=8100)
        ace_lat = vec_env.eval_parallel(latest_path, "ace", rounds=4 if args.smoke else 20, seed_base=8100)
        print(f"[Final H2H] Latest vs Best: {h2h['wins']}W-{h2h['losses']}L-{h2h['draws']}D (hp_diff={h2h['avg_hp_diff']:+.1f})", flush=True)
        print(f"[Final Ace] Best: {ace_best['wins']}/{ace_best['rounds']} (acc={ace_best['acc']*100:.1f}%, cr={ace_best['crashes']}) | Latest: {ace_lat['wins']}/{ace_lat['rounds']} (acc={ace_lat['acc']*100:.1f}%, cr={ace_lat['crashes']})", flush=True)
        if h2h["win_rate"] > 0.55 and ace_lat["win_rate"] >= ace_best["win_rate"] - 0.05 and ace_lat["crashes"] == 0:
            print("[Final] Promoting Latest -> weights/fighter.npz!", flush=True)
            model.export_npz(best_path)

        final_eval = {}
        for opp in ("drone", "rookie", "ace", "sparring"):
            ev = vec_env.eval_parallel(best_path, opp, rounds=4 if args.smoke else 20, seed_base=9000)
            final_eval[opp] = ev
            print(
                f"[FINAL vs {opp:8s}] {ev['wins']:2d}/{ev['rounds']} ({ev['win_rate']*100:5.1f}%) | "
                f"acc={ev['acc']*100:5.1f}% ({ev['hits_a']}/{ev['shots_a']}) | "
                f"hp_diff={ev['avg_hp_diff']:+6.1f} | crashes={ev['crashes']} | avg_t={ev['avg_t']:.1f}s",
                flush=True,
            )
        ev_def_final = vec_env.eval_parallel(best_path, "ace", rounds=4 if args.smoke else 12, seed_base=9500, scenario="defensive")
        final_eval["ace_defensive"] = ev_def_final
        print(
            f"[FINAL vs ace_def ] {ev_def_final['wins']:2d}/{ev_def_final['rounds']} ({ev_def_final['win_rate']*100:5.1f}%) | "
            f"acc={ev_def_final['acc']*100:5.1f}% | hp_diff={ev_def_final['avg_hp_diff']:+6.1f}",
            flush=True,
        )

    finally:
        vec_env.close()

    metrics = {
        "total_steps": total_steps,
        "total_updates": update,
        "elapsed_min": round((time.time() - t_start) / 60.0, 2),
        "teacher_sanity": ts,
        "final_eval": final_eval,
        "history": history,
    }
    (weights_dir / "train_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"=== Done in {(time.time()-t_start)/60:.2f} min. Saved weights/fighter.npz & weights/train_metrics.json ===", flush=True)


if __name__ == "__main__":
    main()
