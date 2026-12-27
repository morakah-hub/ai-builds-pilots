"""GPU Training Pipeline for Gemini Neon (AWRAS 2027 Benchmark).

Two-stage training per task:
  Stage 0: Untrained baseline checkpoint -> saves `early` progression replay
  Stage 1: Multi-round DAgger Behavioral Cloning (privileged teacher -> noisy GRU student)
           -> saves `mid` progression replay at intermediate checkpoint
  Stage 2: Recurrent PPO Reinforcement Learning fine-tuning directly on the noisy,
           partially-observable, domain-randomized benchmark environment
           -> exports best neural weights `.npz` & saves `final` progression replay

Strictly respects <= 4 CPU workers on shared remote training machine.
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

# Ensure deps, Environment Claude, and benchmark are importable
_HERE = Path(__file__).resolve().parent
for p in (
    str(_HERE / "deps"),
    str(_HERE / "Environment Claude"),
    str(_HERE.parent / "Environment Claude"),
    str(_HERE),
    str(_HERE.parent),
):
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from awras_sim import Recorder
from benchmark.tasks import BENCHMARK_TASKS, DEV_SEEDS, make_env
from policy_net import NumpyGRUPolicy, ObsFeatureExtractor
from teachers import make_teacher


# --------------------------------------------------------------------------
# PyTorch Recurrent GRU Actor & Critic (exact mirror of NumpyGRUPolicy)
# --------------------------------------------------------------------------
class ActorGRU(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.enc = nn.Linear(in_dim, hidden_dim)
        self.ln = nn.LayerNorm(hidden_dim)
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.head1 = nn.Linear(hidden_dim, hidden_dim)
        self.head2 = nn.Linear(hidden_dim, 3)
        self.log_std = nn.Parameter(torch.tensor([-2.1, -2.1, -2.2], dtype=torch.float32))

    def forward_raw(
        self, x: torch.Tensor, h: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """x: (B, T, in_dim) -> raw logits (B, T, 3), h_next (1, B, H)."""
        e = torch.tanh(self.ln(self.enc(x)))
        out, h_next = self.gru(e, h)
        u = torch.tanh(self.head1(out + e))
        raw = self.head2(u)
        return raw, h_next

    def raw_to_action(self, raw: torch.Tensor) -> torch.Tensor:
        roll = torch.tanh(raw[..., 0:1])
        pitch = torch.tanh(raw[..., 1:2])
        thr = torch.sigmoid(raw[..., 2:3])
        return torch.cat([roll, pitch, thr], dim=-1)

    def forward(
        self, x: torch.Tensor, h: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        raw, h_next = self.forward_raw(x, h)
        return self.raw_to_action(raw), h_next

    def export_npz(self, path: Path, obs_mean: np.ndarray, obs_std: np.ndarray) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in self.state_dict().items()}
        np.savez(
            path,
            obs_mean=obs_mean.astype(np.float32),
            obs_std=obs_std.astype(np.float32),
            enc_w=sd["enc.weight"],
            enc_b=sd["enc.bias"],
            ln_w=sd["ln.weight"],
            ln_b=sd["ln.bias"],
            gru_w_ih=sd["gru.weight_ih_l0"],
            gru_b_ih=sd["gru.bias_ih_l0"],
            gru_w_hh=sd["gru.weight_hh_l0"],
            gru_b_hh=sd["gru.bias_hh_l0"],
            head1_w=sd["head1.weight"],
            head1_b=sd["head1.bias"],
            head2_w=sd["head2.weight"],
            head2_b=sd["head2.bias"],
        )


class CriticGRU(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.enc = nn.Linear(in_dim, hidden_dim)
        self.ln = nn.LayerNorm(hidden_dim)
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.head1 = nn.Linear(hidden_dim, hidden_dim)
        self.head2 = nn.Linear(hidden_dim, 1)

    def forward(
        self, x: torch.Tensor, h: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        e = torch.tanh(self.ln(self.enc(x)))
        out, h_next = self.gru(e, h)
        u = torch.tanh(self.head1(out + e))
        val = self.head2(u).squeeze(-1)
        return val, h_next


def verify_numpy_equivalence(actor: ActorGRU, npz_path: Path, task_name: str) -> None:
    """Verify exact numerical match between PyTorch ActorGRU and pure NumPy policy."""
    env = make_env(task_name, randomize=False)
    obs, _ = env.reset(seed=100)
    np_pol = NumpyGRUPolicy(task_name, npz_path)
    ext = ObsFeatureExtractor(task_name)
    data = np.load(npz_path)
    mean, std = data["obs_mean"], data["obs_std"]

    actor.eval()
    device = next(actor.parameters()).device
    h = None
    max_diff = 0.0
    for i in range(10):
        a_np = np_pol(obs, reset=(i == 0))
        if i == 0:
            ext.reset()
        feat = np.clip((ext(obs) - mean) / std, -8.0, 8.0)
        with torch.no_grad():
            x_t = torch.from_numpy(feat).to(device).view(1, 1, -1)
            a_t, h = actor(x_t, h)
            a_pt = a_t.squeeze().cpu().numpy()
        max_diff = max(max_diff, float(np.max(np.abs(a_np - a_pt))))
        obs, _, term, trunc, _ = env.step(a_np)
        if term or trunc:
            break
    assert max_diff < 1e-4, f"NumPy/PyTorch mismatch: {max_diff}"


# --------------------------------------------------------------------------
# Score-aligned reward shaping for Stage 2 PPO (training only!)
# --------------------------------------------------------------------------
def shaped_reward(
    task_name: str, env, base_reward: float, action: np.ndarray, prev_action: np.ndarray, info: dict[str, Any]
) -> float:
    sim = env.sim
    # Mild action smoothness & anti-stall penalty
    d_act = float(np.sum((action - prev_action) ** 2))
    stall_pen = -0.06 if (abs(sim.alpha) > sim.params.alpha_stall and not sim.on_rail) else 0.0

    if task_name == "catapult_cruise_wind":
        t_alt, t_hdg, t_spd = env.task._targets(sim.t)
        roll, pitch, yaw = sim.euler
        alt_e = abs(t_alt - float(sim.pos[2]))
        hdg_e = abs((t_hdg - yaw + math.pi) % (2 * math.pi) - math.pi)
        spd_e = abs(t_spd - float(sim.airspeed))
        r = 0.15 + 0.40 * math.exp(-alt_e / 8.0) + 0.40 * math.exp(-hdg_e / 0.40) + 0.25 * math.exp(-spd_e / 3.0)
        if sim.t < 3.0 and float(sim.pos[2]) < 15.0:
            r += 0.08 * max(0.0, float(sim.vel[2]))
        if sim.crashed:
            r -= 20.0
        return 0.05 * r + stall_pen - 0.008 * d_act

    if task_name == "visual_gate_slalom":
        r = float(base_reward) * 0.25
        # Small speed incentive for time bonus when not stalling
        r += 0.003 * min(float(sim.airspeed), 24.0)
        if float(sim.pos[2]) < 10.0:
            r -= 0.10
        return r + stall_pen - 0.006 * d_act

    if task_name == "visual_intercept":
        r = float(base_reward) * 0.20
        # Strong AGL floor margin protection (4.6m floor -> penalize below 9m)
        z = float(sim.pos[2])
        if z < 9.0:
            r -= 0.15 * (9.0 - z)
        return r + stall_pen - 0.006 * d_act

    if task_name == "engine_out_belly_landing":
        z = float(sim.pos[2])
        lz = env.task._lz_pos
        horiz = math.hypot(float(sim.pos[0] - lz[0]), float(sim.pos[1] - lz[1]))
        roll, pitch, _ = sim.euler
        sink = max(0.0, -float(sim.vel[2]))
        gspd = math.hypot(float(sim.vel[0]), float(sim.vel[1]))

        if sim.landed:
            lz_bonus = 25.0 if horiz <= env.task.LZ_RADIUS else 12.0 * math.exp(-(horiz - env.task.LZ_RADIUS) / 70.0)
            surv_bonus = 8.0 * min(1.0, env.task._post_fault_s / 6.0)
            return 25.0 + lz_bonus + surv_bonus
        if sim.crashed:
            gentle = (
                math.exp(-max(0.0, sink - 1.5) / 2.5)
                * math.exp(-max(0.0, abs(roll) - 0.21) / 0.45)
                * math.exp(-max(0.0, gspd - 17.0) / 8.0)
            )
            lz_f = 1.0 if horiz <= env.task.LZ_RADIUS else math.exp(-(horiz - env.task.LZ_RADIUS) / 70.0)
            return -12.0 + 10.0 * gentle * (0.4 + 0.6 * lz_f)
        # Alive shaping: stay controlled, move toward LZ, low bank & gentle sink near ground
        r = 0.02 + 0.04 * math.exp(-horiz / 110.0)
        if z < 7.0:
            r += 0.05 * math.exp(-abs(roll) / 0.2) + 0.05 * math.exp(-max(0.0, sink - 1.0) / 1.5)
        return r + stall_pen - 0.006 * d_act

    return float(base_reward)


# --------------------------------------------------------------------------
# Worker functions (CPU rollout collection, capped <= 4 workers)
# --------------------------------------------------------------------------
def _collect_dagger_episode(args: tuple) -> tuple[np.ndarray, np.ndarray, float, bool]:
    task_name, seed, weights_path_str, teacher_prob, dogfight_aug = args
    env = make_env(task_name, randomize=True)
    obs, _ = env.reset(seed=seed)

    # Dogfight search augmentation on a subset of Task 3 episodes: spawn target off-axis/behind
    blind_mode = False
    if task_name == "visual_intercept" and dogfight_aug:
        rng = np.random.default_rng(seed + 77777)
        yaw = env.sim.euler[2]
        off = float(rng.choice([-1.0, 1.0])) * float(rng.uniform(1.1, 2.5))
        dist0 = float(rng.uniform(45.0, 85.0))
        az = yaw + off
        env.task._target_pos = env.sim.pos + np.array(
            (dist0 * math.cos(az), dist0 * math.sin(az), float(rng.uniform(-6.0, 6.0))),
            dtype=np.float64,
        )
        env.task._target_pos[2] = float(np.clip(env.task._target_pos[2], 20.0, 55.0))
        env.task._base_z = float(env.task._target_pos[2])
        env.task.camera.reset(
            np.random.default_rng(seed + 88888),
            env.sim.pos,
            env.sim.quat,
            env.task._target_pos,
            env.task.TARGET_RADIUS,
            t=0.0,
        )
        obs = env._obs()
        blind_mode = True

    ext = ObsFeatureExtractor(task_name)
    teacher = make_teacher(task_name)
    ext.reset()
    teacher.reset()
    if blind_mode:
        # Hint initial search turn direction based on spawn side
        rel = env.task._target_pos - env.sim.pos
        yaw = env.sim.euler[2]
        ang = ((math.atan2(rel[1], rel[0]) - yaw + math.pi) % (2 * math.pi)) - math.pi
        teacher.last_side = -1.0 if ang > 0 else 1.0

    student = NumpyGRUPolicy(task_name, weights_path_str) if weights_path_str else None
    if student is not None:
        student.reset()

    rng_mix = np.random.default_rng(seed + 1337)
    feats: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    done = False
    info: dict[str, Any] = {}
    step = 0
    while not done:
        f = ext(obs)
        t_act = teacher(env)
        feats.append(f)
        targets.append(t_act)

        if student is not None and rng_mix.random() > teacher_prob:
            exec_act = student(obs, reset=False)
        else:
            # Still advance student hidden state so its GRU stays synced!
            if student is not None:
                _ = student(obs, reset=False)
            exec_act = t_act
            # Tiny exploration jitter during pure-teacher rollouts for recovery coverage
            if teacher_prob >= 0.99 and step > 2:
                jitter = rng_mix.normal(0.0, (0.04, 0.04, 0.02))
                exec_act = np.array(
                    (
                        np.clip(exec_act[0] + jitter[0], -1.0, 1.0),
                        np.clip(exec_act[1] + jitter[1], -1.0, 1.0),
                        np.clip(exec_act[2] + jitter[2], 0.0, 1.0),
                    ),
                    dtype=np.float32,
                )

        obs, _, term, trunc, info = env.step(exec_act)
        done = bool(term or trunc)
        step += 1

    return (
        np.asarray(feats, dtype=np.float32),
        np.asarray(targets, dtype=np.float32),
        float(info.get("score", 0.0)),
        bool(info.get("success", False)),
    )


def _collect_ppo_episode(args: tuple) -> dict[str, Any]:
    task_name, seed, weights_path_str, log_std_np = args
    env = make_env(task_name, randomize=True)
    obs, _ = env.reset(seed=seed)

    pol = NumpyGRUPolicy(task_name, weights_path_str)
    pol.reset()
    rng = np.random.default_rng(seed + 424242)
    std = np.exp(log_std_np).astype(np.float32)

    feats: list[np.ndarray] = []
    raw_acts: list[np.ndarray] = []
    log_probs: list[float] = []
    rewards: list[float] = []
    dones: list[float] = []

    prev_act = np.array((0.0, 0.0, 0.35), dtype=np.float32)
    done = False
    info: dict[str, Any] = {}
    while not done:
        feat = pol.extractor(obs)
        x = np.clip((feat - pol.obs_mean) / pol.obs_std, -8.0, 8.0)

        # Forward pass to pre-activation logits (raw mean)
        e = np.tanh(
            ((pol.enc_w @ x + pol.enc_b - np.mean(pol.enc_w @ x + pol.enc_b))
             / np.sqrt(np.var(pol.enc_w @ x + pol.enc_b) + 1e-5)) * pol.ln_w + pol.ln_b
        )
        gi = pol.gru_w_ih @ e + pol.gru_b_ih
        gh = pol.gru_w_hh @ pol.h + pol.gru_b_hh
        H = pol.hidden_dim
        r_g = 1.0 / (1.0 + np.exp(-np.clip(gi[:H] + gh[:H], -30.0, 30.0)))
        z_g = 1.0 / (1.0 + np.exp(-np.clip(gi[H:2 * H] + gh[H:2 * H], -30.0, 30.0)))
        n_g = np.tanh(gi[2 * H:] + r_g * gh[2 * H:])
        pol.h = (1.0 - z_g) * n_g + z_g * pol.h

        u = np.tanh(pol.head1_w @ (pol.h + e) + pol.head1_b)
        raw_mean = (pol.head2_w @ u + pol.head2_b).astype(np.float32)

        # Sample Gaussian noise in pre-squashed logit space (unbounded -> clean exact log_prob!)
        noise = rng.standard_normal(3).astype(np.float32)
        raw_sample = raw_mean + std * noise
        lp = float(-0.5 * np.sum(noise * noise + 2.0 * log_std_np + math.log(2.0 * math.pi)))

        act = np.array(
            (
                math.tanh(float(raw_sample[0])),
                math.tanh(float(raw_sample[1])),
                1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, float(raw_sample[2]))))),
            ),
            dtype=np.float32,
        )

        obs, base_r, term, trunc, info = env.step(act)
        r_sh = shaped_reward(task_name, env, base_r, act, prev_act, info)
        prev_act = act
        done = bool(term or trunc)

        feats.append(x.astype(np.float32))
        raw_acts.append(raw_sample)
        log_probs.append(lp)
        rewards.append(r_sh)
        dones.append(1.0 if term else 0.0)

    return {
        "feats": np.asarray(feats, dtype=np.float32),
        "raw_acts": np.asarray(raw_acts, dtype=np.float32),
        "log_probs": np.asarray(log_probs, dtype=np.float32),
        "rewards": np.asarray(rewards, dtype=np.float32),
        "dones": np.asarray(dones, dtype=np.float32),
        "score": float(info.get("score", 0.0)),
        "success": bool(info.get("success", False)),
        "crashed": bool(info.get("crashed", False)),
        "ep_ret": float(np.sum(rewards)),
    }


def _eval_single_seed(args: tuple) -> tuple[float, bool, bool]:
    task_name, seed, weights_path_str = args
    env = make_env(task_name, randomize=True)
    pol = NumpyGRUPolicy(task_name, weights_path_str)
    obs, _ = env.reset(seed=seed)
    done = False
    first = True
    info: dict[str, Any] = {}
    while not done:
        act = pol(obs, reset=first)
        first = False
        obs, _, term, trunc, info = env.step(act)
        done = bool(term or trunc)
    return float(info.get("score", 0.0)), bool(info.get("success", False)), bool(info.get("crashed", False))


def evaluate_dev(
    task_name: str, weights_path: Path, pool: ProcessPoolExecutor
) -> tuple[float, float, float]:
    res = list(pool.map(_eval_single_seed, [(task_name, s, str(weights_path)) for s in DEV_SEEDS]))
    scores = [r[0] for r in res]
    succs = [r[1] for r in res]
    crashes = [r[2] for r in res]
    return float(np.mean(scores)), float(np.mean(succs)), float(np.mean(crashes))


def record_progression_replay(
    task_name: str, stage: str, weights_path: Path, out_dir: Path, seed: int = 100
) -> float:
    """Record progression replay JSON on dev seed 100 with full task metadata."""
    out_dir.mkdir(parents=True, exist_ok=True)
    env = make_env(task_name, randomize=True)
    pol = NumpyGRUPolicy(task_name, weights_path)
    obs, _ = env.reset(seed=seed)
    rec = Recorder(
        name=f"gemini_neon_{task_name}_{stage}",
        pilot="Gemini Neon",
        metadata={"model": "Gemini Neon", "task": task_name, "stage": stage, "seed": seed},
    )
    done = False
    first = True
    info: dict[str, Any] = {}
    while not done:
        act = pol(obs, reset=first)
        first = False
        obs, _, term, trunc, info = env.step(act)
        rec.add(env.sim, act)
        done = bool(term or trunc)
    if hasattr(env.task, "export_metadata"):
        rec.metadata.update(env.task.export_metadata())
    rec.metadata["score"] = float(info.get("score", 0.0))
    rec.metadata["success"] = bool(info.get("success", False))

    # Write exact filename (overwriting cleanly if re-run)
    out_path = out_dir / f"gemini_neon_{task_name}_{stage}.json"
    import json
    out_path.write_text(json.dumps(rec.to_dict(), separators=(",", ":")), encoding="utf-8")
    return float(info.get("score", 0.0))


# --------------------------------------------------------------------------
# Stage 1: DAgger Supervised GRU Training (Truncated BPTT on GPU)
# --------------------------------------------------------------------------
def train_bc_epochs(
    actor: ActorGRU,
    optimizer: torch.optim.Optimizer,
    episodes: list[tuple[np.ndarray, np.ndarray]],
    obs_mean: np.ndarray,
    obs_std: np.ndarray,
    device: torch.device,
    epochs: int = 12,
    batch_size: int = 16,
    chunk_len: int = 160,
) -> float:
    actor.train()
    n_eps = len(episodes)
    last_loss = 0.0
    for ep in range(epochs):
        perm = np.random.permutation(n_eps)
        total_loss = 0.0
        n_chunks = 0
        for b0 in range(0, n_eps, batch_size):
            idxs = perm[b0:b0 + batch_size]
            B = len(idxs)
            max_T = max(episodes[i][0].shape[0] for i in idxs)
            D = episodes[0][0].shape[1]
            X = np.zeros((B, max_T, D), dtype=np.float32)
            Y = np.zeros((B, max_T, 3), dtype=np.float32)
            M = np.zeros((B, max_T), dtype=np.float32)
            for bi, idx in enumerate(idxs):
                f, y = episodes[idx]
                L = f.shape[0]
                X[bi, :L] = np.clip((f - obs_mean) / obs_std, -8.0, 8.0)
                Y[bi, :L] = y
                M[bi, :L] = 1.0

            X_t = torch.from_numpy(X).to(device)
            Y_t = torch.from_numpy(Y).to(device)
            M_t = torch.from_numpy(M).to(device)

            h = None
            for t0 in range(0, max_T, chunk_len):
                t1 = min(max_T, t0 + chunk_len)
                mask = M_t[:, t0:t1].unsqueeze(-1)
                if mask.sum().item() < 1.0:
                    break
                if h is not None:
                    h = h.detach()
                pred, h = actor(X_t[:, t0:t1], h)
                # Weighted Smooth-L1 + MSE loss (extra precision on roll/pitch)
                diff = pred - Y_t[:, t0:t1]
                weights = torch.tensor([1.2, 1.2, 0.9], device=device)
                mse = ((diff * diff) * weights * mask).sum() / (mask.sum() * 3.0)
                l1 = (F.smooth_l1_loss(pred, Y_t[:, t0:t1], beta=0.05, reduction="none") * weights * mask).sum() / (
                    mask.sum() * 3.0
                )
                loss = mse + 0.35 * l1

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(actor.parameters(), 1.5)
                optimizer.step()
                total_loss += float(loss.item())
                n_chunks += 1
        last_loss = total_loss / max(1, n_chunks)
    return last_loss


# --------------------------------------------------------------------------
# Stage 2: Recurrent PPO Fine-Tuning on GPU
# --------------------------------------------------------------------------
def ppo_update(
    actor: ActorGRU,
    critic: CriticGRU,
    actor_opt: torch.optim.Optimizer,
    critic_opt: torch.optim.Optimizer,
    rollouts: list[dict[str, Any]],
    device: torch.device,
    critic_only: bool = False,
    ppo_epochs: int = 4,
    clip_eps: float = 0.15,
    gamma: float = 0.992,
    lam: float = 0.95,
    ent_coef: float = 0.0015,
    chunk_len: int = 160,
    ref_actor: ActorGRU | None = None,
    kl_coef: float = 0.015,
) -> tuple[float, float]:
    B = len(rollouts)
    max_T = max(r["feats"].shape[0] for r in rollouts)
    D = rollouts[0]["feats"].shape[1]

    X = np.zeros((B, max_T, D), dtype=np.float32)
    A = np.zeros((B, max_T, 3), dtype=np.float32)
    OLP = np.zeros((B, max_T), dtype=np.float32)
    REW = np.zeros((B, max_T), dtype=np.float32)
    DONE = np.zeros((B, max_T), dtype=np.float32)
    MASK = np.zeros((B, max_T), dtype=np.float32)
    LENS = [r["feats"].shape[0] for r in rollouts]

    for i, r in enumerate(rollouts):
        L = LENS[i]
        X[i, :L] = r["feats"]
        A[i, :L] = r["raw_acts"]
        OLP[i, :L] = r["log_probs"]
        REW[i, :L] = r["rewards"]
        DONE[i, :L] = r["dones"]
        MASK[i, :L] = 1.0

    X_t = torch.from_numpy(X).to(device)
    A_t = torch.from_numpy(A).to(device)
    OLP_t = torch.from_numpy(OLP).to(device)
    MASK_t = torch.from_numpy(MASK).to(device)

    # Compute values & GAE
    critic.eval()
    with torch.no_grad():
        vals_t, _ = critic(X_t)
        vals = vals_t.cpu().numpy()

    adv = np.zeros((B, max_T), dtype=np.float32)
    ret = np.zeros((B, max_T), dtype=np.float32)
    for i in range(B):
        L = LENS[i]
        gae = 0.0
        for t in reversed(range(L)):
            next_v = 0.0 if (t == L - 1 and DONE[i, t] > 0.5) else (vals[i, t + 1] if t + 1 < L else vals[i, t])
            delta = REW[i, t] + gamma * (1.0 - DONE[i, t]) * next_v - vals[i, t]
            gae = delta + gamma * lam * (1.0 - DONE[i, t]) * gae
            adv[i, t] = gae
            ret[i, t] = gae + vals[i, t]

    valid_adv = adv[MASK > 0.5]
    adv_norm = (adv - valid_adv.mean()) / (valid_adv.std() + 1e-6)
    ADV_t = torch.from_numpy(adv_norm).to(device)
    RET_t = torch.from_numpy(ret).to(device)

    # Precompute reference actor logits for gentle KL anchor
    ref_raw_t = None
    if ref_actor is not None and not critic_only:
        ref_actor.eval()
        with torch.no_grad():
            ref_raw_t, _ = ref_actor.forward_raw(X_t)

    actor.train()
    critic.train()
    p_loss_sum, v_loss_sum, n_upd = 0.0, 0.0, 0
    epochs = 8 if critic_only else ppo_epochs
    for _ in range(epochs):
        h_a = None
        h_c = None
        for t0 in range(0, max_T, chunk_len):
            t1 = min(max_T, t0 + chunk_len)
            m = MASK_t[:, t0:t1]
            m_sum = m.sum().clamp(min=1.0)
            if m.sum().item() < 1.0:
                break

            if h_c is not None:
                h_c = h_c.detach()
            v_pred, h_c = critic(X_t[:, t0:t1], h_c)
            v_loss = (((v_pred - RET_t[:, t0:t1]) ** 2) * m).sum() / m_sum
            critic_opt.zero_grad()
            v_loss.backward()
            nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
            critic_opt.step()
            v_loss_sum += float(v_loss.item())

            if not critic_only:
                if h_a is not None:
                    h_a = h_a.detach()
                raw_mean, h_a = actor.forward_raw(X_t[:, t0:t1], h_a)
                log_std = actor.log_std.clamp(-3.2, -0.8)
                std = torch.exp(log_std)
                z = (A_t[:, t0:t1] - raw_mean) / std
                new_lp = -0.5 * (z * z + 2.0 * log_std + math.log(2.0 * math.pi)).sum(dim=-1)
                ratio = torch.exp((new_lp - OLP_t[:, t0:t1]).clamp(-5.0, 5.0))
                a_adv = ADV_t[:, t0:t1]
                s1 = ratio * a_adv
                s2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * a_adv
                pg_loss = -(torch.minimum(s1, s2) * m).sum() / m_sum
                ent = (0.5 + 0.5 * math.log(2.0 * math.pi) + log_std).sum()

                kl_loss = torch.tensor(0.0, device=device)
                if ref_raw_t is not None and kl_coef > 0.0:
                    kl_loss = (((raw_mean - ref_raw_t[:, t0:t1]) ** 2).mean(dim=-1) * m).sum() / m_sum

                a_loss = pg_loss - ent_coef * ent + kl_coef * kl_loss
                actor_opt.zero_grad()
                a_loss.backward()
                nn.utils.clip_grad_norm_(actor.parameters(), 0.8)
                actor_opt.step()
                p_loss_sum += float(pg_loss.item())
            n_upd += 1

    return p_loss_sum / max(1, n_upd), v_loss_sum / max(1, n_upd)


# --------------------------------------------------------------------------
# Main per-task trainer
# --------------------------------------------------------------------------
def train_task(
    task_name: str,
    workers: int = 4,
    dagger_rounds: int = 4,
    eps_per_round: int = 36,
    ppo_iters: int = 24,
    ppo_eps_per_iter: int = 12,
    log_csv: Path | None = None,
    resume: bool = False,
    actor_lr: float = 8e-5,
    kl_coef: float = 0.02,
) -> float:
    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    in_dim = ObsFeatureExtractor.feature_dim(task_name)
    weights_dir = _HERE / "weights"
    replays_dir = _HERE / "progression_replays"
    weights_dir.mkdir(parents=True, exist_ok=True)
    replays_dir.mkdir(parents=True, exist_ok=True)

    final_npz = weights_dir / f"{task_name}.npz"
    tmp_npz = weights_dir / f"_tmp_{task_name}.npz"

    print(f"\n{'='*72}")
    print(f"TRAINING TASK: {task_name} | in_dim={in_dim} | device={device} | workers={workers}")
    print(f"{'='*72}", flush=True)

    torch.manual_seed(42)
    np.random.seed(42)
    actor = ActorGRU(in_dim=in_dim, hidden_dim=128).to(device)
    critic = CriticGRU(in_dim=in_dim, hidden_dim=128).to(device)

    obs_mean = np.zeros(in_dim, dtype=np.float32)
    obs_std = np.ones(in_dim, dtype=np.float32)

    def log_row(step: int, mean_rew: float, dev_score: float) -> None:
        if log_csv is None:
            return
        write_hdr = not log_csv.exists()
        with log_csv.open("a", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            if write_hdr:
                w.writerow(["task", "step", "wall_time_s", "mean_reward", "dev_score"])
            w.writerow([task_name, step, round(time.time() - t_start, 2), round(mean_rew, 3), round(dev_score, 2)])

    total_env_steps = 0
    best_dev_score = -1.0

    with ProcessPoolExecutor(max_workers=workers) as pool:
        seed_cursor = 2000 + BENCHMARK_TASKS.index(task_name) * 10000 + (50000 if resume else 0)
        if resume and final_npz.exists():
            best_sd = np.load(final_npz)
            obs_mean = best_sd["obs_mean"].astype(np.float32)
            obs_std = best_sd["obs_std"].astype(np.float32)
            with torch.no_grad():
                actor.enc.weight.copy_(torch.from_numpy(best_sd["enc_w"]))
                actor.enc.bias.copy_(torch.from_numpy(best_sd["enc_b"]))
                actor.ln.weight.copy_(torch.from_numpy(best_sd["ln_w"]))
                actor.ln.bias.copy_(torch.from_numpy(best_sd["ln_b"]))
                actor.gru.weight_ih_l0.copy_(torch.from_numpy(best_sd["gru_w_ih"]))
                actor.gru.bias_ih_l0.copy_(torch.from_numpy(best_sd["gru_b_ih"]))
                actor.gru.weight_hh_l0.copy_(torch.from_numpy(best_sd["gru_w_hh"]))
                actor.gru.bias_hh_l0.copy_(torch.from_numpy(best_sd["gru_b_hh"]))
                actor.head1.weight.copy_(torch.from_numpy(best_sd["head1_w"]))
                actor.head1.bias.copy_(torch.from_numpy(best_sd["head1_b"]))
                actor.head2.weight.copy_(torch.from_numpy(best_sd["head2_w"]))
                actor.head2.bias.copy_(torch.from_numpy(best_sd["head2_b"]))
                actor.log_std.fill_(-2.3)
            actor.export_npz(tmp_npz, obs_mean, obs_std)
            best_dev_score, r_succ, r_crash = evaluate_dev(task_name, tmp_npz, pool)
            total_env_steps = 600000
            print(
                f"[RESUME {task_name}] Loaded Dev: {best_dev_score:6.2f} | "
                f"Succ: {100*r_succ:5.1f}% | Crash: {100*r_crash:5.1f}%",
                flush=True,
            )
        else:
            # ---- Stage 0: Early untrained baseline ----
            actor.export_npz(tmp_npz, obs_mean, obs_std)
            verify_numpy_equivalence(actor, tmp_npz, task_name)
            early_dev, early_succ, early_crash = evaluate_dev(task_name, tmp_npz, pool)
            s100_early = record_progression_replay(task_name, "early", tmp_npz, replays_dir, seed=100)
            print(
                f"[Stage 0 - Early] Dev: {early_dev:6.2f} | Succ: {100*early_succ:5.1f}% | "
                f"Crash: {100*early_crash:5.1f}% | Seed100: {s100_early:5.1f}",
                flush=True,
            )
            log_row(0, early_dev, early_dev)

            # ---- Stage 1: Multi-round DAgger Behavioral Cloning ----
            dataset: list[tuple[np.ndarray, np.ndarray]] = []
            bc_opt = torch.optim.AdamW(actor.parameters(), lr=1.8e-3, weight_decay=1e-4)
            bc_sched = torch.optim.lr_scheduler.CosineAnnealingLR(bc_opt, T_max=dagger_rounds, eta_min=2.5e-4)
            teacher_probs = [1.0, 0.45, 0.20, 0.08, 0.02, 0.0][:dagger_rounds]
            mid_saved = False

            for r_idx in range(dagger_rounds):
                tp = teacher_probs[r_idx]
                n_ep = eps_per_round + (12 if r_idx == 0 else 0)
                wp = None if r_idx == 0 else str(tmp_npz)
                jobs = []
                for k in range(n_ep):
                    df_aug = (task_name == "visual_intercept" and (k % 5 == 0))
                    jobs.append((task_name, seed_cursor + k, wp, tp, df_aug))
                seed_cursor += n_ep

                res = list(pool.map(_collect_dagger_episode, jobs))
                ep_scores = []
                for feats, targs, sc, _ in res:
                    dataset.append((feats, targs))
                    total_env_steps += feats.shape[0]
                    ep_scores.append(sc)

                if len(dataset) > 200:
                    dataset = dataset[-200:]

                if r_idx == 0:
                    all_f = np.concatenate([x[0] for x in dataset], axis=0)
                    obs_mean = all_f.mean(axis=0).astype(np.float32)
                    obs_std = np.maximum(all_f.std(axis=0), 1e-2).astype(np.float32)

                epochs_r = 18 if r_idx == 0 else 12
                loss = train_bc_epochs(
                    actor, bc_opt, dataset, obs_mean, obs_std, device, epochs=epochs_r, batch_size=16, chunk_len=160
                )
                bc_sched.step()

                actor.export_npz(tmp_npz, obs_mean, obs_std)
                dev_sc, dev_succ, dev_crash = evaluate_dev(task_name, tmp_npz, pool)
                print(
                    f"[Stage 1 - DAgger R{r_idx+1}/{dagger_rounds}] tp={tp:.2f} | steps={total_env_steps:7d} | "
                    f"loss={loss:.5f} | Dev: {dev_sc:6.2f} | Succ: {100*dev_succ:5.1f}% | Crash: {100*dev_crash:5.1f}% | "
                    f"t={time.time()-t_start:.1f}s",
                    flush=True,
                )
                log_row(total_env_steps, float(np.mean(ep_scores)), dev_sc)

                if dev_sc > best_dev_score:
                    best_dev_score = dev_sc
                    actor.export_npz(final_npz, obs_mean, obs_std)

                if not mid_saved and r_idx == 0:
                    s100_mid = record_progression_replay(task_name, "mid", tmp_npz, replays_dir, seed=100)
                    print(f"  -> Saved MID progression replay (seed100={s100_mid:.1f})", flush=True)
                    mid_saved = True

            # Reload best BC checkpoint before PPO
            if final_npz.exists():
                best_sd = np.load(final_npz)
                with torch.no_grad():
                    actor.enc.weight.copy_(torch.from_numpy(best_sd["enc_w"]))
                    actor.enc.bias.copy_(torch.from_numpy(best_sd["enc_b"]))
                    actor.ln.weight.copy_(torch.from_numpy(best_sd["ln_w"]))
                    actor.ln.bias.copy_(torch.from_numpy(best_sd["ln_b"]))
                    actor.gru.weight_ih_l0.copy_(torch.from_numpy(best_sd["gru_w_ih"]))
                    actor.gru.bias_ih_l0.copy_(torch.from_numpy(best_sd["gru_b_ih"]))
                    actor.gru.weight_hh_l0.copy_(torch.from_numpy(best_sd["gru_w_hh"]))
                    actor.gru.bias_hh_l0.copy_(torch.from_numpy(best_sd["gru_b_hh"]))
                    actor.head1.weight.copy_(torch.from_numpy(best_sd["head1_w"]))
                    actor.head1.bias.copy_(torch.from_numpy(best_sd["head1_b"]))
                    actor.head2.weight.copy_(torch.from_numpy(best_sd["head2_w"]))
                    actor.head2.bias.copy_(torch.from_numpy(best_sd["head2_b"]))
                actor.export_npz(tmp_npz, obs_mean, obs_std)

        # ---- Stage 2: Recurrent PPO Fine-Tuning ----
        ref_actor = ActorGRU(in_dim=in_dim, hidden_dim=128).to(device)
        ref_actor.load_state_dict(actor.state_dict())
        for p in ref_actor.parameters():
            p.requires_grad_(False)

        actor_opt = torch.optim.Adam(actor.parameters(), lr=actor_lr)
        critic_opt = torch.optim.Adam(critic.parameters(), lr=5e-4)

        warmup_iters = 3
        for it in range(warmup_iters + ppo_iters):
            critic_only = it < warmup_iters
            log_std_np = actor.log_std.detach().cpu().numpy().clip(-3.2, -0.8)
            jobs = [(task_name, seed_cursor + k, str(tmp_npz), log_std_np) for k in range(ppo_eps_per_iter)]
            seed_cursor += ppo_eps_per_iter

            rollouts = list(pool.map(_collect_ppo_episode, jobs))
            iter_steps = sum(r["feats"].shape[0] for r in rollouts)
            total_env_steps += iter_steps
            mean_ret = float(np.mean([r["ep_ret"] for r in rollouts]))
            mean_sc = float(np.mean([r["score"] for r in rollouts]))

            pg_l, v_l = ppo_update(
                actor,
                critic,
                actor_opt,
                critic_opt,
                rollouts,
                device,
                critic_only=critic_only,
                ppo_epochs=4,
                clip_eps=0.15,
                ref_actor=ref_actor,
                kl_coef=kl_coef,
            )
            actor.export_npz(tmp_npz, obs_mean, obs_std)

            if critic_only:
                print(
                    f"[Stage 2 - Critic Warmup {it+1}/{warmup_iters}] steps={total_env_steps:7d} | "
                    f"v_loss={v_l:.3f} | train_sc={mean_sc:5.1f} | t={time.time()-t_start:.1f}s",
                    flush=True,
                )
            else:
                ppo_i = it - warmup_iters + 1
                do_eval = (ppo_i % 3 == 0) or (ppo_i == ppo_iters)
                if do_eval:
                    dev_sc, dev_succ, dev_crash = evaluate_dev(task_name, tmp_npz, pool)
                    improved = ""
                    if dev_sc > best_dev_score:
                        best_dev_score = dev_sc
                        actor.export_npz(final_npz, obs_mean, obs_std)
                        improved = " *NEW BEST*"
                    print(
                        f"[Stage 2 - PPO {ppo_i:2d}/{ppo_iters}] steps={total_env_steps:7d} | "
                        f"ret={mean_ret:6.2f} | train_sc={mean_sc:5.1f} | Dev: {dev_sc:6.2f} "
                        f"(Succ {100*dev_succ:5.1f}%, Crash {100*dev_crash:4.1f}%) | "
                        f"std={np.exp(log_std_np).mean():.3f} | t={time.time()-t_start:.1f}s{improved}",
                        flush=True,
                    )
                    log_row(total_env_steps, mean_ret, dev_sc)
                else:
                    print(
                        f"[Stage 2 - PPO {ppo_i:2d}/{ppo_iters}] steps={total_env_steps:7d} | "
                        f"ret={mean_ret:6.2f} | train_sc={mean_sc:5.1f} | pg={pg_l:+.4f} v={v_l:.3f} | "
                        f"t={time.time()-t_start:.1f}s",
                        flush=True,
                    )

        # Save final progression replay from best weights
        s100_final = record_progression_replay(task_name, "final", final_npz, replays_dir, seed=100)
        final_dev, final_succ, final_crash = evaluate_dev(task_name, final_npz, pool)
        print(
            f"[DONE {task_name}] BEST Dev: {final_dev:6.2f} | Succ: {100*final_succ:5.1f}% | "
            f"Crash: {100*final_crash:5.1f}% | Seed100: {s100_final:5.1f} | total_t={time.time()-t_start:.1f}s",
            flush=True,
        )
        if tmp_npz.exists():
            tmp_npz.unlink()
        return final_dev


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="+", choices=BENCHMARK_TASKS, default=list(BENCHMARK_TASKS))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--dagger-rounds", type=int, default=4)
    parser.add_argument("--eps-per-round", type=int, default=36)
    parser.add_argument("--ppo-iters", type=int, default=20)
    parser.add_argument("--ppo-eps", type=int, default=12)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--actor-lr", type=float, default=8e-5)
    parser.add_argument("--kl-coef", type=float, default=0.02)
    args = parser.parse_args()

    workers = min(4, max(1, args.workers))
    scores = {}
    for task in args.tasks:
        log_csv = _HERE / f"log_{task}.csv"
        if (not args.resume) and log_csv.exists():
            log_csv.unlink()
        scores[task] = train_task(
            task_name=task,
            workers=workers,
            dagger_rounds=args.dagger_rounds,
            eps_per_round=args.eps_per_round,
            ppo_iters=args.ppo_iters,
            ppo_eps_per_iter=args.ppo_eps,
            log_csv=log_csv,
            resume=args.resume,
            actor_lr=args.actor_lr,
            kl_coef=args.kl_coef,
        )
    print("\n=== SUMMARY ===")
    for k, v in scores.items():
        print(f"  {k:26s}: {v:6.2f}/100")
    print(f"  TOTAL: {sum(scores.values()):6.2f}/{100*len(scores)}")


if __name__ == "__main__":
    main()
