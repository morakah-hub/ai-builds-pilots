"""PyTorch Asymmetric Actor-Critic GRU architecture for AWRAS-X Dogfight training.

Actor matches PureNumpyGRUPilot in fighter_submission.py identically so exported
weights in weights/fighter.npz produce bitwise-equivalent (~1e-6) actions.
Critic (training-only) receives both actor features and privileged arena state.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Bernoulli, Normal

from fighter_submission import FEATURE_DIM, PureNumpyGRUPilot, preprocess_obs

PRIV_DIM = 22


def preprocess_obs_batch(obs_batch: np.ndarray) -> np.ndarray:
    """Vectorized 35D -> 32D preprocessing matching preprocess_obs exactly."""
    o = np.asarray(obs_batch, dtype=np.float32)
    single = o.ndim == 1
    if single:
        o = o[None, :]
    n = o.shape[0]
    f = np.empty((n, FEATURE_DIM), dtype=np.float32)

    alt = o[:, 2]
    f[:, 0] = (alt - 55.0) * 0.02
    f[:, 1] = np.clip(alt, 0.0, 40.0) * 0.025

    f[:, 2] = o[:, 5] * 0.04
    f[:, 3] = np.hypot(o[:, 3], o[:, 4]) * 0.033333335

    f[:, 4:7] = o[:, 6:9] * 0.033333335

    w, x, y, z = o[:, 9], o[:, 10], o[:, 11], o[:, 12]
    f[:, 7] = 2.0 * (x * z - w * y)
    f[:, 8] = 2.0 * (y * z + w * x)
    f[:, 9] = 1.0 - 2.0 * (x * x + y * y)

    f[:, 10:13] = o[:, 13:16] * 0.2
    f[:, 13] = (o[:, 16] - 25.0) * 0.06666667
    f[:, 14:16] = o[:, 17:19] * 2.5
    f[:, 16:18] = o[:, 19:21] * 2.0
    f[:, 18] = o[:, 21]

    f[:, 19:24] = o[:, 22:27]
    f[:, 24:32] = o[:, 27:35]
    return f[0] if single else f


def _ortho_init(layer: nn.Linear, gain: float = 1.0) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.constant_(layer.bias, 0.0)
    return layer


class DogfightActorCritic(nn.Module):
    """Recurrent GRU Actor (exported to NumPy) + Privileged Asymmetric Critic."""

    def __init__(self, hidden_dim: int = 128) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim

        # Actor (exported to fighter.npz)
        self.enc = _ortho_init(nn.Linear(FEATURE_DIM, hidden_dim), gain=np.sqrt(2.0))
        self.enc_ln = nn.LayerNorm(hidden_dim)
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=False)
        for name, param in self.gru.named_parameters():
            if "weight_ih" in name:
                nn.init.orthogonal_(param)
            elif "weight_hh" in name:
                nn.init.orthogonal_(param)
            elif "bias" in name:
                nn.init.constant_(param, 0.0)
        self.head = _ortho_init(nn.Linear(hidden_dim, hidden_dim), gain=np.sqrt(2.0))
        self.head_ln = nn.LayerNorm(hidden_dim)
        self.out = _ortho_init(nn.Linear(hidden_dim, 4), gain=0.05)

        # Learned exploration log-std for continuous controls [roll, pitch, thr]
        self.log_std = nn.Parameter(torch.tensor([-0.6, -0.6, -0.7], dtype=torch.float32))

        # Privileged Asymmetric Critic (training only; not exported)
        self.critic_net = nn.Sequential(
            _ortho_init(nn.Linear(FEATURE_DIM + PRIV_DIM + hidden_dim, 256), gain=np.sqrt(2.0)),
            nn.LayerNorm(256),
            nn.SiLU(),
            _ortho_init(nn.Linear(256, 256), gain=np.sqrt(2.0)),
            nn.LayerNorm(256),
            nn.SiLU(),
            _ortho_init(nn.Linear(256, 1), gain=1.0),
        )

    def actor_step(self, feat: torch.Tensor, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Single-step actor forward. feat: [B, 32], h: [1, B, H] -> raw: [B, 4], h_next: [1, B, H]."""
        z = F.silu(self.enc_ln(self.enc(feat)))
        out_seq, h_next = self.gru(z.unsqueeze(0), h)
        h_vec = out_seq.squeeze(0)
        hd = F.silu(self.head_ln(self.head(h_vec))) + h_vec
        raw = self.out(hd)
        return raw, h_next

    def actor_seq(
        self,
        feat_seq: torch.Tensor,
        h0: torch.Tensor,
        dones_seq: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sequence actor forward with episode-boundary hidden state resets.

        feat_seq: [T, B, 32], h0: [1, B, H], dones_seq: [T, B] (1.0 if step t starts a new episode).
        Returns raw_seq: [T, B, 4], h_seq: [T, B, H].
        """
        T, B, _ = feat_seq.shape
        z_seq = F.silu(self.enc_ln(self.enc(feat_seq)))
        h = h0
        h_list = []
        for t in range(T):
            mask = (1.0 - dones_seq[t]).view(1, B, 1)
            h = h * mask
            out_t, h = self.gru(z_seq[t : t + 1], h)
            h_list.append(out_t.squeeze(0))
        h_seq = torch.stack(h_list, dim=0)
        hd_seq = F.silu(self.head_ln(self.head(h_seq))) + h_seq
        raw_seq = self.out(hd_seq)
        return raw_seq, h_seq

    def critic_forward(self, feat: torch.Tensor, priv: torch.Tensor, h_vec: torch.Tensor) -> torch.Tensor:
        inp = torch.cat([feat, priv, h_vec.detach()], dim=-1)
        return self.critic_net(inp).squeeze(-1)

    @torch.no_grad()
    def act(
        self,
        feat: torch.Tensor,
        priv: torch.Tensor,
        h: torch.Tensor,
        deterministic: bool = False,
    ):
        raw, h_next = self.actor_step(feat, h)
        val = self.critic_forward(feat, priv, h_next.squeeze(0))
        mu = raw[:, :3]
        fire_logit = raw[:, 3]
        std = self.log_std.clamp(-2.5, 0.3).exp().expand_as(mu)

        if deterministic:
            u_ctrl = mu
            fire_sample = (fire_logit > 0.0).float()
            logp = torch.zeros(feat.shape[0], device=feat.device)
        else:
            dist_c = Normal(mu, std)
            dist_f = Bernoulli(logits=fire_logit)
            u_ctrl = dist_c.sample()
            fire_sample = dist_f.sample()
            logp = dist_c.log_prob(u_ctrl).sum(dim=-1) + dist_f.log_prob(fire_sample)

        env_act = torch.stack(
            [
                torch.tanh(u_ctrl[:, 0]),
                torch.tanh(u_ctrl[:, 1]),
                torch.sigmoid(u_ctrl[:, 2]),
                fire_sample,
            ],
            dim=-1,
        )
        return env_act, u_ctrl, fire_sample, logp, val, h_next

    def evaluate_seq(
        self,
        feat_seq: torch.Tensor,
        priv_seq: torch.Tensor,
        h0: torch.Tensor,
        dones_seq: torch.Tensor,
        u_ctrl_seq: torch.Tensor,
        fire_seq: torch.Tensor,
    ):
        raw_seq, h_seq = self.actor_seq(feat_seq, h0, dones_seq)
        val_seq = self.critic_forward(feat_seq, priv_seq, h_seq)

        mu = raw_seq[..., :3]
        fire_logit = raw_seq[..., 3]
        std = self.log_std.clamp(-2.5, 0.3).exp().view(1, 1, 3).expand_as(mu)

        dist_c = Normal(mu, std)
        dist_f = Bernoulli(logits=fire_logit)

        logp = dist_c.log_prob(u_ctrl_seq).sum(dim=-1) + dist_f.log_prob(fire_seq)
        ent_c = dist_c.entropy().sum(dim=-1)
        ent_f = dist_f.entropy()
        return logp, ent_c, ent_f, val_seq, raw_seq

    def export_npz(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in self.state_dict().items()}
        np.savez(
            path,
            enc_w=sd["enc.weight"],
            enc_b=sd["enc.bias"],
            enc_ln_w=sd["enc_ln.weight"],
            enc_ln_b=sd["enc_ln.bias"],
            gru_w_ih=sd["gru.weight_ih_l0"],
            gru_b_ih=sd["gru.bias_ih_l0"],
            gru_w_hh=sd["gru.weight_hh_l0"],
            gru_b_hh=sd["gru.bias_hh_l0"],
            head_w=sd["head.weight"],
            head_b=sd["head.bias"],
            head_ln_w=sd["head_ln.weight"],
            head_ln_b=sd["head_ln.bias"],
            out_w=sd["out.weight"],
            out_b=sd["out.bias"],
        )


def verify_export_parity(model: DogfightActorCritic, npz_path: Path) -> float:
    """Verify PureNumpyGRUPilot matches PyTorch actor to < 1e-5 over a random sequence."""
    model.eval()
    device = next(model.parameters()).device
    pilot = PureNumpyGRUPilot(npz_path)
    rng = np.random.default_rng(42)
    h = torch.zeros(1, 1, model.hidden_dim, device=device)
    max_diff = 0.0
    for step in range(25):
        obs = rng.standard_normal(35).astype(np.float32)
        obs[9:13] /= np.linalg.norm(obs[9:13]) + 1e-8
        act_np = pilot(obs, reset=(step == 0))
        with torch.no_grad():
            feat = torch.from_numpy(preprocess_obs(obs)).unsqueeze(0).to(device)
            raw, h = model.actor_step(feat, h)
            act_pt = np.array(
                [
                    float(torch.tanh(raw[0, 0])),
                    float(torch.tanh(raw[0, 1])),
                    float(torch.sigmoid(raw[0, 2])),
                    float(torch.sigmoid(raw[0, 3])),
                ],
                dtype=np.float32,
            )
        max_diff = max(max_diff, float(np.max(np.abs(act_np - act_pt))))
    return max_diff
