"""Pure NumPy End-to-End Neural Fighter Pilot for AWRAS-X Laser-Tag Dogfight.

Architecture:
  - Standard yaw- and translation-invariant sensor/coordinate preprocessing (35D -> 32D)
  - Linear(32 -> 128) + LayerNorm + SiLU
  - Recurrent GRUCell(128 -> 128) (tracks target angular rates, closing velocity,
    camera dropouts, and defensive threat history)
  - Residual MLP head: Linear(128 -> 128) + LayerNorm + SiLU + Residual -> Linear(128 -> 4)
  - Direct network output activations:
      roll     = tanh(out[0])     in [-1, 1]
      pitch    = tanh(out[1])     in [-1, 1]
      throttle = sigmoid(out[2])  in [0, 1]
      fire     = sigmoid(out[3])  in [0, 1]

Zero hand-coded flight guidance laws, zero PID controllers, zero firing heuristics,
zero post-network control clamps, zero PyTorch dependency at inference time.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

FEATURE_DIM = 32


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_safe = np.where(x >= 0.0, x, 0.0)
    z = np.exp(np.where(x >= 0.0, -x, x))
    return np.where(x >= 0.0, 1.0 / (1.0 + z), z / (1.0 + z))


def _silu(x: np.ndarray) -> np.ndarray:
    return x * _sigmoid(x)


def _layer_norm(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = float(x.mean())
    var = float(((x - mean) ** 2).mean())
    return (x - mean) / np.sqrt(var + eps) * weight + bias


def preprocess_obs(obs: np.ndarray) -> np.ndarray:
    """Standard yaw- and translation-invariant sensor/coordinate preprocessing (35D -> 32D)."""
    o = np.asarray(obs, dtype=np.float32).reshape(35)
    f = np.empty(FEATURE_DIM, dtype=np.float32)

    # Altitude features (world x, y dropped for translation invariance)
    alt = float(o[2])
    f[0] = (alt - 55.0) * 0.02
    f[1] = min(max(alt, 0.0), 40.0) * 0.025

    # Vertical speed & horizontal ground speed (yaw-invariant)
    f[2] = float(o[5]) * 0.04
    f[3] = float(np.hypot(o[3], o[4])) * 0.033333335

    # Body-frame velocity FLU (3)
    f[4] = float(o[6]) * 0.033333335
    f[5] = float(o[7]) * 0.033333335
    f[6] = float(o[8]) * 0.033333335

    # World-up vector in body FLU frame from quaternion (3, yaw-invariant, singularity-free)
    w, x, y, z = float(o[9]), float(o[10]), float(o[11]), float(o[12])
    f[7] = 2.0 * (x * z - w * y)
    f[8] = 2.0 * (y * z + w * x)
    f[9] = 1.0 - 2.0 * (x * x + y * y)

    # Body angular rates FLU (3)
    f[10] = float(o[13]) * 0.2
    f[11] = float(o[14]) * 0.2
    f[12] = float(o[15]) * 0.2

    # Airdata: airspeed, alpha, beta (3)
    f[13] = (float(o[16]) - 25.0) * 0.06666667
    f[14] = float(o[17]) * 2.5
    f[15] = float(o[18]) * 2.5

    # Control surface & motor state (3)
    f[16] = float(o[19]) * 2.0
    f[17] = float(o[20]) * 2.0
    f[18] = float(o[21])

    # Nose camera (5): [vis, u, v, size, age_norm]
    f[19:24] = o[22:27]

    # Tactical RWR, range, blaster, HP, threat (8)
    f[24:32] = o[27:35]
    return f


class PureNumpyGRUPilot:
    """Fast pure-NumPy recurrent neural network fighter pilot (< 0.1 ms/step on CPU)."""

    def __init__(self, weights_path: Path) -> None:
        data = np.load(weights_path)
        self.enc_w = np.ascontiguousarray(data["enc_w"], dtype=np.float32)
        self.enc_b = np.ascontiguousarray(data["enc_b"], dtype=np.float32)
        self.enc_ln_w = np.ascontiguousarray(data["enc_ln_w"], dtype=np.float32)
        self.enc_ln_b = np.ascontiguousarray(data["enc_ln_b"], dtype=np.float32)

        self.gru_w_ih = np.ascontiguousarray(data["gru_w_ih"], dtype=np.float32)
        self.gru_b_ih = np.ascontiguousarray(data["gru_b_ih"], dtype=np.float32)
        self.gru_w_hh = np.ascontiguousarray(data["gru_w_hh"], dtype=np.float32)
        self.gru_b_hh = np.ascontiguousarray(data["gru_b_hh"], dtype=np.float32)

        self.head_w = np.ascontiguousarray(data["head_w"], dtype=np.float32)
        self.head_b = np.ascontiguousarray(data["head_b"], dtype=np.float32)
        self.head_ln_w = np.ascontiguousarray(data["head_ln_w"], dtype=np.float32)
        self.head_ln_b = np.ascontiguousarray(data["head_ln_b"], dtype=np.float32)

        self.out_w = np.ascontiguousarray(data["out_w"], dtype=np.float32)
        self.out_b = np.ascontiguousarray(data["out_b"], dtype=np.float32)

        self.hidden_dim = int(self.gru_b_ih.shape[0] // 3)
        self.h = np.zeros(self.hidden_dim, dtype=np.float32)

    def __call__(self, obs: np.ndarray, reset: bool = False) -> np.ndarray:
        if reset:
            self.h.fill(0.0)

        x = preprocess_obs(obs)

        # Input encoder
        z = self.enc_w @ x + self.enc_b
        z = _silu(_layer_norm(z, self.enc_ln_w, self.enc_ln_b))

        # GRUCell (PyTorch gate order: reset, update, new)
        H = self.hidden_dim
        gi = self.gru_w_ih @ z + self.gru_b_ih
        gh = self.gru_w_hh @ self.h + self.gru_b_hh

        r = _sigmoid(gi[:H] + gh[:H])
        u = _sigmoid(gi[H : 2 * H] + gh[H : 2 * H])
        n = np.tanh(gi[2 * H :] + r * gh[2 * H :])
        self.h = n + u * (self.h - n)

        # Residual MLP head
        hd = self.head_w @ self.h + self.head_b
        hd = _silu(_layer_norm(hd, self.head_ln_w, self.head_ln_b)) + self.h

        # Direct network action logits -> bounded activations
        raw = self.out_w @ hd + self.out_b
        roll = float(np.tanh(raw[0]))
        pitch = float(np.tanh(raw[1]))
        throttle = float(_sigmoid(raw[2:3])[0])
        fire = float(_sigmoid(raw[3:4])[0])
        return np.array((roll, pitch, throttle, fire), dtype=np.float32)


class FighterSubmission:
    model_name = "Gemini Neon"

    def load_policy(self):
        weights_path = Path(__file__).resolve().parent / "weights" / "fighter.npz"
        return PureNumpyGRUPilot(weights_path)
