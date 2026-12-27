"""Astra 6.3 V2. Direct recurrent policy. Only NumPy is required."""

from collections import deque
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
TASKS = ("catapult_cruise_wind", "visual_gate_slalom", "visual_intercept", "engine_out_belly_landing")


def angles(o):
    w, x, y, z = o[..., 9:13].T
    return (
        np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)),
        np.arcsin(np.clip(2 * (z * x - w * y), -1, 1)),
        np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)),
    )


def inputs(k, obs, first, past):
    """Same encoding for a batch of demonstrations and one live observation."""
    o = obs.T
    bank, pitch, yaw = angles(obs)
    x = [bank, pitch, o[13], o[14], o[15], o[5], first.T[19]]
    if k != 2:
        x.append(o[16])
    if k == 0:
        x.extend(o[22:26])
    if k in (1, 2):
        # Rotate image rays from the camera frame into a level frame.
        # 'past' is one frame of the fixed observation stack.
        w, a, b, c = past[..., 9:13].T
        u = -np.tan(np.deg2rad(33.0)) * o[23]
        v = np.tan(np.deg2rad(25.5)) * o[24]
        i, j, l = 2 * (b * v - c * u), 2 * (c - a * v), 2 * (a * u - b)
        rx = 1 + w * i + b * l - c * j
        ry = u + w * j + c * i - a * l
        rz = v + w * l + a * j - b * i
        az = np.arctan2(ry, rx)
        el = np.arctan2(rz, np.hypot(rx, ry))
        vis = o[22]
        x.extend([vis, o[23], o[24], np.sqrt(o[25]), np.sqrt(o[26]), vis * np.sin(az - yaw), vis * el])
        if k == 1:
            x.extend([o[6], o[7], o[18], o[27], o[28], o[29], o[30]])
        else:
            initial = angles(first)[2]
            x.extend(
                [
                    np.sin(yaw - initial),
                    np.cos(yaw - initial),
                    vis * np.sin(az - initial),
                    vis * np.cos(az - initial),
                    o[27],
                ]
            )
    if k == 3:
        x.extend(
            [
                o[2],
                np.arcsinh(o[2]),
                o[3],
                o[4],
                o[6],
                o[7],
                np.cos(yaw),
                np.sin(yaw),
                o[27],
                o[28],
                first.T[6],
                first.T[7],
                first.T[27],
                first.T[28],
            ]
        )
    return np.stack(x, axis=-1).astype(np.float32)


def read(path):
    with np.load(path, allow_pickle=False) as f:
        return {key: f[key] for key in f.files}


def linear(w, x):
    return np.einsum("ij,j->i", w, x, optimize=False)


def sigmoid(x):
    return 0.5 + 0.5 * np.tanh(0.5 * x)


class Policy:
    def __init__(self, k, weights):
        self.k, self.net = k, weights
        self.frames = deque(maxlen=5)

    def __call__(self, obs: np.ndarray, reset: bool = False) -> np.ndarray:
        w = self.net
        if reset or not self.frames:
            self.frames.clear()
            self.first = obs.copy()
            self.h = np.zeros(w["gru.weight_hh_l0"].shape[1], np.float32)
        self.frames.append(obs.copy())
        x = inputs(self.k, obs, self.first, self.frames[0])
        x = np.clip((x - w["mean"]) * w["scale"], -6, 6)
        z = np.tanh(linear(w["enc.weight"], x) + w["enc.bias"])
        ir, iz, ic = (linear(w["gru.weight_ih_l0"], z) + w["gru.bias_ih_l0"]).reshape(3, -1)
        hr, hz, hc = (linear(w["gru.weight_hh_l0"], self.h) + w["gru.bias_hh_l0"]).reshape(3, -1)
        r = sigmoid(ir + hr)
        gate = sigmoid(iz + hz)
        self.h = gate * self.h + (1 - gate) * np.tanh(ic + r * hc)
        y = np.concatenate((z, self.h))
        for layer in ("fc", "deep"):
            y = np.tanh(linear(w[layer + ".weight"], y) + w[layer + ".bias"])
        action = np.tanh(linear(w["out.weight"], y) + w["out.bias"])
        action[2] = 0.5 * (action[2] + 1.0)
        return action.astype(np.float32, copy=False)


class AgentSubmission:
    model_name = "Astra 6.3"

    def load_policy(self, task_name: str):
        k = TASKS.index(task_name)
        return Policy(k, read(ROOT / "weights" / (task_name + ".npz")))
