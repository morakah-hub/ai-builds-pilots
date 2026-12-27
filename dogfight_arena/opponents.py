"""Built-in progressive sparring opponents for AWRAS-X Laser-Tag Dogfight training."""
from __future__ import annotations

import math
from typing import Callable

import numpy as np

from .airframe import _wrap_pi


def _euler_from_obs(obs: np.ndarray) -> tuple[float, float, float]:
    w, x, y, z = float(obs[9]), float(obs[10]), float(obs[11]), float(obs[12])
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = -math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x))))
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return roll, pitch, yaw


class ScriptedFighter:
    """Configurable sparring opponent using ONLY the exact same 35-dim obs as neural pilots."""

    def __init__(self, level: str = "ace") -> None:
        self.level = level
        self._step = 0
        self._evade_sign = 1.0

    def __call__(self, obs: np.ndarray, reset: bool = False) -> np.ndarray:
        if reset:
            self._step = 0
            self._evade_sign = 1.0
        self._step += 1

        roll, pitch, yaw = _euler_from_obs(obs)
        wx, wy, wz = float(obs[13]), float(obs[14]), float(obs[15])
        alt = float(obs[2])
        spd = max(float(obs[16]), 10.0)
        vis, u, v, sz, age = float(obs[22]), float(obs[23]), float(obs[24]), float(obs[25]), float(obs[26])
        sb, cb = float(obs[27]), float(obs[28])
        alt_band = float(obs[29])
        dist_n = float(obs[30])
        heat = float(obs[31])
        ready = float(obs[32])
        threat = float(obs[34])

        # Level 0: gentle weaving target drone (never shoots — ideal for early aim/trigger curriculum)
        if self.level == "drone":
            want_bank = 0.45 * math.sin(self._step * 0.015)
            want_pitch = np.clip((55.0 - alt) * 0.03, -0.25, 0.25)
            roll_cmd = np.clip(1.6 * (want_bank - roll) - 0.18 * wx, -0.6, 0.6)
            pitch_cmd = np.clip(2.2 * (want_pitch - pitch) + 0.25 * wy, -0.5, 0.5)
            thr = np.clip(0.55 + 0.04 * (22.0 - spd), 0.35, 0.85)
            return np.array((roll_cmd, pitch_cmd, thr, 0.0), dtype=np.float32)

        # Level 1 (rookie) & Level 2 (ace): pursuit + defensive break + disciplined shooting
        agg = 0.65 if self.level == "rookie" else 1.0
        fire = 0.0

        # Hard floor & arena safety override
        if alt < 18.0:
            want_bank = 0.0
            want_pitch = 0.42
            thr = 1.0
        elif alt > 135.0:
            want_bank = 0.0
            want_pitch = -0.35
            thr = 0.55
        elif self.level == "ace" and threat > 0.5 and vis < 0.5:
            # Defensive high-G break turn when opponent is on our tail!
            if self._step % 75 == 0:
                self._evade_sign *= -1.0
            want_bank = self._evade_sign * 1.18
            want_pitch = 0.28
            thr = 0.95
        elif vis > 0.5:
            # Visual pursuit + lead firing
            want_bank = np.clip(u * 2.2 * agg, -1.2, 1.2)
            want_pitch = np.clip(pitch + v * 0.55 * agg, -0.55, 0.65)
            thr = np.clip(0.85 + 0.25 * (dist_n - 0.35), 0.55, 1.0)
            # Disciplined trigger: fire only when target is near crosshair & in range & not overheating
            aim_err = math.hypot(u, v)
            thresh = 0.30 if self.level == "rookie" else 0.22
            if ready > 0.5 and heat < 0.82 and aim_err < thresh and dist_n < 0.85:
                fire = 1.0
        else:
            # Turn toward coarse RWR sector bearing to re-acquire
            bearing = math.atan2(sb, cb)  # + left (CCW)
            want_bank = np.clip(-bearing * 1.6 * agg, -1.15, 1.15)
            want_pitch = np.clip(0.18 * alt_band + (52.0 - alt) * 0.015, -0.35, 0.40)
            thr = 0.88

        # Coordinated bank-to-pitch pull
        pull = 0.32 * (1.0 - math.cos(min(1.2, abs(roll))))
        roll_cmd = np.clip(1.8 * (want_bank - roll) - 0.16 * wx, -1.0, 1.0)
        pitch_cmd = np.clip(2.4 * (want_pitch - pitch) + 0.22 * wy + pull, -1.0, 1.0)
        if spd < 14.5:
            pitch_cmd = min(pitch_cmd, 0.0)
            thr = 1.0
        return np.array((roll_cmd, pitch_cmd, thr, fire), dtype=np.float32)


def make_opponent(level: str = "ace") -> Callable[[np.ndarray, bool], np.ndarray]:
    if level not in ("drone", "rookie", "ace"):
        raise ValueError(f"Unknown opponent level {level!r}; choose 'drone', 'rookie', or 'ace'")
    return ScriptedFighter(level)
