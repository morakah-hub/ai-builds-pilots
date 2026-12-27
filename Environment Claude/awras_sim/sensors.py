"""Realistic measurements for agents: noise, bias, delay and slow GPS.

``Sensors.view`` has the same attribute names as ``AwrasSim`` for everything a
flight computer could know, so the env and tasks can read either one.
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np

from .params import SensorParams
from .physics import AwrasSim, rotation_matrix


class Measurement:
    """One snapshot of what the aircraft believes about itself."""

    __slots__ = ("t", "pos", "vel", "vel_body", "quat", "omega", "airspeed", "alpha", "beta",
                 "elevons", "throttle_actual")


def _small_rotation(q: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Rotate quaternion ``q`` by the small body-axis angles ``r`` (rad)."""
    w, x, y, z = q
    a, b, c = 0.5 * r
    out = np.array((w - x * a - y * b - z * c, x + w * a + y * c - z * b, y + w * b + z * a - x * c, z + w * c + x * b - y * a))
    return out / math.sqrt(out.dot(out))


class Sensors:
    def __init__(self, cfg: SensorParams):
        self.cfg = cfg

    def reset(self, sim: AwrasSim, rng: np.random.Generator) -> None:
        c = self.cfg
        self._rng, self._step = rng, 0
        self._attitude_bias = c.attitude_bias * rng.standard_normal(3)
        self._gyro_bias = c.gyro_bias * rng.standard_normal(3)
        self._airspeed_gain = 1.0 + c.airspeed_scale * float(rng.standard_normal())
        self._drift = np.array((c.gps_drift, c.gps_drift, c.baro_drift)) * rng.standard_normal(3)
        first = self._measure(sim)
        self._queue: deque[Measurement] = deque([first] * (c.delay_steps + 1), maxlen=c.delay_steps + 1)

    def update(self, sim: AwrasSim) -> None:
        """Call once per control step."""
        self._step += 1
        self._queue.append(self._measure(sim))

    @property
    def view(self) -> Measurement:
        """The newest measurement that has made it through the delay."""
        return self._queue[0]

    def _measure(self, sim: AwrasSim) -> Measurement:
        c, n = self.cfg, self._rng.standard_normal(16)          # fixed count keeps runs reproducible
        m = Measurement()
        m.t = sim.t
        # Slow wander, 20 s time constant at 50 Hz
        self._drift = 0.999 * self._drift + 0.0447 * np.array((c.gps_drift, c.gps_drift, c.baro_drift)) * n[0:3]
        m.quat = _small_rotation(sim.quat, self._attitude_bias + c.attitude_noise * n[3:6])
        m.omega = sim.omega + self._gyro_bias + c.gyro_noise * n[6:9]

        if c.gps and self._step % c.gps_period_steps == 0:
            self._gps = (sim.pos[:2] + self._drift[:2], sim.vel[:2] + c.gps_velocity * n[9:11])
        xy, v_xy = self._gps if c.gps else (np.zeros(2), np.zeros(2))
        m.pos = np.array((xy[0], xy[1], sim.pos[2] + self._drift[2] + c.baro_noise * n[11]))
        m.vel = np.array((v_xy[0], v_xy[1], sim.vel[2] + c.climb_noise * n[12]))

        # No wind vanes on board: flow angles come from ground velocity, so wind fools them
        body = rotation_matrix(m.quat).T @ m.vel if c.gps else np.zeros(3)
        m.vel_body = tuple(body.tolist())
        speed = math.sqrt(float(body.dot(body)))
        m.alpha = math.atan2(-body[2], body[0]) if speed > 3.0 else 0.0
        m.beta = math.asin(max(-1.0, min(1.0, -body[1] / speed))) if speed > 3.0 else 0.0
        m.airspeed = max(0.0, sim.airspeed * self._airspeed_gain + c.airspeed_noise * float(n[13])) if c.airspeed else 0.0

        # Hobby servos and ESCs report nothing back, so these are the commands
        eL, eR, tL, tR = sim.command
        m.elevons = np.array((eL, eR))
        m.throttle_actual = 0.5 * (tL + tR)
        return m
