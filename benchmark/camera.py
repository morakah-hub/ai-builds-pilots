"""Simulated AWRAS 1.3 Nose Camera (Raspberry Pi Camera Module 3 + YOLO11n NCNN).

Models the real onboard vision pipeline:
- 66 deg HFOV x 51 deg VFOV pinhole projection mounted on body +x (nose)
- 12.5 Hz detection rate (1 frame every 4 control steps at 50 Hz)
- 120 ms end-to-end vision latency (6 control steps FIFO delay)
- Pixel centroid jitter, apparent size noise, and random missed detections
- Strict frustum clipping: outside FOV or beyond max_range => visible = 0.0
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class CameraConfig:
    hfov_deg: float = 66.0           # Sony IMX708 standard lens (AWRAS 1.3)
    vfov_deg: float = 51.0
    frame_period_steps: int = 4      # 50 Hz / 4 = 12.5 Hz (~13 fps on Pi 5 NCNN)
    delay_steps: int = 6             # 120 ms vision pipeline latency
    uv_noise_std: float = 0.015      # normalized image center jitter
    size_noise_rel: float = 0.06     # relative apparent radius noise
    dropout_prob: float = 0.05       # missed detection probability per frame
    min_range: float = 0.5           # m
    max_range: float = 220.0         # m
    max_age_s: float = 5.0           # clip age_since_seen for normalized obs


@dataclass(frozen=True, slots=True)
class CameraReading:
    visible: float      # 1.0 if detected in latest delayed frame, else 0.0
    u: float            # [-1, 1], + right of image center (0 if not visible)
    v: float            # [-1, 1], + above image center (0 if not visible)
    size: float         # [0, 1], apparent angular radius / (HFOV/2) (0 if not visible)
    age_s: float        # seconds since last valid detection

    def to_obs(self, max_age_s: float = 5.0) -> np.ndarray:
        return np.array(
            (self.visible, self.u, self.v, self.size, min(self.age_s, max_age_s) / max_age_s),
            dtype=np.float32,
        )


def _body_from_world_vec(quat: np.ndarray, vec_world: np.ndarray) -> tuple[float, float, float]:
    """Rotate a world ENU vector into body FLU frame using body->world quaternion."""
    w, x, y, z = float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])
    vx, vy, vz = float(vec_world[0]), float(vec_world[1]), float(vec_world[2])
    # Transpose of rotation_matrix(q)
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r10 = 2.0 * (x * y + w * z)
    r20 = 2.0 * (x * z - w * y)
    r01 = 2.0 * (x * y - w * z)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r21 = 2.0 * (y * z + w * x)
    r02 = 2.0 * (x * z + w * y)
    r12 = 2.0 * (y * z - w * x)
    r22 = 1.0 - 2.0 * (x * x + y * y)
    bx = r00 * vx + r10 * vy + r20 * vz
    by = r01 * vx + r11 * vy + r21 * vz
    bz = r02 * vx + r12 * vy + r22 * vz
    return bx, by, bz


class NoseCamera:
    """Stateful, deterministic simulated nose camera with framerate & latency."""

    OBS_DIM = 5

    def __init__(self, cfg: CameraConfig | None = None):
        self.cfg = cfg or CameraConfig()
        self._tan_h = math.tan(0.5 * math.radians(self.cfg.hfov_deg))
        self._tan_v = math.tan(0.5 * math.radians(self.cfg.vfov_deg))
        self._half_hfov = 0.5 * math.radians(self.cfg.hfov_deg)
        self._rng = np.random.default_rng(0)
        self._step = 0
        self._last_seen_t = -1e6
        self._held = CameraReading(0.0, 0.0, 0.0, 0.0, self.cfg.max_age_s)
        self._queue: deque[CameraReading] = deque(
            [self._held] * (self.cfg.delay_steps + 1),
            maxlen=self.cfg.delay_steps + 1,
        )

    def reset(
        self,
        rng: np.random.Generator,
        plane_pos: np.ndarray,
        plane_quat: np.ndarray,
        target_pos: np.ndarray,
        target_radius: float,
        t: float = 0.0,
    ) -> CameraReading:
        self._rng = rng
        self._step = 0
        self._last_seen_t = -1e6
        first = self._capture(plane_pos, plane_quat, target_pos, target_radius, t, allow_dropout=False)
        self._held = first
        self._queue = deque([first] * (self.cfg.delay_steps + 1), maxlen=self.cfg.delay_steps + 1)
        return self.reading

    def update(
        self,
        plane_pos: np.ndarray,
        plane_quat: np.ndarray,
        target_pos: np.ndarray,
        target_radius: float,
        t: float,
    ) -> CameraReading:
        """Advance one control step (50 Hz). Captures fresh frame every frame_period_steps."""
        self._step += 1
        if self._step % self.cfg.frame_period_steps == 0:
            self._held = self._capture(plane_pos, plane_quat, target_pos, target_radius, t, allow_dropout=True)
        else:
            # Hold latest frame detection between camera ticks, advancing age if not visible
            if self._held.visible < 0.5:
                age = min(self.cfg.max_age_s, max(0.0, t - self._last_seen_t))
                self._held = CameraReading(0.0, 0.0, 0.0, 0.0, age)
        self._queue.append(self._held)
        return self.reading

    @property
    def reading(self) -> CameraReading:
        return self._queue[0]

    def obs(self) -> np.ndarray:
        return self.reading.to_obs(self.cfg.max_age_s)

    def _capture(
        self,
        plane_pos: np.ndarray,
        plane_quat: np.ndarray,
        target_pos: np.ndarray,
        target_radius: float,
        t: float,
        allow_dropout: bool,
    ) -> CameraReading:
        c = self.cfg
        rel_w = np.asarray(target_pos, dtype=np.float64) - np.asarray(plane_pos, dtype=np.float64)
        bx, by, bz = _body_from_world_vec(plane_quat, rel_w)
        dist = math.sqrt(bx * bx + by * by + bz * bz)

        # Draw fixed randoms every capture so RNG stream stays well-behaved
        nu, nv, ns = self._rng.standard_normal(3)
        drop_u = float(self._rng.random())

        if bx <= c.min_range or dist > c.max_range:
            age = min(c.max_age_s, max(0.0, t - self._last_seen_t))
            return CameraReading(0.0, 0.0, 0.0, 0.0, age)

        # Body FLU: +y is LEFT, so +right on camera image is -by
        u = (-by / bx) / self._tan_h
        v = (bz / bx) / self._tan_v

        if abs(u) > 1.0 or abs(v) > 1.0 or (allow_dropout and drop_u < c.dropout_prob):
            age = min(c.max_age_s, max(0.0, t - self._last_seen_t))
            return CameraReading(0.0, 0.0, 0.0, 0.0, age)

        ang_rad = math.atan2(target_radius, max(dist, 0.25))
        size_raw = ang_rad / self._half_hfov
        u_noisy = float(np.clip(u + c.uv_noise_std * float(nu), -1.0, 1.0))
        v_noisy = float(np.clip(v + c.uv_noise_std * float(nv), -1.0, 1.0))
        size_noisy = float(np.clip(size_raw * (1.0 + c.size_noise_rel * float(ns)), 0.005, 1.0))
        self._last_seen_t = t
        return CameraReading(1.0, u_noisy, v_noisy, size_noisy, 0.0)
