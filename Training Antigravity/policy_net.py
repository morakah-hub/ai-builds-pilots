"""Pure NumPy Recurrent GRU Flight-Control Policy & Observation Feature Extractor.

Zero external dependencies beyond NumPy for fast (<0.15 ms/step) local laptop inference.
Used identically during GPU training (via PyTorch mirror) and evaluation (via submission.py).
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

# NoseCamera geometry constants (matches benchmark/camera.py)
_TAN_H = math.tan(0.5 * math.radians(66.0))
_TAN_V = math.tan(0.5 * math.radians(51.0))


def _euler_and_rot(q: np.ndarray) -> tuple[float, float, float, np.ndarray]:
    """Body->world quaternion (w,x,y,z) -> (roll, pitch, yaw, R_body_to_world)."""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-8:
        w, x, y, z = 1.0, 0.0, 0.0, 0.0
    else:
        w, x, y, z = w / n, x / n, y / n, z / n
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r01 = 2.0 * (x * y - w * z)
    r02 = 2.0 * (x * z + w * y)
    r10 = 2.0 * (x * y + w * z)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r12 = 2.0 * (y * z - w * x)
    r20 = 2.0 * (x * z - w * y)
    r21 = 2.0 * (y * z + w * x)
    r22 = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(r21, r22)
    pitch = -math.asin(max(-1.0, min(1.0, -r20)))
    yaw = math.atan2(r10, r00)
    R = np.array(((r00, r01, r02), (r10, r11, r12), (r20, r21, r22)), dtype=np.float64)
    return roll, pitch, yaw, R


def _wrap_pi(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _deroll_camera(R: np.ndarray, yaw: float, u: float, v: float) -> tuple[float, float, float]:
    """Rotate body-frame NoseCamera (u, v) into horizon-leveled frame.

    Returns (az_right_rel, el_world, world_az):
      az_right_rel > 0: target is RIGHT of current heading
      el_world > 0: target is ABOVE horizon (inertial elevation)
      world_az: inertial azimuth CCW from East (for true inertial LOS rate!)
    """
    # Body FLU ray: +x forward, +y left (-u * tan_h), +z up (+v * tan_v)
    bx, by, bz = 1.0, -u * _TAN_H, v * _TAN_V
    inv_n = 1.0 / math.sqrt(bx * bx + by * by + bz * bz)
    bx *= inv_n
    by *= inv_n
    bz *= inv_n
    # World ENU ray
    wx = R[0, 0] * bx + R[0, 1] * by + R[0, 2] * bz
    wy = R[1, 0] * bx + R[1, 1] * by + R[1, 2] * bz
    wz = R[2, 0] * bx + R[2, 1] * by + R[2, 2] * bz
    horiz = math.hypot(wx, wy)
    el = math.atan2(wz, max(horiz, 1e-6))
    world_az = math.atan2(wy, wx)
    # Positive az_right = target is clockwise (right) from current yaw (CCW from East)
    az_right = -_wrap_pi(world_az - yaw)
    return az_right, el, world_az


class ObsFeatureExtractor:
    """Stateful observation preprocessor (coordinate transforms & camera memory only).

    Strictly uses ONLY the raw observation vector from AwrasEnv.
    """

    def __init__(self, task_name: str) -> None:
        self.task_name = task_name
        self.reset()

    def reset(self) -> None:
        self.last_az = 0.0
        self.last_el = 0.0
        self.last_size = 0.0
        self.prev_vis_az = 0.0
        self.prev_world_az = 0.0
        self.prev_vis_el = 0.0
        self.prev_vis_u = 0.0
        self.prev_vis_v = 0.0
        self.los_rate_az = 0.0
        self.los_rate_el = 0.0
        self.has_seen = 0.0
        self.steps_since_frame = 0
        self.prev_prog = 0.0
        self.step_count = 0
        self._R_hist: list[np.ndarray] = []

    @staticmethod
    def feature_dim(task_name: str) -> int:
        if task_name == "catapult_cruise_wind":
            return 34
        if task_name == "visual_gate_slalom":
            return 45
        if task_name == "visual_intercept":
            return 33
        if task_name == "engine_out_belly_landing":
            return 46
        raise ValueError(f"Unknown task: {task_name}")

    def __call__(self, raw_obs: np.ndarray) -> np.ndarray:
        obs = np.asarray(raw_obs, dtype=np.float64)
        self.step_count += 1

        roll, pitch, yaw, R = _euler_and_rot(obs[9:13])
        self._R_hist.append(R)
        if len(self._R_hist) > 5:
            self._R_hist.pop(0)
        # Camera is delayed 6 steps vs IMU 2 steps -> use 4-step-older R for exact timestamp alignment!
        R_cam = self._R_hist[0]
        wx, wy, wz = float(obs[13]), float(obs[14]), float(obs[15])
        z = float(obs[2])
        vz = float(obs[5])
        eL, eR, thr = float(obs[19]), float(obs[20]), float(obs[21])

        # Core IMU + Baro + Control-echo features (16 dims, valid on ALL tasks including as_built!)
        base_imu = [
            math.sin(roll), math.cos(roll), roll / 1.5,
            math.sin(pitch), math.cos(pitch), pitch / 1.0,
            wx / 3.0, wy / 3.0, wz / 3.0,
            z / 50.0, vz / 10.0,
            eL / 0.45, eR / 0.45, thr,
            (eL - eR) / 0.5, (eL + eR) / 0.9,
        ]

        if self.task_name == "visual_intercept":
            # as_built sensors: NO GPS, NO airspeed!
            vis, u, v, size, age = (float(obs[22]), float(obs[23]), float(obs[24]), float(obs[25]), float(obs[26]))
            agl_margin = float(obs[27])
            rem_frac = float(obs[28])

            az_c, el_c = 0.0, 0.0
            if vis > 0.5:
                az_c, el_c, w_az = _deroll_camera(R_cam, yaw, u, v)
                # True INERTIAL LOS rate (independent of aircraft turn rate!)
                if self.has_seen > 0.5 and (abs(u - self.prev_vis_u) > 1e-6 or abs(v - self.prev_vis_v) > 1e-6):
                    dt_f = max(0.08, self.steps_since_frame * 0.02)
                    raw_raz = float(np.clip(-_wrap_pi(w_az - self.prev_world_az) / dt_f, -2.0, 2.0))
                    raw_rel = float(np.clip((el_c - self.prev_vis_el) / dt_f, -2.0, 2.0))
                    self.los_rate_az = 0.5 * self.los_rate_az + 0.5 * raw_raz
                    self.los_rate_el = 0.5 * self.los_rate_el + 0.5 * raw_rel
                    self.prev_world_az = w_az
                    self.prev_vis_el = el_c
                    self.prev_vis_u = u
                    self.prev_vis_v = v
                    self.steps_since_frame = 0
                elif self.has_seen < 0.5:
                    self.prev_world_az, self.prev_vis_el = w_az, el_c
                    self.prev_vis_u, self.prev_vis_v = u, v
                    self.steps_since_frame = 0
                self.last_az, self.last_el, self.last_size = az_c, el_c, size
                self.has_seen = 1.0
            else:
                self.los_rate_az *= 0.95
                self.los_rate_el *= 0.95
            self.steps_since_frame += 1

            agl_low = max(0.0, min(1.0, (14.0 - z) / 10.0))
            feats = base_imu + [
                vis, u, v, size, age,
                agl_margin, rem_frac,
                az_c, el_c,
                self.last_az, self.last_el, self.last_size,
                self.los_rate_az, self.los_rate_el,
                self.has_seen, agl_low,
                min(1.0, self.step_count / 1250.0),
            ]
            return np.asarray(feats, dtype=np.float32)

        # Tasks 1, 2, 4 have GPS + Airspeed!
        vx, vy = float(obs[3]), float(obs[4])
        vb_x, vb_y, vb_z = float(obs[6]), float(obs[7]), float(obs[8])
        airspeed = float(obs[16])
        alpha = float(obs[17])
        beta = float(obs[18])
        gspd = math.hypot(vx, vy)
        track = math.atan2(vy, vx) if gspd > 1.0 else yaw
        drift_ang = _wrap_pi(track - yaw)

        air_gps = [
            airspeed / 20.0, (airspeed - 16.0) / 10.0,
            alpha / 0.3, beta / 0.3,
            vb_x / 20.0, vb_y / 10.0, vb_z / 10.0,
            gspd / 20.0,
            math.sin(drift_ang), math.cos(drift_ang),
        ]

        if self.task_name == "catapult_cruise_wind":
            alt_err, sin_h, cos_h, spd_err, t_alt_n, t_spd_n = [float(x) for x in obs[22:28]]
            hdg_err = math.atan2(sin_h, cos_h)
            feats = base_imu + air_gps + [
                alt_err, sin_h, cos_h, hdg_err / math.pi,
                spd_err, t_alt_n, t_spd_n,
                min(1.0, self.step_count / 1500.0),
            ]
            return np.asarray(feats, dtype=np.float32)

        if self.task_name == "visual_gate_slalom":
            vis, u, v, size, age = (float(obs[22]), float(obs[23]), float(obs[24]), float(obs[25]), float(obs[26]))
            sin_cb, cos_cb, alt_band, prog = (float(obs[27]), float(obs[28]), float(obs[29]), float(obs[30]))
            if prog > self.prev_prog + 0.05:
                # Just switched to next gate: clear old gate camera memory
                self.last_az = 0.0
                self.last_el = 0.0
                self.last_size = 0.0
                self.has_seen = 0.0
                self.los_rate_az = 0.0
                self.los_rate_el = 0.0
                self.prev_prog = prog

            az_c, el_c = 0.0, 0.0
            if vis > 0.5:
                az_c, el_c, _ = _deroll_camera(R, yaw, u, v)
                if self.has_seen > 0.5 and (abs(u - self.prev_vis_u) > 1e-6 or abs(v - self.prev_vis_v) > 1e-6):
                    dt_f = max(0.08, self.steps_since_frame * 0.02)
                    self.los_rate_az = 0.5 * self.los_rate_az + 0.5 * float(np.clip((az_c - self.prev_vis_az) / dt_f, -2.0, 2.0))
                    self.los_rate_el = 0.5 * self.los_rate_el + 0.5 * float(np.clip((el_c - self.prev_vis_el) / dt_f, -2.0, 2.0))
                    self.prev_vis_az, self.prev_vis_el = az_c, el_c
                    self.prev_vis_u, self.prev_vis_v = u, v
                    self.steps_since_frame = 0
                elif self.has_seen < 0.5:
                    self.prev_vis_az, self.prev_vis_el = az_c, el_c
                    self.prev_vis_u, self.prev_vis_v = u, v
                    self.steps_since_frame = 0
                self.last_az, self.last_el, self.last_size = az_c, el_c, size
                self.has_seen = 1.0
            else:
                self.los_rate_az *= 0.92
                self.los_rate_el *= 0.92
            self.steps_since_frame += 1

            cb_ang = math.atan2(sin_cb, cos_cb)
            feats = base_imu + air_gps + [
                vis, u, v, size, age,
                sin_cb, cos_cb, cb_ang / math.pi, alt_band, prog,
                az_c, el_c,
                self.last_az, self.last_el, self.last_size,
                self.los_rate_az, self.los_rate_el, self.has_seen,
                min(1.0, self.step_count / 2000.0),
            ]
            return np.asarray(feats, dtype=np.float32)

        if self.task_name == "engine_out_belly_landing":
            vis, u, v, size, age = (float(obs[22]), float(obs[23]), float(obs[24]), float(obs[25]), float(obs[26]))
            dx_b, dy_b, alt_n = float(obs[27]), float(obs[28]), float(obs[29])

            az_c, el_c = 0.0, 0.0
            if vis > 0.5:
                az_c, el_c, _ = _deroll_camera(R, yaw, u, v)
                self.last_az, self.last_el, self.last_size = az_c, el_c, size
                self.has_seen = 1.0

            # Body-frame vector to LZ -> distance and relative heading error
            # Note: dx_b = rel_b[0]/200, dy_b = rel_b[1]/200 (+y is LEFT in FLU!)
            lz_dist_m = 200.0 * math.hypot(dx_b, dy_b)
            # Heading error to LZ (+ = LZ is to the RIGHT = -dy_b)
            lz_brg_right = math.atan2(-dy_b, dx_b)
            glide_ratio_req = float(np.clip(z / max(lz_dist_m, 10.0), 0.0, 1.5))

            # Estimate horizontal wind vector in world & body from GPS velocity - airspeed * heading
            wx_est = vx - airspeed * math.cos(yaw) * math.cos(pitch)
            wy_est = vy - airspeed * math.sin(yaw) * math.cos(pitch)
            # Headwind (>0 means blowing against nose) & crosswind (>0 from right)
            headwind = -(wx_est * math.cos(yaw) + wy_est * math.sin(yaw)) / 10.0
            crosswind = (wx_est * math.sin(yaw) - wy_est * math.cos(yaw)) / 10.0

            feats = base_imu + air_gps + [
                vis, u, v, size, age,
                dx_b, dy_b, alt_n,
                az_c, el_c,
                lz_dist_m / 200.0,
                math.sin(lz_brg_right), math.cos(lz_brg_right), lz_brg_right / math.pi,
                glide_ratio_req,
                headwind, crosswind,
                max(0.0, min(1.0, (10.0 - z) / 10.0)),  # flare proximity indicator
                1.0 if lz_dist_m <= 50.0 else 0.0,
                min(1.0, self.step_count / 1750.0),
            ]
            return np.asarray(feats, dtype=np.float32)

        raise ValueError(f"Unknown task: {self.task_name}")


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _layernorm(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = np.mean(x)
    var = np.var(x)
    return ((x - mean) / np.sqrt(var + eps)) * weight + bias


class NumpyGRUPolicy:
    """Pure NumPy forward pass for the trained Recurrent GRU Actor network."""

    def __init__(self, task_name: str, weights_path: str | Path) -> None:
        self.task_name = task_name
        self.extractor = ObsFeatureExtractor(task_name)
        data = np.load(weights_path)
        self.obs_mean = data["obs_mean"].astype(np.float32)
        self.obs_std = data["obs_std"].astype(np.float32)

        self.enc_w = data["enc_w"].astype(np.float32)
        self.enc_b = data["enc_b"].astype(np.float32)
        self.ln_w = data["ln_w"].astype(np.float32)
        self.ln_b = data["ln_b"].astype(np.float32)

        self.gru_w_ih = data["gru_w_ih"].astype(np.float32)
        self.gru_b_ih = data["gru_b_ih"].astype(np.float32)
        self.gru_w_hh = data["gru_w_hh"].astype(np.float32)
        self.gru_b_hh = data["gru_b_hh"].astype(np.float32)

        self.head1_w = data["head1_w"].astype(np.float32)
        self.head1_b = data["head1_b"].astype(np.float32)
        self.head2_w = data["head2_w"].astype(np.float32)
        self.head2_b = data["head2_b"].astype(np.float32)

        self.hidden_dim = int(self.gru_b_hh.shape[0] // 3)
        self.h = np.zeros(self.hidden_dim, dtype=np.float32)

    def reset(self) -> None:
        self.extractor.reset()
        self.h = np.zeros(self.hidden_dim, dtype=np.float32)

    def __call__(self, obs: np.ndarray, reset: bool = False) -> np.ndarray:
        if reset:
            self.reset()
        feat = self.extractor(obs)
        x = np.clip((feat - self.obs_mean) / self.obs_std, -8.0, 8.0)

        # Encoder: Linear -> LayerNorm -> Tanh
        e = np.tanh(_layernorm(self.enc_w @ x + self.enc_b, self.ln_w, self.ln_b))

        # PyTorch GRUCell exact gate order: (reset, update, new)
        gi = self.gru_w_ih @ e + self.gru_b_ih
        gh = self.gru_w_hh @ self.h + self.gru_b_hh
        H = self.hidden_dim
        r = _sigmoid(gi[:H] + gh[:H])
        z = _sigmoid(gi[H:2 * H] + gh[H:2 * H])
        n = np.tanh(gi[2 * H:] + r * gh[2 * H:])
        self.h = (1.0 - z) * n + z * self.h

        # Policy MLP head (with skip connection from encoded input)
        u = np.tanh(self.head1_w @ (self.h + e) + self.head1_b)
        raw = self.head2_w @ u + self.head2_b

        roll = math.tanh(float(raw[0]))
        pitch = math.tanh(float(raw[1]))
        throttle = float(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, float(raw[2]))))))
        return np.array((roll, pitch, throttle), dtype=np.float32)
