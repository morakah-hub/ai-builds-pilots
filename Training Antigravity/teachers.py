"""Physics-informed privileged teachers for Stage 1 DAgger bootstrapping.

Used ONLY during training to generate initial demonstrations before Stage 2
Recurrent PPO fine-tuning. Never imported or used by submission.py at inference.
"""
from __future__ import annotations

import math
import numpy as np

from awras_sim.params import DEG
from awras_sim.physics import AwrasSim, euler_from_quat


def _wrap_pi(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


class DirectAttitudeTracker:
    """Converts desired (bank_rad, pitch_rad) to direct (roll_cmd, pitch_cmd)."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.i_roll = 0.0
        self.i_pitch = 0.0

    def __call__(
        self,
        sim: AwrasSim,
        bank_cmd: float,
        pitch_cmd: float,
        dt: float = 0.02,
        max_roll_rate: float = 240.0 * DEG,
        max_pitch_rate: float = 130.0 * DEG,
    ) -> tuple[float, float]:
        p = sim.params
        roll, pitch, _ = sim.euler
        wx, wy, _ = sim.omega.tolist()
        V = max(sim.airspeed, 7.5)

        # Stall guard: gently limit pitch_cmd if alpha approaches stall
        if not sim.on_rail and sim.alpha > 11.5 * DEG:
            excess = sim.alpha - 11.5 * DEG
            pitch_cmd = min(pitch_cmd, pitch - 1.5 * excess)

        roll_rate = _clamp(6.5 * (bank_cmd - roll), -max_roll_rate, max_roll_rate)
        pitch_rate = _clamp(5.5 * (pitch_cmd - pitch), -max_pitch_rate, max_pitch_rate)

        # Coordinated turn pull-up feedforward
        cr = max(0.35, math.cos(roll))
        if abs(roll) < 1.35:
            pitch_rate += p.g * math.sin(roll) ** 2 / (cr * max(V, 8.0))

        roll_err = roll_rate - wx
        pitch_err = pitch_rate + wy  # FLU: wy > 0 is nose DOWN

        self.i_roll = _clamp(self.i_roll + 0.04 * roll_err * dt, -6.0 * DEG, 6.0 * DEG)
        self.i_pitch = _clamp(self.i_pitch + 0.45 * pitch_err * dt, -14.0 * DEG, 14.0 * DEG)

        k = _clamp((16.0 / max(V, 8.0)) ** 2, 0.35, 2.0)
        aileron = k * (0.040 * roll_rate + 0.032 * roll_err) + self.i_roll
        nose_up = k * (0.060 * pitch_rate + 0.075 * pitch_err) + self.i_pitch

        roll_cmd = _clamp(aileron / p.aileron_throw, -1.0, 1.0)
        pitch_stick = _clamp(nose_up / p.elevator_throw, -1.0, 1.0)
        return roll_cmd, pitch_stick


class CatapultCruiseTeacher:
    def __init__(self) -> None:
        self.att = DirectAttitudeTracker()

    def reset(self) -> None:
        self.att.reset()

    def __call__(self, env) -> np.ndarray:
        sim = env.sim
        task = env.task
        t_alt, t_hdg, t_spd = task._targets(sim.t)
        roll, pitch, yaw = sim.euler
        z = float(sim.pos[2])
        vz = float(sim.vel[2])
        V = float(sim.airspeed)

        # Catapult launch & initial safe climb
        if sim.on_rail or sim.t < 0.35:
            r_cmd, p_cmd = self.att(sim, 0.0, 18.0 * DEG)
            return np.array((r_cmd, p_cmd, 1.0), dtype=np.float32)

        if z < 16.0 and sim.t < 4.5:
            # Climb out briskly while keeping airspeed well above stall
            p_tgt = 24.0 * DEG if V > 14.0 else _clamp((V - 10.8) * 6.0 * DEG, 5.0 * DEG, 20.0 * DEG)
            hdg_err = _wrap_pi(t_hdg - yaw)
            b_tgt = _clamp(-1.5 * hdg_err, -25.0 * DEG, 25.0 * DEG)
            r_cmd, p_cmd = self.att(sim, b_tgt, p_tgt, max_roll_rate=300.0 * DEG, max_pitch_rate=180.0 * DEG)
            return np.array((r_cmd, p_cmd, 1.0), dtype=np.float32)

        # Cruise tracking: crisp heading, altitude, and airspeed control
        hdg_err = _wrap_pi(t_hdg - yaw)
        # Yaw is CCW from East: positive hdg_err -> turn LEFT -> negative bank!
        bank_cmd = _clamp(-1.85 * hdg_err, -48.0 * DEG, 48.0 * DEG)

        alt_err = t_alt - z
        vz_cmd = _clamp(1.25 * alt_err, -11.0, 11.0)
        gamma_cmd = math.asin(_clamp(vz_cmd / max(V, 12.0), -0.50, 0.50))
        pitch_cmd = sim.trim.alpha + gamma_cmd + 0.08 * (vz_cmd - vz)

        # Airspeed protection during climb
        if V < 12.5:
            pitch_cmd = min(pitch_cmd, sim.trim.alpha + 4.0 * DEG)
        pitch_cmd = _clamp(pitch_cmd, -26.0 * DEG, 28.0 * DEG)

        spd_err = t_spd - V
        bank_drag = 0.22 * (1.0 / max(0.45, math.cos(roll)) - 1.0)
        thr = (
            sim.trim.throttle
            + 0.28 * spd_err
            + 0.075 * vz_cmd
            + 0.030 * (vz_cmd - vz)
            + bank_drag
        )
        thr = _clamp(thr, 0.0, 1.0)
        r_cmd, p_cmd = self.att(sim, bank_cmd, pitch_cmd, max_roll_rate=260.0 * DEG, max_pitch_rate=160.0 * DEG)
        return np.array((r_cmd, p_cmd, thr), dtype=np.float32)


class VisualGateSlalomTeacher:
    def __init__(self) -> None:
        self.att = DirectAttitudeTracker()

    def reset(self) -> None:
        self.att.reset()

    def __call__(self, env) -> np.ndarray:
        sim = env.sim
        task = env.task
        gate, normal = task._active_gate()
        roll, pitch, yaw = sim.euler
        z = float(sim.pos[2])
        vz = float(sim.vel[2])
        V = float(sim.airspeed)

        rel = gate - sim.pos
        dist = float(np.linalg.norm(rel))
        # Aim slightly behind/through the gate center along normal when close so we pass cleanly
        aim = gate + (2.0 * normal if dist < 18.0 else np.zeros(3))
        dvec = aim - sim.pos
        horiz = math.hypot(float(dvec[0]), float(dvec[1]))

        # Ground track compensation for wind
        gspd = math.hypot(float(sim.vel[0]), float(sim.vel[1]))
        track = math.atan2(float(sim.vel[1]), float(sim.vel[0])) if gspd > 4.0 else yaw
        des_track = math.atan2(float(dvec[1]), float(dvec[0]))
        track_err = _wrap_pi(des_track - track)

        # Bank aggressively to align quickly, softer when close
        bank_gain = 2.6 if dist > 20.0 else 2.0
        bank_cmd = _clamp(-bank_gain * track_err, -55.0 * DEG, 55.0 * DEG)

        # Altitude / glide path to gate
        dz = float(aim[2]) - z
        time_to_gate = max(0.8, horiz / max(gspd, 12.0))
        vz_cmd = _clamp(dz / min(time_to_gate, 2.5), -10.0, 10.0)
        # Protect floor
        if z < 14.0:
            vz_cmd = max(vz_cmd, 3.0)
        gamma_cmd = math.asin(_clamp(vz_cmd / max(V, 11.0), -0.45, 0.45))
        pitch_cmd = _clamp(sim.trim.alpha + gamma_cmd + 0.05 * (vz_cmd - vz), -24.0 * DEG, 26.0 * DEG)

        # Fast cruise speed for time bonus, slow slightly in hard turns for tight radius
        t_spd = 23.5 if abs(track_err) < 0.25 else (19.0 if abs(track_err) < 0.55 else 16.5)
        thr = _clamp(
            sim.trim.throttle + 0.16 * (t_spd - V) + 0.05 * vz_cmd + 0.18 * (1.0 / max(0.45, math.cos(roll)) - 1.0),
            0.05,
            1.0,
        )
        r_cmd, p_cmd = self.att(sim, bank_cmd, pitch_cmd)
        return np.array((r_cmd, p_cmd, thr), dtype=np.float32)


class VisualInterceptTeacher:
    """Zero-gap Camera-Aligned Proportional Navigation + AGL Safety + Dogfight Search.

    Uses the EXACT same delayed 12.5 Hz NoseCamera signal as the GRU student so
    Stage 1 DAgger has zero observability mismatch!
    """

    def __init__(self) -> None:
        self.att = DirectAttitudeTracker()
        self.reset()

    def reset(self) -> None:
        self.att.reset()
        self.last_az = 0.0
        self.last_el = 0.0
        self.prev_u = 0.0
        self.prev_v = 0.0
        self.prev_world_az = 0.0
        self.prev_el = 0.0
        self.los_raz = 0.0
        self.los_rel = 0.0
        self.has_seen = False
        self.steps_since_frame = 0
        self.last_side = 1.0
        self._R_hist: list[np.ndarray] = []

    def __call__(self, env, force_blind_search: bool = False) -> np.ndarray:
        from policy_net import _deroll_camera, _euler_and_rot

        sim = env.sim
        task = env.task
        roll, pitch, yaw, R = _euler_and_rot(sim.quat)
        self._R_hist.append(R)
        if len(self._R_hist) > 7:  # sim.quat is 0-delay vs 6-step delayed camera
            self._R_hist.pop(0)
        R_cam = self._R_hist[0]
        z = float(sim.pos[2])
        vz = float(sim.vel[2])
        V = float(sim.airspeed)

        cam_r = task.camera.reading
        if cam_r.visible > 0.5:
            az_c, el_c, w_az = _deroll_camera(R_cam, yaw, cam_r.u, cam_r.v)
            if self.has_seen and (abs(cam_r.u - self.prev_u) > 1e-6 or abs(cam_r.v - self.prev_v) > 1e-6):
                dt_f = max(0.08, self.steps_since_frame * 0.02)
                self.los_raz = 0.45 * self.los_raz + 0.55 * _clamp(-_wrap_pi(w_az - self.prev_world_az) / dt_f, -2.0, 2.0)
                self.los_rel = 0.45 * self.los_rel + 0.55 * _clamp((el_c - self.prev_el) / dt_f, -2.0, 2.0)
                self.prev_world_az, self.prev_el = w_az, el_c
                self.prev_u, self.prev_v = cam_r.u, cam_r.v
                self.steps_since_frame = 0
            elif not self.has_seen:
                self.prev_world_az, self.prev_el = w_az, el_c
                self.prev_u, self.prev_v = cam_r.u, cam_r.v
                self.steps_since_frame = 0
            self.last_az, self.last_el = az_c, el_c
            if abs(az_c) > 0.02:
                self.last_side = 1.0 if az_c > 0.0 else -1.0
            self.has_seen = True
        else:
            self.los_raz *= 0.94
            self.los_rel *= 0.94
        self.steps_since_frame += 1

        # Blind search mode (dogfight overshoot or extended dropout > 0.35s)
        if force_blind_search or (cam_r.visible < 0.5 and cam_r.age_s > 0.35):
            bank_cmd = self.last_side * 50.0 * DEG
            vz_cmd = _clamp(0.45 * (38.0 - z), -4.0, 6.0)
            gamma_cmd = math.asin(_clamp(vz_cmd / max(V, 12.0), -0.35, 0.35))
            pitch_cmd = _clamp(sim.trim.alpha + gamma_cmd + 0.05 * (vz_cmd - vz), -12.0 * DEG, 18.0 * DEG)
            thr = 0.85
            r_cmd, p_cmd = self.att(sim, bank_cmd, pitch_cmd)
            return np.array((r_cmd, p_cmd, thr), dtype=np.float32)

        # Frustum-Bounded Inertial 3D Proportional Navigation from delayed NoseCamera!
        # Keep lead bounded so target NEVER slips out of the 66x51 deg FOV, and keep V ~ 20 m/s for tight turns!
        az_use = self.last_az
        el_use = self.last_el
        bank_cmd = _clamp(3.6 * az_use + 2.2 * _clamp(self.los_raz, -0.40, 0.40), -60.0 * DEG, 60.0 * DEG)

        # Vertical PN + strict AGL floor safety
        gamma_des = _clamp(1.65 * el_use + 1.1 * _clamp(self.los_rel, -0.30, 0.30), -0.48, 0.48)
        vz_cmd = V * math.sin(gamma_des)
        if z < 12.0:
            vz_cmd = max(vz_cmd, (12.0 - z) * 1.3)
            gamma_des = math.asin(_clamp(vz_cmd / max(V, 12.0), -0.45, 0.45))

        pitch_cmd = _clamp(sim.trim.alpha + gamma_des + 0.08 * (vz_cmd - vz), -24.0 * DEG, 26.0 * DEG)
        # Moderate-high throttle (~0.74 -> V ~ 21 m/s): fast enough for 100/100 speed bonus, nimble enough to turn inside any target!
        thr = 0.76 if abs(az_use) < 0.22 else 0.64
        if z < 14.0:
            thr = 0.95

        r_cmd, p_cmd = self.att(sim, bank_cmd, pitch_cmd, max_roll_rate=300.0 * DEG, max_pitch_rate=180.0 * DEG)
        return np.array((r_cmd, p_cmd, thr), dtype=np.float32)


class EngineOutLandingTeacher:
    """Energy-managed glide, wind-aligned approach, and soft flare for Task 4."""

    def __init__(self) -> None:
        self.att = DirectAttitudeTracker()
        self.orbit_dir = 1.0

    def reset(self) -> None:
        self.att.reset()
        self.orbit_dir = 1.0

    def __call__(self, env) -> np.ndarray:
        sim = env.sim
        task = env.task
        roll, pitch, yaw = sim.euler
        z = float(sim.pos[2])
        vz = float(sim.vel[2])
        vx, vy = float(sim.vel[0]), float(sim.vel[1])
        V = float(sim.airspeed)
        gspd = math.hypot(vx, vy)
        track = math.atan2(vy, vx) if gspd > 3.0 else yaw

        lz = task._lz_pos
        dx = float(lz[0] - sim.pos[0])
        dy = float(lz[1] - sim.pos[1])
        lz_dist = math.hypot(dx, dy)
        des_track = math.atan2(dy, dx)

        # Wind vector (for landing into the wind / estimating glide reach)
        wx_w, wy_w, _ = sim.wind_velocity
        wind_spd = math.hypot(wx_w, wy_w)
        # Heading pointing INTO the wind (opposite of wind velocity vector)
        into_wind_hdg = math.atan2(-wy_w, -wx_w) if wind_spd > 1.0 else yaw

        # Pre-fault (t < 2.5s): fly steadily toward LZ, build a cushion if headwind
        if sim.t < task.FAIL_TIME:
            track_err = _wrap_pi(des_track - track)
            bank_cmd = _clamp(-1.8 * track_err, -30.0 * DEG, 30.0 * DEG)
            headwind_to_lz = -(wx_w * math.cos(des_track) + wy_w * math.sin(des_track))
            z_tgt = 54.0 if headwind_to_lz > 1.0 else 40.0
            vz_cmd = _clamp(0.6 * (z_tgt - z), -3.5, 5.5)
            gamma = math.asin(_clamp(vz_cmd / max(V, 12.0), -0.30, 0.35))
            pitch_cmd = _clamp(sim.trim.alpha + gamma + 0.05 * (vz_cmd - vz), -12.0 * DEG, 20.0 * DEG)
            thr = _clamp(sim.trim.throttle + 0.16 * (17.5 - V) + 0.06 * vz_cmd, 0.0, 1.0)
            r_cmd, p_cmd = self.att(sim, bank_cmd, pitch_cmd)
            return np.array((r_cmd, p_cmd, thr), dtype=np.float32)

        # Post-fault (t >= 2.5s): ONE motor is dead!
        # High-energy single-engine landing (V ~ 15.2 m/s, turning into wind if downwind):
        # At V=15.2 m/s, even a -2 m/s level-3 Dryden downdraft keeps alpha < 12 deg (NO stall!)
        # and gives 1.6g lift authority to smoothly arrest sink < 0.8 m/s right onto the belly!
        dead_left = (sim.params.motor_health[0] < 0.5)
        max_flare_pitch = _clamp(6.0 * DEG + 1.8 * (V - 12.0) * DEG, 4.0 * DEG, 13.0 * DEG)

        # Headwind alignment if flying downwind (gspd > 14.8 m/s) while above flare height
        if z >= 6.0 and gspd > 15.0 and lz_dist < 90.0:
            hdg_err = _wrap_pi(into_wind_hdg - yaw)
            bank_cmd = _clamp(-1.8 * hdg_err, -34.0 * DEG, 34.0 * DEG)
            vz_tgt = -2.0 if z > 12.0 else -1.3
            v_tgt = 15.2
            gamma = math.asin(_clamp(vz_tgt / max(V, 12.0), -0.30, 0.10))
            pitch_cmd = _clamp(sim.trim.alpha + gamma + 0.12 * (vz_tgt - vz), -12.0 * DEG, max_flare_pitch)
            thr = _clamp(0.48 + 0.22 * (v_tgt - V) + 0.10 * vz_tgt, 0.0, 0.65)
            r_cmd, p_cmd = self.att(sim, bank_cmd, pitch_cmd)
            return np.array((r_cmd, p_cmd, thr), dtype=np.float32)

        if z < 6.0:
            # Final touchdown zone: wings strictly level, V ~ 15 m/s (or 13.0 if downwind), sink ~ -0.45 m/s!
            bank_cmd = 0.0
            v_tgt = 13.0 if gspd > 14.8 else 15.0
            vz_tgt = -0.60 if z < 2.5 else -_clamp(0.26 * z, 0.65, 1.40)
            gamma = math.asin(_clamp(vz_tgt / max(V, 12.0), -0.18, 0.10))
            pitch_cmd = _clamp(sim.trim.alpha + gamma + 0.20 * (vz_tgt - vz), 0.0 * DEG, max_flare_pitch)
            thr = _clamp(0.46 + 0.20 * (v_tgt - V) + 0.10 * (vz_tgt - vz), 0.0, 0.56)
            if gspd > 15.6:
                thr = min(thr, 0.20)
            r_cmd, p_cmd = self.att(sim, bank_cmd, pitch_cmd, max_pitch_rate=180.0 * DEG)
            return np.array((r_cmd, p_cmd, thr), dtype=np.float32)

        # Smooth steady descent toward LZ center (aim to hit z=4m ~60m before LZ so flare lands dead-center!)
        track_err = _wrap_pi(des_track - track)
        bank_lim = 30.0 * DEG if z > 9.0 else 8.0 * DEG
        bank_cmd = _clamp(-1.8 * track_err, -bank_lim, bank_lim)
        t_to_lz = max(2.2, max(0.0, lz_dist - 60.0) / max(gspd, 6.5))
        vz_tgt = -_clamp((z - 3.5) / t_to_lz, 1.8, 4.6)
        if sim.t < 8.0 and z < 11.0:
            vz_tgt = max(vz_tgt, -0.5)
        v_tgt = 15.4

        gamma = math.asin(_clamp(vz_tgt / max(V, 12.0), -0.35, 0.10))
        pitch_cmd = _clamp(sim.trim.alpha + gamma + 0.10 * (vz_tgt - vz), -15.0 * DEG, max_flare_pitch)
        thr = _clamp(0.45 + 0.20 * (v_tgt - V) + 0.09 * vz_tgt, 0.0, 0.56)
        if vz_tgt < -2.6:
            thr = 0.0
        bank_cmd = _clamp(bank_cmd + (3.5 * DEG if dead_left else -3.5 * DEG) * (thr / 0.6), -32.0 * DEG, 32.0 * DEG)
        r_cmd, p_cmd = self.att(sim, bank_cmd, pitch_cmd)
        return np.array((r_cmd, p_cmd, thr), dtype=np.float32)


def make_teacher(task_name: str):
    if task_name == "catapult_cruise_wind":
        return CatapultCruiseTeacher()
    if task_name == "visual_gate_slalom":
        return VisualGateSlalomTeacher()
    if task_name == "visual_intercept":
        return VisualInterceptTeacher()
    if task_name == "engine_out_belly_landing":
        return EngineOutLandingTeacher()
    raise ValueError(f"Unknown task: {task_name}")
