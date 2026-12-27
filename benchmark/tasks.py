"""Frozen AWRAS 2027 AI-Builds-AI Control Benchmark Tasks.

All 4 tasks enforce:
- control_mode="direct" (raw elevons + throttle, NO INAV autopilot)
- Realistic noisy/delayed sensors (SensorParams or SensorParams.as_built)
- DomainRandomization + Dryden wind gusts
- No omniscient target/gate coordinates: vision tasks use NoseCamera (66x51 deg, 12.5 Hz, 120 ms delay)

DO NOT MODIFY during competitor training runs.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

# Make Environment Claude importable regardless of current working directory
_ROOT = Path(__file__).resolve().parent.parent
_SIM_DIR = _ROOT / "Environment Claude"
if str(_SIM_DIR) not in sys.path:
    sys.path.insert(0, str(_SIM_DIR))

from awras_sim import (  # noqa: E402
    AwrasEnv,
    AwrasParams,
    DomainRandomization,
    LaunchParams,
    SensorParams,
    Start,
    Task,
    WindParams,
)
from awras_sim.physics import AwrasSim, euler_from_quat, rotation_matrix  # noqa: E402
from awras_sim.sensors import Measurement  # noqa: E402

from .camera import CameraConfig, NoseCamera  # noqa: E402

BENCHMARK_TASKS = (
    "catapult_cruise_wind",
    "visual_gate_slalom",
    "visual_intercept",
    "engine_out_belly_landing",
)

DEV_SEEDS = list(range(100, 108))      # 8 seeds for self-verification during training
TEST_SEEDS = list(range(1000, 1020))   # 20 held-out seeds for official scoring


def _wrap_pi(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _yaw_from_quat(q: np.ndarray) -> float:
    return euler_from_quat(q)[2]


# --------------------------------------------------------------------------
# Task 1: Catapult Launch -> Stepped Cruise in Moderate Gusts (Noisy Sensors)
# --------------------------------------------------------------------------
class CatapultCruiseWindTask(Task):
    """Launch off AWRAS's bungee catapult in moderate Dryden wind gusts and track
    stepped altitude, heading, and airspeed targets using noisy sensors."""

    name = "catapult_cruise_wind"
    goal_dim = 6
    max_seconds = 30.0

    def __init__(self) -> None:
        self._launch_yaw = 0.0
        self._phases: list[tuple[float, float, float, float]] = []  # (t_start, alt, hdg, spd)
        self._alt_sq = 0.0
        self._hdg_sq = 0.0
        self._spd_sq = 0.0
        self._track_steps = 0
        self._survived_s = 0.0
        self._climbed_safe = False
        self._stall_steps = 0
        self._total_steps = 0

    def reset(self, rng: np.random.Generator) -> Start:
        self._launch_yaw = float(rng.uniform(-math.pi, math.pi))
        alt1 = float(rng.uniform(28.0, 42.0))
        alt2 = float(rng.uniform(35.0, 58.0))
        alt3 = float(rng.uniform(25.0, 50.0))
        hdg1 = self._launch_yaw
        hdg2 = _wrap_pi(hdg1 + float(rng.choice([-1.0, 1.0])) * float(rng.uniform(0.7, 1.4)))
        hdg3 = _wrap_pi(hdg2 + float(rng.choice([-1.0, 1.0])) * float(rng.uniform(0.7, 1.4)))
        spd1 = float(rng.uniform(15.5, 18.5))
        spd2 = float(rng.uniform(17.0, 21.5))
        spd3 = float(rng.uniform(14.5, 18.5))
        self._phases = [
            (0.0, alt1, hdg1, spd1),
            (11.0, alt2, hdg2, spd2),
            (20.5, alt3, hdg3, spd3),
        ]
        self._alt_sq = self._hdg_sq = self._spd_sq = 0.0
        self._track_steps = 0
        self._survived_s = 0.0
        self._climbed_safe = False
        self._stall_steps = 0
        self._total_steps = 0
        return Start(position=(0.0, 0.0, 0.25), yaw=self._launch_yaw, airspeed=16.0, launch=LaunchParams.catapult())

    def _targets(self, t: float) -> tuple[float, float, float]:
        alt, hdg, spd = self._phases[0][1:]
        for ts, a, h, s in self._phases:
            if t >= ts:
                alt, hdg, spd = a, h, s
        return alt, hdg, spd

    def goal_obs(self, sim: AwrasSim | Measurement) -> np.ndarray:
        t_alt, t_hdg, t_spd = self._targets(float(sim.t))
        yaw = _yaw_from_quat(sim.quat)
        hdg_err = _wrap_pi(t_hdg - yaw)
        alt_err = (t_alt - float(sim.pos[2])) / 30.0
        spd_err = (t_spd - float(sim.airspeed)) / 10.0
        return np.array(
            (alt_err, math.sin(hdg_err), math.cos(hdg_err), spd_err, t_alt / 50.0, t_spd / 20.0),
            dtype=np.float32,
        )

    def step(self, sim: AwrasSim, action: np.ndarray, dt: float) -> tuple[float, bool, dict[str, Any]]:
        self._total_steps += 1
        if abs(sim.alpha) > sim.params.alpha_stall and not sim.on_rail:
            self._stall_steps += 1
        t_alt, t_hdg, t_spd = self._targets(sim.t)
        yaw = sim.euler[2]
        alt_e = abs(t_alt - float(sim.pos[2]))
        hdg_e = abs(_wrap_pi(t_hdg - yaw))
        spd_e = abs(t_spd - float(sim.airspeed))

        if float(sim.pos[2]) >= 15.0:
            self._climbed_safe = True

        if not sim.ended:
            self._survived_s = sim.t
            if sim.t >= 4.0:
                self._alt_sq += alt_e * alt_e
                self._hdg_sq += hdg_e * hdg_e
                self._spd_sq += spd_e * spd_e
                self._track_steps += 1

        # Dense default reward (competitors may override in training wrappers)
        if sim.crashed:
            reward = -25.0
        else:
            r_alt = math.exp(-alt_e / 10.0)
            r_hdg = math.exp(-hdg_e / 0.5)
            r_spd = math.exp(-spd_e / 4.0)
            reward = (0.2 + 0.35 * r_alt + 0.30 * r_hdg + 0.15 * r_spd) * dt

        info = self._metrics(sim)
        return reward, False, info

    def _metrics(self, sim: AwrasSim) -> dict[str, Any]:
        surv_frac = min(1.0, self._survived_s / self.max_seconds)
        if self._track_steps > 0:
            alt_rmse = math.sqrt(self._alt_sq / self._track_steps)
            hdg_rmse = math.sqrt(self._hdg_sq / self._track_steps)
            spd_rmse = math.sqrt(self._spd_sq / self._track_steps)
        else:
            alt_rmse, hdg_rmse, spd_rmse = 50.0, math.pi, 20.0

        s_surv = 30.0 * surv_frac * (1.0 if self._climbed_safe else 0.5)
        s_alt = 25.0 * math.exp(-alt_rmse / 12.0) * surv_frac
        s_hdg = 25.0 * math.exp(-hdg_rmse / 0.65) * surv_frac
        s_spd = 20.0 * math.exp(-spd_rmse / 4.5) * surv_frac
        score = s_surv + s_alt + s_hdg + s_spd
        if sim.crashed:
            score *= 0.55

        success = (not sim.crashed) and self._climbed_safe and alt_rmse < 8.0 and hdg_rmse < 0.45 and spd_rmse < 3.5
        return {
            "score": float(np.clip(score, 0.0, 100.0)),
            "success": bool(success),
            "alt_rmse": float(alt_rmse),
            "hdg_rmse_deg": float(math.degrees(hdg_rmse)),
            "spd_rmse": float(spd_rmse),
            "stall_frac": float(self._stall_steps / max(1, self._total_steps)),
            "camera_visible_frac": 1.0,
        }

    def export_metadata(self) -> dict[str, Any]:
        return {"task": self.name, "phases": self._phases}


# --------------------------------------------------------------------------
# Task 2: Vision-Guided 3D Gate Slalom (Simulated Nose Camera!)
# --------------------------------------------------------------------------
class VisualGateSlalomTask(Task):
    """Fly through 5 circular 3D gates (radius 8 m) using ONLY the simulated
    66x51 deg 12.5 Hz delayed NoseCamera + a coarse 30-deg compass sector cue.
    NO exact gate world coordinates are ever given to the agent!"""

    name = "visual_gate_slalom"
    goal_dim = 9    # 5 camera + 2 coarse compass sin/cos + 1 coarse alt band + 1 progress
    max_seconds = 40.0
    NUM_GATES = 5
    GATE_RADIUS = 8.0

    def __init__(self, cam_cfg: CameraConfig | None = None) -> None:
        self.camera = NoseCamera(cam_cfg)
        self._cam_rng = np.random.default_rng(0)
        self.gates: list[np.ndarray] = []
        self.gate_normals: list[np.ndarray] = []
        self._gate_idx = 0
        self._prev_dist = 0.0
        self._prev_side = -1.0
        self._start_pos = np.array((0.0, 0.0, 40.0))
        self._start_yaw = 0.0
        self._cam_visible_steps = 0
        self._stall_steps = 0
        self._total_steps = 0
        self._cam_log: list[list[float]] = []

    def reset(self, rng: np.random.Generator) -> Start:
        self._cam_rng = np.random.default_rng(int(rng.integers(0, 2**31 - 1)))
        self._start_yaw = float(rng.uniform(-math.pi, math.pi))
        self._start_pos = np.array((0.0, 0.0, 40.0), dtype=np.float64)

        self.gates = []
        self.gate_normals = []
        cursor = self._start_pos.copy()
        heading = self._start_yaw
        for i in range(self.NUM_GATES):
            # Gate 0 starts nearly straight ahead so it is immediately visible in camera FOV
            d_hdg = float(rng.uniform(-0.18, 0.18)) if i == 0 else float(rng.choice([-1.0, 1.0])) * float(rng.uniform(0.32, 0.62))
            heading = _wrap_pi(heading + d_hdg)
            spacing = float(rng.uniform(72.0, 92.0))
            dz = float(rng.uniform(-5.0, 5.0)) if i == 0 else float(rng.uniform(-14.0, 14.0))
            nxt_z = float(np.clip(cursor[2] + dz, 22.0, 62.0))
            nxt = np.array(
                (cursor[0] + spacing * math.cos(heading), cursor[1] + spacing * math.sin(heading), nxt_z),
                dtype=np.float64,
            )
            normal = nxt - cursor
            normal = normal / max(float(np.linalg.norm(normal)), 1e-6)
            self.gates.append(nxt)
            self.gate_normals.append(normal)
            cursor = nxt

        self._gate_idx = 0
        self._prev_dist = float(np.linalg.norm(self.gates[0] - self._start_pos))
        self._prev_side = float(np.dot(self._start_pos - self.gates[0], self.gate_normals[0]))
        self._cam_visible_steps = 0
        self._stall_steps = 0
        self._total_steps = 0
        self._cam_log = []

        # Prime nose camera on initial spawn attitude
        from awras_sim.physics import quat_from_euler
        q0 = quat_from_euler(0.0, 0.05, self._start_yaw)
        self.camera.reset(self._cam_rng, self._start_pos, q0, self.gates[0], self.GATE_RADIUS, t=0.0)
        return Start(position=tuple(self._start_pos.tolist()), yaw=self._start_yaw, airspeed=16.5)

    def _active_gate(self) -> tuple[np.ndarray, np.ndarray]:
        idx = min(self._gate_idx, self.NUM_GATES - 1)
        return self.gates[idx], self.gate_normals[idx]

    def goal_obs(self, sim: AwrasSim | Measurement) -> np.ndarray:
        gate, _ = self._active_gate()
        cam = self.camera.obs()
        # Coarse 30-degree quantized compass hint from noisy position & heading (search cue only!)
        dx = float(gate[0] - sim.pos[0])
        dy = float(gate[1] - sim.pos[1])
        bearing = math.atan2(dy, dx)
        rel_bearing = _wrap_pi(bearing - _yaw_from_quat(sim.quat))
        sector = math.radians(30.0)
        coarse_bearing = round(rel_bearing / sector) * sector
        # Coarse altitude band: -1 below, 0 within +/-8m, +1 above
        dz = float(gate[2] - sim.pos[2])
        alt_band = 1.0 if dz > 8.0 else (-1.0 if dz < -8.0 else 0.0)
        prog = self._gate_idx / float(self.NUM_GATES)
        return np.array(
            (cam[0], cam[1], cam[2], cam[3], cam[4], math.sin(coarse_bearing), math.cos(coarse_bearing), alt_band, prog),
            dtype=np.float32,
        )

    def step(self, sim: AwrasSim, action: np.ndarray, dt: float) -> tuple[float, bool, dict[str, Any]]:
        self._total_steps += 1
        if abs(sim.alpha) > sim.params.alpha_stall:
            self._stall_steps += 1

        gate, normal = self._active_gate()
        # Update simulated NoseCamera using TRUE plane pose & active gate
        reading = self.camera.update(sim.pos, sim.quat, gate, self.GATE_RADIUS, sim.t)
        if reading.visible > 0.5:
            self._cam_visible_steps += 1
        self._cam_log.append([round(sim.t, 3), reading.visible, round(reading.u, 3), round(reading.v, 3), round(reading.size, 3)])

        rel = sim.pos - gate
        dist = float(np.linalg.norm(rel))
        side = float(np.dot(rel, normal))
        progress_m = self._prev_dist - dist
        self._prev_dist = dist

        # Check gate passage: plane crosses gate plane within GATE_RADIUS (or passes close inside sphere)
        passed = False
        if (self._prev_side < 0.0 <= side and dist <= self.GATE_RADIUS * 1.15) or dist <= self.GATE_RADIUS * 0.85:
            passed = True
        self._prev_side = side

        reward = 0.08 * progress_m + (0.04 if reading.visible > 0.5 else -0.01)
        task_done = False

        if passed:
            self._gate_idx += 1
            reward += 25.0
            if self._gate_idx >= self.NUM_GATES:
                reward += 20.0
                task_done = True
            else:
                ng, nn = self._active_gate()
                self._prev_dist = float(np.linalg.norm(sim.pos - ng))
                self._prev_side = float(np.dot(sim.pos - ng, nn))

        if sim.crashed:
            reward -= 30.0

        info = self._metrics(sim, task_done)
        return reward, task_done, info

    def _metrics(self, sim: AwrasSim, finished: bool) -> dict[str, Any]:
        gate_pts = 80.0 * (self._gate_idx / float(self.NUM_GATES))
        if finished:
            time_bonus = 20.0 * np.clip((self.max_seconds - sim.t) / 25.0, 0.2, 1.0)
        else:
            # Small credit for progress toward next gate
            gate, _ = self._active_gate()
            d = float(np.linalg.norm(sim.pos - gate))
            time_bonus = 8.0 * math.exp(-d / 60.0) * (0.3 if sim.crashed else 1.0)
        score = gate_pts + float(time_bonus)
        if sim.crashed:
            score *= 0.70
        return {
            "score": float(np.clip(score, 0.0, 100.0)),
            "success": bool(finished and not sim.crashed),
            "gates_passed": int(self._gate_idx),
            "stall_frac": float(self._stall_steps / max(1, self._total_steps)),
            "camera_visible_frac": float(self._cam_visible_steps / max(1, self._total_steps)),
        }

    def export_metadata(self) -> dict[str, Any]:
        return {
            "task": self.name,
            "gate_radius": self.GATE_RADIUS,
            "gates": [g.round(2).tolist() for g in self.gates],
            "gate_normals": [n.round(3).tolist() for n in self.gate_normals],
            "camera_frames": self._cam_log,
        }


# --------------------------------------------------------------------------
# Task 3: AWRAS 1.3 Visual Moving-Target Intercept (NO GPS, NO Airspeed!)
# --------------------------------------------------------------------------
class VisualInterceptTask(Task):
    """Exact AWRAS 1.3 mission: intercept a maneuvering 3D target (< 4.0 m miss)
    using SensorParams.as_built() (NO GPS, NO airspeed!) and the simulated
    66x51 deg 12.5 Hz delayed NoseCamera, staying above the 15 ft (4.6 m) AGL floor."""

    name = "visual_intercept"
    goal_dim = 7    # 5 camera + 1 AGL floor margin + 1 remaining time frac
    max_seconds = 25.0
    HIT_RADIUS = 4.0
    TARGET_RADIUS = 1.4
    AGL_FLOOR = 4.6  # 15 ft real AWRAS 1.3 safety clamp

    def __init__(self, cam_cfg: CameraConfig | None = None) -> None:
        self.camera = NoseCamera(cam_cfg)
        self._cam_rng = np.random.default_rng(0)
        self._target_pos = np.zeros(3)
        self._target_vel = np.zeros(3)
        self._turn_rate = 0.0
        self._bob_amp = 0.0
        self._bob_freq = 0.0
        self._base_z = 35.0
        self._min_dist = 1e9
        self._prev_dist = 1e9
        self._hit = False
        self._floor_violations = 0
        self._cam_visible_steps = 0
        self._stall_steps = 0
        self._total_steps = 0
        self._target_log: list[list[float]] = []
        self._cam_log: list[list[float]] = []

    def reset(self, rng: np.random.Generator) -> Start:
        self._cam_rng = np.random.default_rng(int(rng.integers(0, 2**31 - 1)))
        yaw = float(rng.uniform(-math.pi, math.pi))
        start_pos = np.array((0.0, 0.0, float(rng.uniform(32.0, 48.0))), dtype=np.float64)

        # Spawn target ahead inside camera cone (75-115 m, +-16 deg az, +-9 deg el)
        dist0 = float(rng.uniform(75.0, 115.0))
        az = yaw + float(rng.uniform(-0.28, 0.28))
        el = float(rng.uniform(-0.14, 0.14))
        self._target_pos = start_pos + np.array(
            (dist0 * math.cos(el) * math.cos(az), dist0 * math.cos(el) * math.sin(az), dist0 * math.sin(el)),
            dtype=np.float64,
        )
        self._target_pos[2] = float(np.clip(self._target_pos[2], 18.0, 58.0))
        self._base_z = float(self._target_pos[2])

        # Target moves 5-10 m/s along a curving 3D path (crossing or fleeing)
        t_speed = float(rng.uniform(5.0, 9.5))
        t_hdg = yaw + float(rng.uniform(-1.3, 1.3))
        self._target_vel = np.array((t_speed * math.cos(t_hdg), t_speed * math.sin(t_hdg), 0.0), dtype=np.float64)
        self._turn_rate = float(rng.choice([-1.0, 1.0])) * float(rng.uniform(0.08, 0.22))
        self._bob_amp = float(rng.uniform(2.0, 6.0))
        self._bob_freq = float(rng.uniform(0.35, 0.75))

        self._min_dist = float(np.linalg.norm(self._target_pos - start_pos))
        self._prev_dist = self._min_dist
        self._hit = False
        self._floor_violations = 0
        self._cam_visible_steps = 0
        self._stall_steps = 0
        self._total_steps = 0
        self._target_log = [[0.0, *np.round(self._target_pos, 2).tolist()]]
        self._cam_log = []

        from awras_sim.physics import quat_from_euler
        q0 = quat_from_euler(0.0, 0.05, yaw)
        self.camera.reset(self._cam_rng, start_pos, q0, self._target_pos, self.TARGET_RADIUS, t=0.0)
        return Start(position=tuple(start_pos.tolist()), yaw=yaw, airspeed=17.0)

    def _step_target(self, t: float, dt: float) -> None:
        c, s = math.cos(self._turn_rate * dt), math.sin(self._turn_rate * dt)
        vx, vy = float(self._target_vel[0]), float(self._target_vel[1])
        self._target_vel[0] = c * vx - s * vy
        self._target_vel[1] = s * vx + c * vy
        self._target_pos[0] += self._target_vel[0] * dt
        self._target_pos[1] += self._target_vel[1] * dt
        new_z = float(np.clip(self._base_z + self._bob_amp * math.sin(self._bob_freq * t), 14.0, 65.0))
        self._target_vel[2] = (new_z - self._target_pos[2]) / dt
        self._target_pos[2] = new_z

    def goal_obs(self, sim: AwrasSim | Measurement) -> np.ndarray:
        cam = self.camera.obs()
        agl_margin = (float(sim.pos[2]) - self.AGL_FLOOR) / 30.0
        rem_frac = max(0.0, 1.0 - float(sim.t) / self.max_seconds)
        return np.array((cam[0], cam[1], cam[2], cam[3], cam[4], agl_margin, rem_frac), dtype=np.float32)

    def step(self, sim: AwrasSim, action: np.ndarray, dt: float) -> tuple[float, bool, dict[str, Any]]:
        self._total_steps += 1
        if abs(sim.alpha) > sim.params.alpha_stall:
            self._stall_steps += 1

        self._step_target(sim.t, dt)
        reading = self.camera.update(sim.pos, sim.quat, self._target_pos, self.TARGET_RADIUS, sim.t)
        if reading.visible > 0.5:
            self._cam_visible_steps += 1

        self._target_log.append([round(sim.t, 3), *np.round(self._target_pos, 2).tolist()])
        self._cam_log.append([round(sim.t, 3), reading.visible, round(reading.u, 3), round(reading.v, 3), round(reading.size, 3)])

        dist = float(np.linalg.norm(self._target_pos - sim.pos))
        closing = self._prev_dist - dist
        self._prev_dist = dist
        if dist < self._min_dist:
            self._min_dist = dist

        if float(sim.pos[2]) < self.AGL_FLOOR:
            self._floor_violations += 1

        reward = 0.12 * closing + (0.06 * (1.0 - 0.5 * math.hypot(reading.u, reading.v)) if reading.visible > 0.5 else -0.02)
        if float(sim.pos[2]) < self.AGL_FLOOR:
            reward -= 0.5

        task_done = False
        if dist <= self.HIT_RADIUS and not sim.crashed:
            self._hit = True
            reward += 60.0
            task_done = True
        if sim.crashed:
            reward -= 30.0

        return reward, task_done, self._metrics(sim)

    def _metrics(self, sim: AwrasSim) -> dict[str, Any]:
        if self._hit:
            speed_bonus = 30.0 * np.clip((self.max_seconds - sim.t) / 18.0, 0.25, 1.0)
            score = 70.0 + float(speed_bonus)
        else:
            score = 52.0 * math.exp(-max(0.0, self._min_dist - self.HIT_RADIUS) / 28.0)

        if self._floor_violations > 0:
            score -= min(18.0, 2.0 + 0.2 * self._floor_violations)
        if sim.crashed:
            score -= 22.0

        return {
            "score": float(np.clip(score, 0.0, 100.0)),
            "success": bool(self._hit and not sim.crashed and self._floor_violations == 0),
            "hit": bool(self._hit),
            "min_dist_m": float(self._min_dist),
            "floor_violations": int(self._floor_violations),
            "stall_frac": float(self._stall_steps / max(1, self._total_steps)),
            "camera_visible_frac": float(self._cam_visible_steps / max(1, self._total_steps)),
        }

    def export_metadata(self) -> dict[str, Any]:
        return {
            "task": self.name,
            "hit_radius": self.HIT_RADIUS,
            "agl_floor": self.AGL_FLOOR,
            "target_track": self._target_log,
            "camera_frames": self._cam_log,
        }


# --------------------------------------------------------------------------
# Task 4 (2027 BOSS LEVEL): Engine-Out Asymmetric Belly Landing in Strong Gusts
# --------------------------------------------------------------------------
class EngineOutBellyLandingTask(Task):
    """Spawn at 45 m AGL in strong Dryden gusts (level 3) with noisy sensors.
    At t = 2.5 s, ONE pusher motor fails completely (0% thrust) with NO explicit
    fault flag given to the policy. Must infer the asymmetric thrust fault on a
    rudderless flying wing, stay airborne, navigate to the emergency landing zone
    via NoseCamera + drifted 10 Hz GPS, and execute a clean belly landing!"""

    name = "engine_out_belly_landing"
    goal_dim = 8    # 5 camera (LZ beacon) + 2 noisy body-frame GPS vector to LZ + 1 noisy baro alt
    max_seconds = 35.0
    FAIL_TIME = 2.5
    LZ_RADIUS = 55.0

    def __init__(self, cam_cfg: CameraConfig | None = None) -> None:
        self.camera = NoseCamera(cam_cfg)
        self._cam_rng = np.random.default_rng(0)
        self._failed_side = 0       # 0 = left motor fails, 1 = right motor fails
        self._fault_injected = False
        self._lz_pos = np.array((190.0, 0.0, 0.0))
        self._post_fault_s = 0.0
        self._best_touchdown_score = 0.0
        self._cam_visible_steps = 0
        self._stall_steps = 0
        self._total_steps = 0
        self._cam_log: list[list[float]] = []

    def reset(self, rng: np.random.Generator) -> Start:
        self._cam_rng = np.random.default_rng(int(rng.integers(0, 2**31 - 1)))
        yaw = float(rng.uniform(-math.pi, math.pi))
        start_pos = np.array((0.0, 0.0, float(rng.uniform(42.0, 52.0))), dtype=np.float64)
        self._failed_side = int(rng.integers(0, 2))
        self._fault_injected = False
        self._post_fault_s = 0.0
        self._best_touchdown_score = 0.0
        self._cam_visible_steps = 0
        self._stall_steps = 0
        self._total_steps = 0
        self._cam_log = []

        lz_dist = float(rng.uniform(160.0, 210.0))
        lz_az = yaw + float(rng.uniform(-0.28, 0.28))
        self._lz_pos = np.array(
            (start_pos[0] + lz_dist * math.cos(lz_az), start_pos[1] + lz_dist * math.sin(lz_az), 0.5),
            dtype=np.float64,
        )

        from awras_sim.physics import quat_from_euler
        q0 = quat_from_euler(0.0, 0.05, yaw)
        self.camera.reset(self._cam_rng, start_pos, q0, self._lz_pos, 10.0, t=0.0)
        return Start(position=tuple(start_pos.tolist()), yaw=yaw, airspeed=16.5)

    def goal_obs(self, sim: AwrasSim | Measurement) -> np.ndarray:
        cam = self.camera.obs()
        # Noisy body-frame horizontal vector to LZ using ONLY noisy Measurement pos & quat
        rel_w = np.array((self._lz_pos[0] - float(sim.pos[0]), self._lz_pos[1] - float(sim.pos[1]), 0.0))
        rel_b = rotation_matrix(sim.quat).T @ rel_w
        dx_b = float(np.clip(rel_b[0] / 200.0, -2.0, 2.0))
        dy_b = float(np.clip(rel_b[1] / 200.0, -2.0, 2.0))
        alt_n = float(sim.pos[2]) / 50.0
        return np.array((cam[0], cam[1], cam[2], cam[3], cam[4], dx_b, dy_b, alt_n), dtype=np.float32)

    def step(self, sim: AwrasSim, action: np.ndarray, dt: float) -> tuple[float, bool, dict[str, Any]]:
        self._total_steps += 1
        if abs(sim.alpha) > sim.params.alpha_stall:
            self._stall_steps += 1

        # Inject mid-flight single-motor failure at FAIL_TIME (no oracle flag in obs!)
        if not self._fault_injected and sim.t >= self.FAIL_TIME:
            self._fault_injected = True
            health = (0.0, 1.0) if self._failed_side == 0 else (1.0, 0.0)
            sim.params = sim.params.with_(motor_health=health)

        if self._fault_injected and not sim.ended:
            self._post_fault_s = sim.t - self.FAIL_TIME

        reading = self.camera.update(sim.pos, sim.quat, self._lz_pos, 10.0, sim.t)
        if reading.visible > 0.5:
            self._cam_visible_steps += 1
        self._cam_log.append([round(sim.t, 3), reading.visible, round(reading.u, 3), round(reading.v, 3), round(reading.size, 3)])

        horiz_dist = math.hypot(float(sim.pos[0] - self._lz_pos[0]), float(sim.pos[1] - self._lz_pos[1]))

        if sim.landed:
            lz_bonus = 35.0 if horiz_dist <= self.LZ_RADIUS else 15.0 * math.exp(-(horiz_dist - self.LZ_RADIUS) / 80.0)
            reward = 60.0 + lz_bonus
        elif sim.crashed:
            # Partial shaping for gentle crash near LZ
            roll, pitch, _ = sim.euler
            sink = max(0.0, -float(sim.vel[2]))
            softness = math.exp(-sink / 3.0) * math.exp(-abs(roll) / 0.4)
            reward = -25.0 + 15.0 * softness
        else:
            reward = 0.05 + 0.05 * math.exp(-horiz_dist / 120.0)

        return reward, False, self._metrics(sim)

    def _metrics(self, sim: AwrasSim) -> dict[str, Any]:
        horiz_dist = math.hypot(float(sim.pos[0] - self._lz_pos[0]), float(sim.pos[1] - self._lz_pos[1]))
        surv_pts = 25.0 * min(1.0, self._post_fault_s / 6.0)
        lz_factor = 1.0 if horiz_dist <= self.LZ_RADIUS else math.exp(-(horiz_dist - self.LZ_RADIUS) / 80.0)

        if sim.landed and self._fault_injected:
            touchdown_pts = 55.0
            lz_pts = 20.0 * lz_factor
        elif sim.crashed and self._fault_injected:
            roll, pitch, _ = sim.euler
            sink = max(0.0, -float(sim.vel[2]))
            gspd = math.hypot(float(sim.vel[0]), float(sim.vel[1]))
            gentle = (
                math.exp(-max(0.0, sink - sim.params.land_max_sink) / 2.5)
                * math.exp(-max(0.0, abs(roll) - sim.params.land_max_bank) / 0.45)
                * math.exp(-max(0.0, gspd - sim.params.land_max_speed) / 8.0)
            )
            touchdown_pts = 22.0 * gentle
            lz_pts = 8.0 * lz_factor * gentle
        else:
            # Still airborne when time ran out: survived engine failure, partial approach credit
            touchdown_pts = 15.0 * math.exp(-float(sim.pos[2]) / 25.0)
            lz_pts = 10.0 * lz_factor

        score = surv_pts + touchdown_pts + lz_pts
        success = bool(sim.landed and self._fault_injected and horiz_dist <= self.LZ_RADIUS)
        return {
            "score": float(np.clip(score, 0.0, 100.0)),
            "success": success,
            "landed": bool(sim.landed),
            "lz_dist_m": float(horiz_dist),
            "failed_motor": "left" if self._failed_side == 0 else "right",
            "post_fault_s": float(self._post_fault_s),
            "stall_frac": float(self._stall_steps / max(1, self._total_steps)),
            "camera_visible_frac": float(self._cam_visible_steps / max(1, self._total_steps)),
        }

    def export_metadata(self) -> dict[str, Any]:
        return {
            "task": self.name,
            "fail_time": self.FAIL_TIME,
            "failed_motor": "left" if self._failed_side == 0 else "right",
            "lz_pos": self._lz_pos.round(2).tolist(),
            "lz_radius": self.LZ_RADIUS,
            "camera_frames": self._cam_log,
        }


# --------------------------------------------------------------------------
# Factory: Always returns the exact canonical benchmark AwrasEnv
# --------------------------------------------------------------------------
def make_env(task_name: str, randomize: bool = True) -> AwrasEnv:
    """Create the canonical frozen benchmark environment for ``task_name``.

    Always uses control_mode="direct" and realistic noisy/delayed sensors.
    """
    rand = DomainRandomization() if randomize else None
    if task_name == "catapult_cruise_wind":
        return AwrasEnv(
            task=CatapultCruiseWindTask(),
            control_mode="direct",
            params=AwrasParams(),
            wind=WindParams.level(2),
            randomization=rand,
            sensors=SensorParams(),
        )
    if task_name == "visual_gate_slalom":
        return AwrasEnv(
            task=VisualGateSlalomTask(),
            control_mode="direct",
            params=AwrasParams(),
            wind=WindParams.level(1),
            randomization=rand,
            sensors=SensorParams(),
        )
    if task_name == "visual_intercept":
        return AwrasEnv(
            task=VisualInterceptTask(),
            control_mode="direct",
            params=AwrasParams(),
            wind=WindParams.level(2),
            randomization=rand,
            sensors=SensorParams.as_built(),   # Real AWRAS 1.3: NO GPS, NO airspeed!
        )
    if task_name == "engine_out_belly_landing":
        return AwrasEnv(
            task=EngineOutBellyLandingTask(),
            control_mode="direct",
            params=AwrasParams(),
            wind=WindParams.level(3),
            randomization=rand,
            sensors=SensorParams(),
        )
    raise ValueError(f"Unknown benchmark task {task_name!r}. Valid: {BENCHMARK_TASKS}")
