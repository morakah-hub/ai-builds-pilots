"""Gymnasium wrapper: ``AwrasEnv`` runs the 100 Hz physics at a 50 Hz control rate.

Action ``[roll_cmd, pitch_cmd, throttle_cmd]`` in ``Box([-1, -1, 0], [1, 1, 1])``

* roll_cmd  + rolls right, pitch_cmd + pitches up, throttle 0..1
* ``control_mode="direct"``      sticks move the elevons (neutral stick = trim)
* ``control_mode="inav_angle"``  sticks command bank (+-45 deg) and pitch
  (+-30 deg), flown by an INAV-style angle -> rate -> elevon loop

Observation, float32, ``[22 + task.goal_dim]``:

    index   content                                        unit
    0:3     position, world ENU                            m
    3:6     ground velocity, world ENU                     m/s
    6:9     ground velocity, body (forward, left, up)      m/s
    9:13    attitude quaternion (w, x, y, z), body->world  -
    13:16   body rates, FLU right-hand rule                rad/s
            (x + rolls right, y + nose DOWN, z + nose LEFT)
    16      airspeed                                       m/s
    17      angle of attack                                rad
    18      sideslip (+ wind from the right)               rad
    19:21   elevon deflection L, R (trailing edge down +)  rad
    21      spooled throttle, mean of both motors          0..1
    22:     task goal observation

Perfect, instant observations are the default. ``sensors=SensorParams()`` adds
noise, bias, delay and 10 Hz GPS; ``SensorParams.as_built()`` also removes GPS and
airspeed, as on the real 1.3. What is not measured reads zero (0:2, 3:5, 6:9,
17, 18 without GPS; 16 without an airspeed sensor), and 19:22 are then the
commands, because hobby servos and ESCs report nothing back.
"""
from __future__ import annotations

import math
from typing import Any

import gymnasium as gym
import numpy as np

from .params import DEG, AwrasParams, DomainRandomization, SensorParams, WindParams
from .physics import AwrasSim, Trim, euler_from_quat
from .sensors import Sensors
from .tasks import FreeFlightTask, Task

CONTROL_MODES = ("direct", "inav_angle")
BASE_OBS_DIM = 22


def direct_control(p: AwrasParams, trim: Trim, roll: float, pitch: float) -> tuple[float, float]:
    """Stick -> (aileron, elevator) in rad, centred on trim like a trimmed RC plane."""
    return roll * p.aileron_throw, trim.elevator - pitch * p.elevator_throw


class InavAngleLoop:
    """INAV-style ANGLE mode: P on attitude, PI plus feed-forward on body rate.

    Gains are for this model, not a copy of the flight controller's PIDs.
    """

    MAX_ROLL, MAX_PITCH = 45.0 * DEG, 30.0 * DEG
    MAX_ROLL_RATE, MAX_PITCH_RATE = 220.0 * DEG, 120.0 * DEG
    LEVEL_P_ROLL, LEVEL_P_PITCH = 6.0, 5.0              # rate setpoint per rad of angle error
    FF_ROLL, P_ROLL, I_ROLL = 0.040, 0.030, 0.04        # aileron, rad per rad/s
    FF_PITCH, P_PITCH, I_PITCH = 0.060, 0.070, 0.55     # elevator, rad per rad/s
    V_REF = 16.0                                        # gains fall with (V_REF / V)^2, like TPA

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._i_roll = self._i_pitch = 0.0

    def __call__(self, sim: AwrasSim, roll_cmd: float, pitch_cmd: float) -> tuple[float, float]:
        p, dt = sim.params, sim.params.dt
        roll, pitch, _ = euler_from_quat(sim.quat)
        wx, wy, wz = sim.omega.tolist()
        level = sim.trim.alpha                          # "level" means cruise attitude

        def limit(v: float, m: float) -> float:
            return max(-m, min(m, v))

        roll_rate = limit(self.LEVEL_P_ROLL * (roll_cmd * self.MAX_ROLL - roll), self.MAX_ROLL_RATE)
        pitch_rate = limit(self.LEVEL_P_PITCH * (level + pitch_cmd * self.MAX_PITCH - pitch), self.MAX_PITCH_RATE)
        # Pull enough to hold the pitch angle in a coordinated turn
        cr = max(0.35, math.cos(roll))
        pitch_rate += p.g * math.sin(roll) ** 2 / (cr * max(sim.airspeed, 8.0)) if abs(roll) < 1.3 else 0.0
        roll_err, pitch_err = roll_rate - wx, pitch_rate + wy
        self._i_roll = limit(self._i_roll + self.I_ROLL * roll_err * dt, 6.0 * DEG)
        self._i_pitch = limit(self._i_pitch + self.I_PITCH * pitch_err * dt, 15.0 * DEG)
        k = limit((self.V_REF / max(sim.airspeed, 8.0)) ** 2, 2.0)
        aileron = k * (self.FF_ROLL * roll_rate + self.P_ROLL * roll_err) + self._i_roll
        nose_up = k * (self.FF_PITCH * pitch_rate + self.P_PITCH * pitch_err) + self._i_pitch
        return limit(aileron, p.elevon_max), limit(sim.trim.elevator - nose_up, p.elevon_max)


class AwrasEnv(gym.Env):
    metadata = {"render_modes": [], "render_fps": 50}
    SUBSTEPS = 2

    def __init__(self, task: Task | None = None, control_mode: str = "direct",
                 params: AwrasParams | None = None, wind: WindParams | None = None,
                 randomization: DomainRandomization | None = None, sensors: SensorParams | None = None):
        self.task = task or FreeFlightTask()
        self.set_control_mode(control_mode)
        self.base_params = params or AwrasParams()
        self.randomization = randomization
        self.sim = AwrasSim(self.base_params, wind)
        self.sensors = Sensors(sensors) if sensors is not None else None
        self.dt = self.SUBSTEPS * self.base_params.dt
        self._angle_loop = InavAngleLoop()
        self._max_steps = round(self.task.max_seconds / self.dt)
        self._steps = 0
        self.action_space = gym.spaces.Box(np.array([-1, -1, 0], np.float32), np.array([1, 1, 1], np.float32))
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (BASE_OBS_DIM + self.task.goal_dim,), np.float32)

    def set_control_mode(self, mode: str) -> None:
        if mode not in CONTROL_MODES:
            raise ValueError(f"control_mode must be one of {CONTROL_MODES}, got {mode!r}")
        if mode != getattr(self, "control_mode", None) and hasattr(self, "_angle_loop"):
            self._angle_loop.reset()
        self.control_mode = mode

    @property
    def trim_action(self) -> np.ndarray:
        """Hands off the stick, throttle at the trimmed setting."""
        return np.array((0.0, 0.0, self.sim.trim.throttle), dtype=np.float32)

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        rng = self.np_random
        if self.randomization is not None:
            self.sim.params = self.randomization.sample(self.base_params, rng)
        start = self.task.reset(rng)
        self.sim.reset(rng, start.position, start.yaw, start.airspeed, start.launch)
        if self.sensors is not None:
            self.sensors.reset(self.sim, rng)
        self._angle_loop.reset()
        self._steps = 0
        return self._obs(), {}

    def step(self, action):
        a = np.asarray(action, dtype=np.float64)
        roll, pitch, throttle = a.tolist()
        if not math.isfinite(roll + pitch + throttle):
            raise ValueError(f"non-finite action {a}")
        roll, pitch, throttle = max(-1.0, min(1.0, roll)), max(-1.0, min(1.0, pitch)), max(0.0, min(1.0, throttle))
        sim = self.sim
        for _ in range(self.SUBSTEPS):
            if self.control_mode == "direct":
                aileron, elevator = direct_control(sim.params, sim.trim, roll, pitch)
            else:
                aileron, elevator = self._angle_loop(sim, roll, pitch)
            if sim.step(aileron, elevator, throttle):
                break
        self._steps += 1
        if self.sensors is not None:
            self.sensors.update(sim)
        reward, task_done, info = self.task.step(sim, a, self.dt)
        info["crashed"], info["landed"] = sim.crashed, sim.landed
        return self._obs(), float(reward), sim.ended or task_done, self._steps >= self._max_steps, info

    def _obs(self) -> np.ndarray:
        s = self.sim if self.sensors is None else self.sensors.view
        obs = np.empty(BASE_OBS_DIM + self.task.goal_dim, dtype=np.float32)
        obs[0:3], obs[3:6], obs[6:9] = s.pos, s.vel, s.vel_body
        obs[9:13], obs[13:16] = s.quat, s.omega
        obs[16:19] = s.airspeed, s.alpha, s.beta
        obs[19:21] = s.elevons
        obs[21] = s.throttle_actual
        if self.task.goal_dim:
            obs[BASE_OBS_DIM:] = self.task.goal_obs(s)
        return obs
