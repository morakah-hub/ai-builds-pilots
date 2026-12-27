"""Benchmark tasks. A task owns the start state, goal observation, reward and
episode end. It never touches the physics.

To add one (waypoints, slalom, intercept, dogfight): subclass ``Task``, set
``goal_dim``, override what you need, then pass it to ``AwrasEnv(task=...)``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .params import LaunchParams
from .physics import AwrasSim
from .sensors import Measurement


@dataclass(frozen=True, slots=True)
class Start:
    """Initial condition: trimmed level flight, or a ``launch`` from the ground."""

    position: tuple[float, float, float] = (0.0, 0.0, 40.0)
    yaw: float = 0.0            # rad, counter-clockwise from East
    airspeed: float = 16.0      # the neutral stick is trimmed for this speed, launches included
    launch: LaunchParams | None = None


class Task:
    name: str = "base"
    goal_dim: int = 0           # length of goal_obs(), appended to the base observation
    max_seconds: float = 60.0   # the episode is truncated after this

    def reset(self, rng: np.random.Generator) -> Start:
        """Draw a new episode. All randomness must come from ``rng``."""
        return Start()

    def goal_obs(self, sim: AwrasSim | Measurement) -> np.ndarray:
        """Goal part of the observation. With sensors on, ``sim`` is the noisy
        measurement, so read only what it offers: pos, vel, vel_body, quat,
        omega, airspeed, alpha, beta, elevons, throttle_actual, t."""
        return np.zeros(self.goal_dim, dtype=np.float32)

    def step(self, sim: AwrasSim, action: np.ndarray, dt: float) -> tuple[float, bool, dict[str, Any]]:
        """Called once per control step. Returns (reward, task_terminated, info).

        Called with the true state. A crash or landing always ends the episode;
        check ``sim.crashed`` and ``sim.landed`` to price them in.
        """
        raise NotImplementedError


class FreeFlightTask(Task):
    """No objective: reward is the seconds survived."""

    name = "free_flight"

    def __init__(self, max_seconds: float = 60.0, start: Start | None = None):
        self.max_seconds = max_seconds
        self.start = start or Start()

    def reset(self, rng: np.random.Generator) -> Start:
        return self.start

    def step(self, sim: AwrasSim, action: np.ndarray, dt: float) -> tuple[float, bool, dict[str, Any]]:
        return (0.0 if sim.crashed else dt), False, {}
