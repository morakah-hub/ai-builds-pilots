"""Frozen MIT Sundai Hack #156 AWRAS Control-Systems Benchmark Suite.

DO NOT MODIFY during competitor training runs.
"""
from .camera import CameraConfig, CameraReading, NoseCamera
from .tasks import (
    BENCHMARK_TASKS,
    DEV_SEEDS,
    TEST_SEEDS,
    CatapultCruiseWindTask,
    EngineOutBellyLandingTask,
    VisualGateSlalomTask,
    VisualInterceptTask,
    make_env,
)

__all__ = [
    "BENCHMARK_TASKS",
    "DEV_SEEDS",
    "TEST_SEEDS",
    "CameraConfig",
    "CameraReading",
    "NoseCamera",
    "CatapultCruiseWindTask",
    "VisualGateSlalomTask",
    "VisualInterceptTask",
    "EngineOutBellyLandingTask",
    "make_env",
]
