"""Check the flight model against the one real AWRAS flight on video.

    python scripts/compare_launch_video.py        (needs scipy)

``TRACK`` is the aircraft's image position in 15 consecutive frames after
release, measured in AWRAS-1.2/images/AWRAS-3rd-Attempt.mp4: a hand throw from a
table, 30 fps, seen from the side. The script finds the release speed, throttle
and image scale with which the simulator best follows that path.

Limits: half a second of flight, no wind measurement, and the camera angle is
assumed to be exactly side-on. Good for a sanity check, not for tuning.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from awras_sim import AwrasParams  # noqa: E402
from awras_sim.params import DEG  # noqa: E402
from awras_sim.physics import (ELEVON, MOTOR, N_STATE, QUAT, VEL, derivatives, euler_from_quat,  # noqa: E402
                               propeller, quat_from_euler)

# x (px), y (px, down), nose-up angle (deg)
TRACK = np.array([
    (256.4, 421.9, 25), (244.0, 419.7, 26), (230.7, 418.3, 26), (216.8, 417.8, 26), (202.1, 417.9, 25),
    (186.6, 419.0, 24), (170.2, 420.8, 22), (153.6, 423.7, 19), (136.2, 427.6, 14), (118.3, 432.4, 9),
    (99.7, 438.6, 2), (80.9, 445.8, -5), (61.8, 454.4, -12), (42.4, 464.5, -17), (22.9, 475.9, -21)])
FPS, SUB = 30.0, 4
P = AwrasParams()


def fly(speed: float, climb: float, pitch_rate: float, pitch: float, throttle: float) -> np.ndarray:
    """Distance, height (m) and pitch (deg) at every video frame. Elevons neutral."""
    x = np.zeros(N_STATE)
    x[VEL] = speed * math.cos(climb), 0.0, speed * math.sin(climb)
    x[QUAT], x[11] = quat_from_euler(0.0, pitch, 0.0), -pitch_rate
    x[ELEVON], x[MOTOR] = 0.0, throttle
    f = lambda y: derivatives(P, y, (0.0, 0.0, throttle, throttle), (0.0, 0.0, 0.0))
    out, h = [], 1.0 / (FPS * SUB)
    for i in range((len(TRACK) - 1) * SUB + 1):
        if i % SUB == 0:
            out.append((x[0], x[2], euler_from_quat(x[QUAT])[1] / DEG))
        k1 = f(x); k2 = f(x + 0.5 * h * k1); k3 = f(x + 0.5 * h * k2); k4 = f(x + h * k3)
        x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return np.array(out)


def misfit(z: np.ndarray) -> np.ndarray:
    """Position error in px and pitch error in units of 2 deg."""
    s = fly(*z[:5])
    return np.r_[TRACK[0, 0] - z[5] * s[:, 0] - TRACK[:, 0], TRACK[0, 1] - z[5] * s[:, 1] - TRACK[:, 1],
                 (s[:, 2] - TRACK[:, 2]) / 2.0]


if __name__ == "__main__":
    fit = least_squares(misfit, (3.3, 0.2, 0.0, 0.44, 0.4, 120.0), x_scale=(1, 0.1, 1, 0.1, 0.1, 30),
                        bounds=((1, -0.5, -4, 0.2, 0, 80), (10, 0.8, 4, 0.7, 1, 160)))
    speed, climb, rate, pitch, throttle, scale = fit.x
    n, rms = len(TRACK), lambda v: float(np.sqrt(np.mean(v ** 2)))
    force = 2 * propeller(P, throttle, speed)[0]
    print(f"release: {speed:.1f} m/s, climbing {climb / DEG:.0f} deg, nose {pitch / DEG:.0f} deg up, image scale {scale:.0f} px/m")
    print(f"path error {rms(fit.fun[:2 * n]):.1f} px = {100 * rms(fit.fun[:2 * n]) / scale:.1f} cm rms, "
          f"pitch error {2 * rms(fit.fun[2 * n:]):.1f} deg rms, over {(n - 1) / FPS:.2f} s")
    print(f"thrust needed to match the video: {force:.1f} N  (the spec's full throttle gives "
          f"{2 * propeller(P, 1.0, speed)[0]:.1f} N at that speed)")
