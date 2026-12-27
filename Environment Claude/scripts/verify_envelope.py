"""Fly AWRAS through its envelope and compare with the specification.

    python scripts/verify_envelope.py        (exit code 1 if anything is out of range)
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from awras_sim import AwrasEnv, AwrasParams, FreeFlightTask, WindParams, compute_trim  # noqa: E402
from awras_sim.params import DEG  # noqa: E402
from awras_sim.physics import N_STATE, OMEGA, QUAT, VEL, derivatives, longitudinal_coefficients  # noqa: E402

P = AwrasParams()
failures = 0


def check(label: str, value: float, lo: float, hi: float, unit: str = "", target: str = "") -> None:
    global failures
    ok = lo <= value <= hi
    failures += not ok
    print(f"  {'ok  ' if ok else 'FAIL'}  {label:<44}{value:>9.2f} {unit:<6} {target}")


def fresh(mode: str = "direct", seconds: float = 60.0, **kw) -> AwrasEnv:
    env = AwrasEnv(FreeFlightTask(max_seconds=seconds), control_mode=mode, **kw)
    env.reset(seed=0)
    return env


def fly(env: AwrasEnv, policy, seconds: float) -> dict[str, np.ndarray]:
    """policy(sim) -> action. Returns time histories."""
    rows = []
    for _ in range(round(seconds / env.dt)):
        _, _, done, _, _ = env.step(policy(env.sim))
        s = env.sim
        rows.append((s.t, s.pos[2], s.airspeed, s.alpha, *s.euler, *s.omega, s.load_factor))
        if done:
            break
    a = np.array(rows).T
    return dict(zip(("t", "z", "V", "alpha", "roll", "pitch", "yaw", "wx", "wy", "wz", "nz"), a))


def modes(speed: float) -> list[complex]:
    """Eigenvalues of the rigid-body motion, linearised about trim."""
    env = fresh()
    env.sim.reset(airspeed=speed)
    x0, tr = env.sim.x, env.sim.trim
    u = (tr.elevator, tr.elevator, tr.throttle, tr.throttle)
    J = np.empty((N_STATE, N_STATE))
    for k, h in enumerate(np.eye(N_STATE) * 1e-6):
        J[:, k] = (derivatives(P, x0 + h, u, (0, 0, 0)) - derivatives(P, x0 - h, u, (0, 0, 0))) / 2e-6
    i = np.r_[VEL, QUAT, OMEGA]
    return [e for e in np.linalg.eigvals(J[np.ix_(i, i)]) if e.imag >= 0 and abs(e) > 1e-3]


print("\nAWRAS flight envelope\n\nLift and trim")
polar = np.array([longitudinal_coefficients(P, a * DEG)[0] for a in np.arange(0, 30, 0.1)])
check("wing CL_max", polar.max(), 0.90, 1.02, "", "0.92 trimmed, plus trim loss")
check("alpha at CL_max", polar.argmax() / 10, 12, 17, "deg", "~13, see params.py")
speeds = np.arange(8, 14, 0.05)
v_stall = next(v for v in speeds if compute_trim(P, v).converged)
CL_trim = 2 * P.weight / (P.rho * v_stall ** 2 * P.S)
check("minimum level-flight speed (V_stall)", v_stall, 9, 11, "m/s", "~9.9")
check("trimmed CL_max", CL_trim, 0.85, 0.99, "", "~0.92")
check("cruise throttle at 15 m/s", 100 * compute_trim(P, 15).throttle, 30, 40, "%", "30-40")
v_max = max(v for v in np.arange(25, 40, 0.1) if (t := compute_trim(P, v)).converged and t.throttle < 1.0)
check("top level speed (V_max)", v_max, 32, 35, "m/s", "~33")

print("\nHands-off, direct mode, 16 m/s")
env = fresh()
h = fly(env, lambda s: env.trim_action, 20)
five = h["t"] <= 5
check("altitude drift, 5 s", np.abs(h["z"][five] - 40).max(), 0, 1, "m", "< 1")
check("altitude drift, 20 s", np.abs(h["z"] - 40).max(), 0, 1, "m")
check("airspeed error, 5 s", np.abs(h["V"][five] - 16).max(), 0, 1, "m/s", "15-17")

print("\nHandling, direct mode")
trim = env.sim.trim
env = fresh()
h = fly(env, lambda s: (1, 0, trim.throttle), 1.0)
check("full-stick roll rate at 16 m/s", h["wx"].max() / DEG, 200, 450, "deg/s")
check("time to 45 deg bank", h["t"][np.argmax(h["roll"] > 45 * DEG)], 0.1, 0.4, "s")
env = fresh()
h = fly(env, lambda s: (0, 0.5, 0.7), 1.0)
check("half-stick pull: peak load factor", h["nz"].max(), 1.5, 5, "g")
check("half-stick pull: height gained in 1 s", h["z"][-1] - 40, 0.5, 10, "m")
env = fresh()
h = fly(env, lambda s: (0, -0.02 * (s.airspeed - 16) - 0.02 * s.vel[2] - 0.02 * (s.pos[2] - 40), 1), 12)
check("full throttle, 12 s, level: airspeed", h["V"][-1], 28, 36, "m/s", "> 28")
env = fresh()
env.sim.reset(position=(0, 0, 2.0), airspeed=12.0)
h = fly(env, lambda s: (0, 0.12, 1), 3)
check("12 m/s launch, full throttle: lowest point", h["z"].min(), 0.5, 2.1, "m", "launched at 2 m")
check("12 m/s launch: height after 3 s", h["z"][-1], 5, 60, "m")
for v in (12, 16, 25):
    ev = modes(v)
    osc = sorted((e for e in ev if e.imag > 0), key=abs)
    names = ("phugoid", "Dutch roll", "short period") if len(osc) == 3 else [""] * len(osc)
    print(f"        {v} m/s: " + "   ".join(f"{n} {abs(e)/2/math.pi:.2f} Hz, damping {-e.real/abs(e):.2f}" for n, e in zip(names, osc)))
check("fastest divergence at 16 m/s (spiral)", max(e.real for e in modes(16)), -5, 0.12, "1/s", "slow or none")

print("\nStall: throttle closed, full back stick for 6 s, then released")
env = fresh()
h = fly(env, lambda s: (0, 1, 0), 6)
check("peak angle of attack", h["alpha"].max() / DEG, 13, 60, "deg")
check("height lost", 40 - h["z"][-1], 1, 40, "m")
if not env.sim.crashed:
    env.sim.x[2] = 120.0
    h = fly(env, lambda s: (0, 0, trim.throttle), 12)
    check("airspeed 12 s after release", h["V"][-1], 13, 20, "m/s", "recovers alone")

print("\nINAV angle mode")
env = fresh("inav_angle")
h = fly(env, lambda s: (1, 0, 0.45), 4)
bank = h["roll"] / DEG
check("bank with full roll stick", bank[-1], 42, 48, "deg", "45")
check("overshoot", bank.max() - 45, -5, 5, "deg")
check("time to 40 deg", h["t"][np.argmax(bank > 40)], 0.1, 0.9, "s")
check("height change in a 4 s banked turn", h["z"][-1] - 40, -8, 8, "m")
env = fresh("inav_angle")
h = fly(env, lambda s: (0, 1, 1), 3)
check("pitch with full back stick", h["pitch"][-1] / DEG, 27, 40, "deg", "30 + cruise attitude")
env = fresh("inav_angle", wind=WindParams.level(3))
h = fly(env, lambda s: (0, 0, 0.42), 40)
check("strong wind, hands off: worst bank", np.abs(h["roll"]).max() / DEG, 0, 25, "deg")

print("\nRobustness: 200 random violent flights, wind on")
rng, worst, crashes = np.random.default_rng(1), 0.0, 0
env = fresh(wind=WindParams.level(3))
for k in range(200):
    env.reset(seed=k)
    env.sim.x[QUAT] = (q := rng.normal(size=4)) / np.linalg.norm(q)
    env.sim.x[VEL], env.sim.x[OMEGA], env.sim.x[2] = rng.normal(0, 20, 3), rng.normal(0, 12, 3), 150.0
    a = rng.uniform((-1, -1, 0), (1, 1, 1))
    for i in range(500):
        if i % 25 == 0:
            a = rng.uniform((-1, -1, 0), (1, 1, 1))
        obs, _, done, _, _ = env.step(a)
        if not np.isfinite(obs).all():
            worst = math.inf
        worst = max(worst, float(np.abs(obs[13:16]).max()), float(obs[16]) / 4)
        if done:
            crashes += 1
            break
check("largest body rate seen", worst, 0, 100, "rad/s", "finite")

env = fresh(seconds=1e9)
a, n = env.trim_action, 20000
t0 = time.perf_counter()
for _ in range(n):
    env.step(a)
sps = n / (time.perf_counter() - t0)
print("\nSpeed, one environment")
check("env.step() per second", sps, 5000, 1e9, "/s", "> 5000")
print(f"\n{'ALL CHECKS PASSED' if not failures else f'{failures} CHECK(S) FAILED'}\n")
sys.exit(bool(failures))
