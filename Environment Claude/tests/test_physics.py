"""Run with ``pytest -s`` to see the measured numbers."""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from awras_sim import (AwrasEnv, AwrasParams, AwrasSim, DomainRandomization, FreeFlightTask,  # noqa: E402
                       LaunchParams, Recorder, SensorParams, Start, Task, WindParams, compute_trim, load_replay)
from awras_sim.physics import (ELEVON, euler_from_quat, longitudinal_coefficients, mix_elevons,  # noqa: E402
                               quat_from_euler, rotation_matrix)

DEG = math.pi / 180


@pytest.fixture
def env() -> AwrasEnv:
    e = AwrasEnv()
    e.reset(seed=0)
    return e


def run(env: AwrasEnv, action, seconds: float) -> np.ndarray:
    """Hold an action (or follow a policy); return the stacked observations."""
    out = []
    for _ in range(round(seconds / env.dt)):
        obs, _, done, _, _ = env.step(action(env.sim) if callable(action) else action)
        out.append(obs)
        if done:
            break
    return np.array(out)


# 1. Trim ------------------------------------------------------------------
@pytest.mark.parametrize("mode", ["direct", "inav_angle"])
def test_trimmed_flight_holds_altitude_and_speed(env, mode):
    env.set_control_mode(mode)
    obs = run(env, env.trim_action, 5.0)
    assert np.abs(obs[:, 2] - 40.0).max() < 1.0
    assert obs[:, 16].min() > 15.0 and obs[:, 16].max() < 17.0


def test_trim_is_stable_after_a_disturbance(env):
    env.sim.x[12] += 0.3
    env.sim.x[11] += 0.5
    obs = run(env, env.trim_action, 10.0)
    assert np.abs(obs[-1, 13:16]).max() < 0.1
    assert abs(euler_from_quat(obs[-1, 9:13])[0]) < 20 * DEG


def test_cruise_throttle():
    assert 0.30 <= compute_trim(AwrasParams(), 15.0).throttle <= 0.40


# 2. Stall -----------------------------------------------------------------
def test_stall_speed():
    p = AwrasParams()
    v_stall = next(v for v in np.arange(7.0, 14.0, 0.05) if compute_trim(p, v).converged)
    print(f"\nV_stall = {v_stall:.2f} m/s")
    assert 9.0 <= v_stall <= 11.0


def test_decelerating_stall_loses_height_gracefully(env):
    """Throttle closed, hold altitude with elevator until the wing gives up."""
    speeds, pitch = [], 0.0
    for _ in range(1000):
        s = env.sim
        pitch = float(np.clip(pitch + 0.02 * (0.5 * (40 - s.pos[2]) - s.vel[2]) * 0.5, -1, 1))
        obs, *_ = env.step(np.array([0, pitch, 0]))
        assert np.isfinite(obs).all()
        speeds.append(obs[16])
        if s.pos[2] < 38.0:
            break
    print(f"\naltitude lost below {speeds[-1]:.1f} m/s, minimum {min(speeds):.1f} m/s")
    assert env.sim.pos[2] < 38.0, "never stalled"
    assert 8.5 < min(speeds) < 11.5
    env.sim.x[2] = 80.0
    obs = run(env, np.array([0, 0, 0.4]), 10.0)                # release: recovers by itself
    assert obs[-1, 16] > 12.0 and abs(obs[-1, 17]) < 13 * DEG


@pytest.mark.parametrize("alpha_deg", [-180, -90, -45, -20, 0, 13, 20, 45, 90, 135, 180])
def test_aero_is_bounded_at_any_alpha(alpha_deg):
    CL, CD, Cm, sep = longitudinal_coefficients(AwrasParams(), alpha_deg * DEG)
    assert abs(CL) < 1.1 and 0.0 < CD < 1.5 and abs(Cm) < 0.6 and 0.0 <= sep <= 1.0


def test_violent_states_never_blow_up():
    env, rng = AwrasEnv(wind=WindParams.level(3)), np.random.default_rng(3)
    for k in range(30):
        env.reset(seed=k)
        q = rng.normal(size=4)
        env.sim.x[6:10] = q / np.linalg.norm(q)
        env.sim.x[3:6], env.sim.x[10:13], env.sim.x[2] = rng.normal(0, 20, 3), rng.normal(0, 12, 3), 150.0
        for _ in range(250):
            obs, _, done, _, _ = env.step(rng.uniform((-1, -1, 0), (1, 1, 1)))
            assert np.isfinite(obs).all() and np.abs(obs[13:16]).max() < 100.0
            if done:
                break


# 3. Control response ------------------------------------------------------
@pytest.mark.parametrize("cmd", [0.4, -0.4])
def test_roll_banks_the_commanded_way(env, cmd):
    y0 = env.sim.pos[1]
    run(env, np.array([cmd, 0, env.sim.trim.throttle]), 0.4)
    roll, _, _ = env.sim.euler
    assert roll * cmd > 0 and abs(roll) > 10 * DEG
    assert env.sim.omega[0] * cmd > 0
    left, right = env.sim.elevons
    assert (left - right) * cmd > 0                            # left trailing edge down rolls right
    run(env, np.array([0, 0.1, 0.5]), 2.0)
    assert (env.sim.pos[1] - y0) * cmd < 0                     # facing East, right is South (-y)


def test_pitch_up_raises_alpha_and_climbs(env):
    a0 = env.sim.alpha
    obs = run(env, np.array([0, 0.4, 0.7]), 1.0)
    assert obs[:15, 17].max() > a0 + 2 * DEG
    assert obs[-1, 2] > 41.0
    assert env.sim.euler[1] > 5 * DEG


def test_full_throttle_speed(env):
    level = lambda s: np.array([0, np.clip(-0.02 * ((s.airspeed - 16) + s.vel[2] + (s.pos[2] - 40)), -1, 1), 1])
    obs = run(env, level, 12.0)
    print(f"\nV_max = {obs[-1, 16]:.1f} m/s")
    assert 28.0 < obs[-1, 16] < 36.0


def test_inav_angle_limits(env):
    env.set_control_mode("inav_angle")
    run(env, np.array([1, 0, 0.45]), 3.0)
    assert env.sim.euler[0] / DEG == pytest.approx(45, abs=3)
    env.reset(seed=0)
    run(env, np.array([0, 1, 1.0]), 2.5)
    assert (env.sim.euler[1] - env.sim.trim.alpha) / DEG == pytest.approx(30, abs=4)


def test_motor_failure_yaws_towards_the_dead_motor():
    env = AwrasEnv(params=AwrasParams().with_(motor_health=(0.0, 1.0)))
    env.reset(seed=0)
    run(env, np.array([0, 0, 0.6]), 0.4)
    assert env.sim.omega[2] > 0                                # right motor alone pushes the nose left


# 4. Ground ----------------------------------------------------------------
def test_ground_collision_terminates(env):
    env.sim.x[2] = 5.0
    for _ in range(500):
        obs, _, terminated, truncated, info = env.step(np.array([0, -0.6, 0.2]))
        if terminated:
            break
    assert terminated and not truncated and info["crashed"]
    assert obs[2] < 0.5 and np.isfinite(obs).all()             # the nose or a wingtip may touch first
    x = env.sim.x.copy()
    env.sim.step(0, 0, 1)
    assert np.array_equal(x, env.sim.x)                        # a crashed aircraft stays put


# 5. Determinism -----------------------------------------------------------
def test_determinism_is_bitwise():
    def rollout(seed: int) -> np.ndarray:
        env = AwrasEnv(wind=WindParams.level(2), randomization=DomainRandomization())
        first, _ = env.reset(seed=seed)
        rng = np.random.default_rng(99)
        states = [env.sim.x.copy()]
        for _ in range(400):
            env.step(rng.uniform((-0.4, -0.2, 0.2), (0.4, 0.4, 0.8)))
            states.append(env.sim.x.copy())
        return np.array(states)

    a, b, c = rollout(7), rollout(7), rollout(8)
    assert a.tobytes() == b.tobytes()
    assert a.tobytes() != c.tobytes()


# 6. Speed -----------------------------------------------------------------
def test_headless_speed():
    env = AwrasEnv(FreeFlightTask(max_seconds=1e9))
    env.reset(seed=0)
    action, n = env.trim_action, 10_000
    t0 = time.perf_counter()
    for _ in range(n):
        env.step(action)
    rate = n / (time.perf_counter() - t0)
    print(f"\n{rate:,.0f} env steps/s ({rate * env.SUBSTEPS:,.0f} physics steps/s, {rate * env.dt:,.0f}x real time)")
    assert rate > 5_000


# Interfaces ---------------------------------------------------------------
def test_frames_and_mixer():
    R = rotation_matrix(quat_from_euler(0.0, 20 * DEG, 0.0))
    assert R[2, 0] > 0                                         # pitch up: nose points up
    R = rotation_matrix(quat_from_euler(30 * DEG, 0.0, 0.0))
    assert R[2, 1] > 0                                         # roll right: left wing goes up
    for e in ((0.3, -0.2, 1.0), (-1.0, 0.7, -2.5)):
        assert euler_from_quat(quat_from_euler(*e)) == pytest.approx(e)
    p = AwrasParams()
    left, right = mix_elevons(p, p.elevon_max, -p.elevon_max)
    assert abs(left) <= p.elevon_max and abs(right) <= p.elevon_max


def test_gymnasium_api_and_task_plugin():
    check_env(AwrasEnv(), skip_render_check=True)

    class ReachEast(Task):
        name, goal_dim, max_seconds = "reach_east", 3, 20.0
        goal = np.array([60.0, 0.0, 40.0])

        def goal_obs(self, sim: AwrasSim) -> np.ndarray:
            return (self.goal - sim.pos).astype(np.float32)

        def step(self, sim, action, dt):
            hit = float(np.linalg.norm(self.goal - sim.pos)) < 3.0
            return float(hit), hit, {"hit": hit}

    env = AwrasEnv(ReachEast())
    obs, _ = env.reset(seed=0)
    assert obs.shape == env.observation_space.shape == (25,) and obs.dtype == np.float32
    for _ in range(300):
        _, reward, terminated, truncated, info = env.step(env.trim_action)
        if terminated:
            break
    assert info["hit"] and reward == 1.0 and not info["crashed"]


def test_truncation_and_servo_limits():
    env = AwrasEnv(FreeFlightTask(max_seconds=1.0))
    env.reset(seed=0)
    ends = [env.step(np.array([1, 1, 0.5]))[3] for _ in range(50)]
    assert ends[-1] and not any(ends[:-1])
    assert np.abs(env.sim.x[ELEVON]).max() <= env.sim.params.elevon_max + 1e-9


def test_replay_round_trip(tmp_path, env):
    rec = Recorder("../evil name", pilot="test")
    for _ in range(20):
        env.step(env.trim_action)
        rec.add(env.sim, env.trim_action)
    path = rec.save(tmp_path)
    assert path.parent == tmp_path and rec.save(tmp_path) != path
    data = load_replay(path)
    assert len(data["frames"]) == 20 and len(data["frames"][0]) == len(data["columns"])


# Launch, landing, stall, propulsion ---------------------------------------
def fly_launch(launch: LaunchParams, throttle: float, seconds: float = 5.0) -> AwrasEnv:
    env = AwrasEnv(FreeFlightTask(start=Start(launch=launch)))
    env.reset(seed=0)
    run(env, np.array([0, 0, throttle]), seconds)
    return env


def test_catapult_launch_flies_away():
    env = AwrasEnv(FreeFlightTask(start=Start(launch=LaunchParams.catapult())))
    env.reset(seed=0)
    assert env.sim.on_rail and env.sim.airspeed == 0.0
    run(env, np.array([0, 0, 1.0]), 3.0)
    assert not env.sim.ended and not env.sim.on_rail and env.sim.pos[2] > 5.0


def test_weak_launches_fail_like_the_real_ones():
    """AWRAS 1.2: hand throws below full throttle never reached flying speed."""
    assert fly_launch(LaunchParams.hand(), 0.6).sim.crashed
    assert fly_launch(LaunchParams.catapult(), 0.0).sim.crashed


@pytest.mark.parametrize("sink,bank,landed", [(0.8, 0.0, True), (4.0, 0.0, False), (0.8, 30.0, False)])
def test_belly_landing(env, sink, bank, landed):
    env.sim.x[2] = 0.35
    env.sim.x[3:6] = 13.0, 0.0, -sink
    env.sim.x[6:10] = quat_from_euler(bank * DEG, 4 * DEG, 0.0)
    for _ in range(60):
        _, _, terminated, _, info = env.step(np.array([0, 0, 0.0]))
        if terminated:
            break
    assert terminated and info["landed"] == landed and info["crashed"] != landed


def test_a_wing_drops_in_a_deep_stall_and_recovers():
    side = set()
    for seed in range(8):
        env = AwrasEnv()
        env.reset(seed=seed)
        env.sim.x[2] = 150.0
        run(env, np.array([0, 1.0, 0.0]), 5.0)
        roll = env.sim.euler[0]
        side.add(roll > 0)
        env.set_control_mode("inav_angle")                      # let go: angle mode rights it
        obs = run(env, np.array([0, 0, 0.45]), 5.0)
        assert not env.sim.ended and abs(euler_from_quat(obs[-1, 9:13])[0]) < 10 * DEG
    assert side == {True, False}, "should not always drop the same wing"


def test_prop_torque_cancels_unless_unbalanced():
    def roll_after(**changes) -> float:
        env = AwrasEnv(params=AwrasParams().with_(stall_asymmetry=0.0, **changes))
        env.reset(seed=0)
        run(env, np.array([0, 0, 1.0]), 0.6)
        return env.sim.euler[0] / DEG

    assert abs(roll_after()) < 0.1
    assert roll_after(prop_spin=(1.0, 1.0)) < -5.0              # clockwise props roll the airframe left


def test_servo_speed_limit(env):
    before = env.sim.elevons.copy()
    env.sim.step(0.4, 0.0, 0.4)
    assert np.abs(env.sim.elevons - before).max() <= env.sim.params.servo_rate * env.sim.params.dt + 1e-9


# Sensors ------------------------------------------------------------------
def test_sensors_are_noisy_delayed_and_reproducible():
    def rollout(sensors: SensorParams | None, seed: int = 5) -> np.ndarray:
        env = AwrasEnv(sensors=sensors)
        first, _ = env.reset(seed=seed)
        return np.vstack([first, run(env, np.array([0.2, 0.1, 0.5]), 4.0)])

    true, a, b = rollout(None), rollout(SensorParams()), rollout(SensorParams())
    assert a.tobytes() == b.tobytes() and a.tobytes() != rollout(SensorParams(), 6).tobytes()
    assert 0.05 < np.abs(a[20:, 16] - true[20:, 16]).mean() < 2.0
    quiet = SensorParams(gps_period_steps=1, **{k: 0.0 for k in SensorParams.__dataclass_fields__
                                                if k not in ("gps", "airspeed", "delay_steps", "gps_period_steps")})
    late = rollout(quiet)
    assert late[12:, 13:16] == pytest.approx(true[10:-2, 13:16], abs=1e-5)       # exactly two steps late


def test_as_built_sensors_hide_what_the_real_plane_lacks():
    env = AwrasEnv(sensors=SensorParams.as_built())
    env.reset(seed=0)
    obs = run(env, env.trim_action, 2.0)
    assert not obs[:, [0, 1, 3, 4, 6, 7, 8, 16, 17, 18]].any()
    assert abs(obs[-1, 2] - env.sim.pos[2]) < 3.0 and obs[:, 13:16].any()
