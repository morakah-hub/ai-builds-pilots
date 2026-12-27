"""AWRAS 6-DOF rigid-body flight dynamics. No rendering, no RL, no I/O.

Frames
------
World   ENU: X = East, Y = North, Z = Up. The ground is the plane z = 0.
Body    FLU: x = forward, y = left, z = up, origin at the CG. The identity
        quaternion is wings level, facing East.
Quat    (w, x, y, z), rotates body vectors into the world frame.
Rates   ``omega`` is the body angular velocity in FLU, right-hand rule:
        omega_x > 0 rolls right, omega_y > 0 pitches nose DOWN,
        omega_z > 0 yaws nose LEFT.

Inside ``derivatives`` the aerodynamics use the textbook convention (p roll
right, q nose up, r nose right), so q = -omega_y and r = -omega_z.

Control signs
-------------
Elevon deflection is positive trailing edge DOWN. Elevator de = (L + R) / 2 and
aileron da = (L - R) / 2, so da > 0 rolls right and de < 0 pitches up.

State vector (17): pos 0:3, vel 3:6, quat 6:10, omega 10:13, elevons (L, R)
13:15, spooled throttle (L, R) 15:17.

Speed: state and RK4 arithmetic are NumPy arrays; the derivative itself uses
Python floats, because NumPy calls on 3-vectors are several times slower.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .params import AwrasParams, LaunchParams, WindParams

POS, VEL, QUAT, OMEGA = slice(0, 3), slice(3, 6), slice(6, 10), slice(10, 13)
ELEVON, MOTOR = slice(13, 15), slice(15, 17)
N_STATE = 17


# --------------------------------------------------------------------------
# Aerodynamics
# --------------------------------------------------------------------------
def longitudinal_coefficients(p: AwrasParams, alpha: float, stall_shift: float = 0.0) -> tuple[float, float, float, float]:
    """Static CL, CD, Cm (elevons neutral) and separated-flow fraction.

    Valid for every alpha in [-pi, pi]: an attached-flow model blends smoothly
    into a flat-plate model through a logistic separation fraction.
    """
    x = (abs(alpha) - p.alpha_sep - stall_shift) / p.sep_width
    sep = 1.0 if x > 40.0 else 0.0 if x < -40.0 else 1.0 / (1.0 + math.exp(-x))
    sa, ca = math.sin(alpha), math.cos(alpha)

    CL_att = p.CL_alpha * (alpha - p.alpha_0) * (1.0 - sep)       # faded before it can grow
    CL_plate = p.CL_sep * 2.0 * sa * ca
    CD_plate = p.CD_0 + p.CD_90 * sa * sa
    normal_plate = CL_plate * ca + CD_plate * sa

    CL = CL_att + sep * CL_plate
    CL_lin = max(-2.0, min(2.0, p.CL_alpha * (alpha - p.alpha_0)))  # drag keeps rising into the stall
    CD = (p.CD_0 + CL_lin * CL_lin / (math.pi * p.oswald * p.AR)) * (1.0 - sep) + sep * CD_plate
    Cm = p.Cm_0 * (1.0 - sep) - p.static_margin * CL_att + sep * p.Cm_sep * normal_plate
    return CL, CD, Cm, sep


def propeller(p: AwrasParams, throttle: float, airspeed: float) -> tuple[float, float, float]:
    """Thrust (N), shaft torque (N m) and speed (rad/s) of one healthy motor.

    Thrust and torque are never negative: windmilling drag is ignored.
    """
    if throttle <= 0.0:
        return 0.0, 0.0, 0.0
    n = min(throttle, 1.0) ** p.rpm_exponent
    advance = max(airspeed, 0.0) / p.V_pitch
    return (max(0.0, 0.5 * p.T_max_static * n * (n - advance)),
            max(0.0, p.prop_torque_max * n * (n - 0.6 * advance)),      # torque fades slower than thrust
            n * p.rpm_max * (2.0 * math.pi / 60.0))


def derivatives(p: AwrasParams, x: np.ndarray, u: tuple[float, float, float, float],
                wind: tuple[float, float, float], roll_gust: float = 0.0, stall_bias: float = 0.0,
                pull: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> np.ndarray:
    """Time derivative of the state.

    ``u`` = (elevon_L, elevon_R, throttle_L, throttle_R) commands; ``wind`` is
    the air's velocity in the world frame; ``roll_gust`` its rotation, rad/s;
    ``stall_bias`` > 0 makes the right wing stall first, rad; ``pull`` is an
    outside acceleration in the world frame (the launch bungee), m/s^2.
    """
    (_, _, _, vx, vy, vz, qw, qx, qy, qz, wx, wy, wz, eL, eR, mL, mR) = x.tolist()

    # Rotation matrix, body FLU -> world ENU
    r00 = 1 - 2 * (qy * qy + qz * qz); r01 = 2 * (qx * qy - qw * qz); r02 = 2 * (qx * qz + qw * qy)
    r10 = 2 * (qx * qy + qw * qz); r11 = 1 - 2 * (qx * qx + qz * qz); r12 = 2 * (qy * qz - qw * qx)
    r20 = 2 * (qx * qz - qw * qy); r21 = 2 * (qy * qz + qw * qx); r22 = 1 - 2 * (qx * qx + qy * qy)

    # Velocity relative to the air, body axes
    ax, ay, az = vx - wind[0], vy - wind[1], vz - wind[2]
    ub = r00 * ax + r10 * ay + r20 * az
    vb = r01 * ax + r11 * ay + r21 * az        # left +
    wb = r02 * ax + r12 * ay + r22 * az        # up +
    V = math.sqrt(ub * ub + vb * vb + wb * wb) + 1e-9
    alpha = math.atan2(-wb, ub)
    s_beta = -vb / V                           # sin(sideslip), + = wind from the right

    # Rates in the textbook sense, non-dimensionalised. The floor on V keeps the
    # damping terms finite at zero airspeed.
    half_v = 0.5 / max(V, 1.0)
    p_hat = (wx - roll_gust) * p.b * half_v
    q_hat = -wy * p.c * half_v
    r_hat = -wz * p.b * half_v

    # Two half-wings. Rolling right raises the right wing's angle of attack, which
    # gives roll damping in normal flight and autorotation (wing drop) in a stall.
    arm = p.half_wing_arm
    d_alpha = max(-0.8, min(0.8, 2.0 * arm * p_hat))
    CL_R, CD_R, Cm_R, sep_R = longitudinal_coefficients(p, alpha + d_alpha, -0.5 * stall_bias)
    CL_L, CD_L, Cm_L, sep_L = longitudinal_coefficients(p, alpha - d_alpha, 0.5 * stall_bias)
    CL, CD, Cm, sep = 0.5 * (CL_R + CL_L), 0.5 * (CD_R + CD_L), 0.5 * (Cm_R + Cm_L), 0.5 * (sep_R + sep_L)
    sa, ca = math.sin(alpha), math.cos(alpha)
    Cl_wing = 0.5 * arm * ((CL_L - CL_R) * ca + (CD_L - CD_R) * sa)
    Cn_wing = 0.5 * arm * ((CD_R - CD_L) * ca - (CL_R - CL_L) * sa) * max(sep_R, sep_L)
    grip = 1.0 - p.sep_control_loss * sep
    de = 0.5 * (eL + eR) * grip
    da = 0.5 * (eL - eR) * grip
    CL_att = CL * (1.0 - sep)                  # lift-dependent lateral terms fade in the stall
    CL += p.CL_de * de + p.CL_q * q_hat * (1.0 - sep)
    CD += p.CD_de * (eL * eL + eR * eR) * 0.5 + p.CD_beta * s_beta * s_beta
    CY = p.CY_beta * s_beta + p.CY_r * r_hat
    Cl = (Cl_wing + (p.Cl_beta_0 + p.Cl_beta_CL * CL_att) * s_beta
          + p.Cl_r_CL * CL_att * r_hat + p.Cl_da * da)
    Cm += p.Cm_de * de + p.Cm_q * q_hat
    Cn = Cn_wing + p.Cn_beta * s_beta + p.Cn_p_CL * CL_att * p_hat + p.Cn_r * r_hat + p.Cn_da * da

    # Forces, body FLU
    qS = 0.5 * p.rho * V * V * p.S
    c_beta = math.sqrt(max(0.0, 1.0 - s_beta * s_beta))
    T_L, Q_L, W_L = (v * p.motor_health[0] for v in propeller(p, mL, ub))
    T_R, Q_R, W_R = (v * p.motor_health[1] for v in propeller(p, mR, ub))
    fx = qS * (CL * sa - CD * ca * c_beta) + T_L + T_R
    fy = qS * (-CY + CD * s_beta)              # CY is + to the right, y is + to the left
    fz = qS * (CL * ca + CD * sa * c_beta)

    # Moments about FLU axes (the left motor pushes the nose right, which is -z),
    # with prop torque reaction and gyroscopic precession
    qSb = qS * p.b
    s_L, s_R = p.prop_spin
    H = p.prop_inertia * (s_L * W_L + s_R * W_R)
    mx = qSb * Cl - (s_L * Q_L + s_R * Q_R)
    my = -qS * p.c * Cm - wz * H
    mz = -qSb * Cn + (T_R - T_L) * p.y_motor + wy * H

    k = 1.0 / p.m
    return np.array((
        vx, vy, vz,
        (r00 * fx + r01 * fy + r02 * fz) * k + pull[0],
        (r10 * fx + r11 * fy + r12 * fz) * k + pull[1],
        (r20 * fx + r21 * fy + r22 * fz) * k + pull[2] - p.g,
        0.5 * (-qx * wx - qy * wy - qz * wz),
        0.5 * (qw * wx + qy * wz - qz * wy),
        0.5 * (qw * wy + qz * wx - qx * wz),
        0.5 * (qw * wz + qx * wy - qy * wx),
        (mx - (p.Izz - p.Iyy) * wy * wz) / p.Ixx,
        (my - (p.Ixx - p.Izz) * wz * wx) / p.Iyy,
        (mz - (p.Iyy - p.Ixx) * wx * wy) / p.Izz,
        max(-p.servo_rate, min(p.servo_rate, (u[0] - eL) / p.tau_servo)),
        max(-p.servo_rate, min(p.servo_rate, (u[1] - eR) / p.tau_servo)),
        (u[2] - mL) / p.tau_motor,
        (u[3] - mR) / p.tau_motor,
    ))


# --------------------------------------------------------------------------
# Trim
# --------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class Trim:
    """Steady wings-level flight condition."""

    airspeed: float
    gamma: float                # climb angle, rad
    alpha: float
    elevator: float             # symmetric elevon deflection, rad (negative = up)
    throttle: float
    converged: bool             # False: this speed cannot be held within the limits


def compute_trim(p: AwrasParams, airspeed: float = 16.0, gamma: float = 0.0) -> Trim:
    """Newton solve for the alpha, elevator and throttle that hold steady flight."""

    def residual(z: np.ndarray) -> np.ndarray:
        alpha, de, thr = z
        x = np.zeros(N_STATE)
        x[VEL] = airspeed * math.cos(gamma), 0.0, airspeed * math.sin(gamma)
        x[QUAT] = quat_from_euler(0.0, alpha + gamma, 0.0)
        x[ELEVON], x[MOTOR] = de, thr
        d = derivatives(p, x, (de, de, thr, thr), (0.0, 0.0, 0.0))
        return np.array((d[3], d[5], d[11]))

    CL = 2 * p.weight / (p.rho * airspeed ** 2 * p.S)
    n_guess = min(1.0, airspeed / p.V_pitch + 0.12)
    z = np.array((min(CL / p.CL_alpha + p.alpha_0, 0.27), -0.12, n_guess ** (1.0 / p.rpm_exponent)))
    lo, hi = np.array((-0.2, -p.elevon_max, 0.0)), np.array((p.alpha_sep, p.elevon_max, 1.0))
    ok = False
    for _ in range(60):
        r = residual(z)
        if np.abs(r).max() < 1e-10:
            ok = True
            break
        J = np.column_stack([(residual(z + h) - residual(z - h)) / 2e-6 for h in np.eye(3) * 1e-6])
        if abs(np.linalg.det(J)) < 1e-12:
            break
        z = np.clip(z - np.clip(np.linalg.solve(J, r), -0.1, 0.1), lo, hi)
    return Trim(airspeed, gamma, float(z[0]), float(z[1]), float(z[2]), ok)


# --------------------------------------------------------------------------
# Attitude helpers. Angles are pilot-friendly: roll right +, nose up +, and
# yaw counter-clockwise from East.
# --------------------------------------------------------------------------
def quat_from_euler(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(0.5 * roll), math.sin(0.5 * roll)
    cp, sp = math.cos(0.5 * pitch), -math.sin(0.5 * pitch)     # nose up is -y in FLU
    cy, sy = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
    return np.array((cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
                     cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy))


def euler_from_quat(q: np.ndarray) -> tuple[float, float, float]:
    w, x, y, z = (float(v) for v in q)
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = -math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return roll, pitch, yaw


def rotation_matrix(q: np.ndarray) -> np.ndarray:
    """Body -> world rotation matrix."""
    w, x, y, z = q
    return np.array(((1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)),
                     (2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)),
                     (2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y))))


def mix_elevons(p: AwrasParams, aileron: float, elevator: float) -> tuple[float, float]:
    """Aileron + elevator (rad) -> (left, right) elevon deflection, clipped to the stops."""
    lim = p.elevon_max
    return (max(-lim, min(lim, elevator + aileron)), max(-lim, min(lim, elevator - aileron)))


# --------------------------------------------------------------------------
# Wind
# --------------------------------------------------------------------------
class Wind:
    """Mean wind plus first-order Gauss-Markov gusts, seeded and deterministic."""

    def __init__(self, cfg: WindParams, rng: np.random.Generator):
        self.cfg, self._rng = cfg, rng
        self._gust = np.zeros(4)                                # east, north, up, roll rate
        # Vertical gusts are weaker near the ground. Roll gust sigma: MIL-HDBK-1797.
        sigma_w = 0.6 * cfg.sigma
        self._sigma = np.array((cfg.sigma, cfg.sigma, sigma_w,
                                1.9 * sigma_w / math.sqrt(cfg.length_scale * 0.85)))

    def mean(self, height: float) -> tuple[float, float, float]:
        """Mean wind at a height. Friction slows it near the ground."""
        c = self.cfg
        if c.speed <= 0.0:
            return 0.0, 0.0, 0.0
        v = c.speed * (max(height, 0.5) / c.ref_height) ** c.shear
        return v * math.cos(c.direction), v * math.sin(c.direction), 0.0

    def step(self, dt: float, airspeed: float, height: float) -> tuple[tuple[float, float, float], float]:
        """Advance the gusts; return the wind velocity (world) and roll gust (rad/s)."""
        mean = self.mean(height)
        if self.cfg.sigma <= 0.0:
            return mean, 0.0
        a = math.exp(-max(airspeed, 5.0) * dt / self.cfg.length_scale)
        self._gust = a * self._gust + math.sqrt(1.0 - a * a) * self._sigma * self._rng.standard_normal(4)
        ge, gn, gu, gp = self._gust.tolist()
        return (mean[0] + ge, mean[1] + gn, gu), gp


# --------------------------------------------------------------------------
# Simulator
# --------------------------------------------------------------------------
class AwrasSim:
    """One aircraft. Call ``reset()``, then ``step(aileron, elevator, throttle)``.

    The same parameters, seed and command sequence give a bitwise-identical
    trajectory.
    """

    def __init__(self, params: AwrasParams | None = None, wind: WindParams | None = None):
        self.params = params or AwrasParams()
        self.wind_cfg = wind or WindParams()
        self.reset()

    def reset(self, seed: int | np.random.Generator | None = 0,
              position: tuple[float, float, float] = (0.0, 0.0, 40.0),
              yaw: float = 0.0, airspeed: float = 16.0, launch: LaunchParams | None = None) -> np.ndarray:
        """Spawn in trimmed, wings-level flight, or on the ground with ``launch``.

        A launch starts at ``position`` (x, y) and its own height, motors stopped.
        The neutral stick is trimmed for ``airspeed`` either way.
        """
        p = self.params
        self.rng = np.random.default_rng(seed)
        self.wind = Wind(self.wind_cfg, self.rng)
        self.stall_bias = p.stall_asymmetry * float(self.rng.standard_normal())
        self.trim = compute_trim(p, airspeed)
        self.launch = launch
        self.tow = 0.0                                          # distance travelled on the bungee
        self._rail_speed = 0.0
        x = np.zeros(N_STATE)
        x[ELEVON] = self.trim.elevator
        if launch is None:
            x[POS] = position
            mean = self.wind.mean(position[2])
            x[VEL] = airspeed * math.cos(yaw) + mean[0], airspeed * math.sin(yaw) + mean[1], 0.0
            x[QUAT] = quat_from_euler(0.0, self.trim.alpha, yaw)
            x[MOTOR] = self.trim.throttle
        else:
            x[POS] = position[0], position[1], launch.height
            x[QUAT] = quat_from_euler(0.0, launch.angle, yaw)
            self._along = np.array((math.cos(launch.angle) * math.cos(yaw), math.cos(launch.angle) * math.sin(yaw),
                                    math.sin(launch.angle)))
            reach = launch.pull_length + 4.0                    # bungee stake, on the ground ahead
            self._stake = np.array((position[0] + reach * math.cos(yaw), position[1] + reach * math.sin(yaw), 0.0))
            if launch.pull_length <= 0.0:                       # hand launch
                x[VEL] = launch.speed * self._along
        self.x = x
        self.t = 0.0
        self.steps = 0
        self.crashed = self.landed = False
        self.load_factor = 1.0
        self.command = (self.trim.elevator, self.trim.elevator, float(x[15]), float(x[16]))
        self._wind_now = self.wind.mean(float(x[2]))
        self._update_airdata()
        return x.copy()

    def set_wind(self, cfg: WindParams) -> None:
        """Change the wind in flight."""
        self.wind_cfg = cfg
        self.wind = Wind(cfg, self.rng)

    @property
    def on_rail(self) -> bool:
        return self.launch is not None and self.tow < self.launch.rail_length

    @property
    def ended(self) -> bool:
        """The flight is over: crashed or landed."""
        return self.crashed or self.landed

    def step(self, aileron: float, elevator: float, throttle: float, diff_thrust: float = 0.0) -> bool:
        """Advance one ``dt`` with RK4. Returns True once the flight has ended.

        ``aileron`` (+ rolls right) and ``elevator`` (+ trailing edge down) are
        in radians, ``throttle`` is 0..1. ``diff_thrust`` (-1..1, + yaws right)
        shifts throttle from the right motor to the left one.
        """
        if self.ended:
            return True
        p, x, dt = self.params, self.x, self.params.dt
        eL, eR = mix_elevons(p, aileron, elevator)
        u = (eL, eR, max(0.0, min(1.0, throttle + 0.5 * diff_thrust)), max(0.0, min(1.0, throttle - 0.5 * diff_thrust)))
        self.command = u
        w, gp = self.wind.step(dt, self.airspeed, float(x[2]))
        self._wind_now = w
        self.steps += 1
        self.t = self.steps * dt
        if self.on_rail:
            self._rail_step(u)
            return False

        pull, bias = self._bungee(), self.stall_bias
        k1 = derivatives(p, x, u, w, gp, bias, pull)
        k2 = derivatives(p, x + 0.5 * dt * k1, u, w, gp, bias, pull)
        k3 = derivatives(p, x + 0.5 * dt * k2, u, w, gp, bias, pull)
        k4 = derivatives(p, x + dt * k3, u, w, gp, bias, pull)
        dx = (k1 + 2.0 * (k2 + k3) + k4) / 6.0
        x = x + dt * dx
        q = x[QUAT]
        q /= math.sqrt(q.dot(q))
        self.x = x

        # Load factor: specific force along the body z axis, in g
        qw, qx, qy, qz = q.tolist()
        a0, a1, a2 = dx[3:6].tolist()
        up_x, up_y, up_z = 2 * (qx * qz + qw * qy), 2 * (qy * qz - qw * qx), 1 - 2 * (qx * qx + qy * qy)
        self.load_factor = (up_x * a0 + up_y * a1 + up_z * (a2 + p.g)) / p.g
        self._update_airdata()

        # Ground contact: the CG floor, or a nose, tail or wingtip strike
        z = float(x[2])
        if z < 0.6:
            fwd_z, left_z = 2 * (qx * qz - qw * qy), 2 * (qy * qz + qw * qx)
            lowest = z + min(0.27 * fwd_z, -0.30 * fwd_z, -0.20 * fwd_z - 0.42 * abs(left_z))
            if z <= p.crash_altitude or lowest <= 0.0:
                self._touch_down()
        return self.ended

    def _touch_down(self) -> None:
        p, (vx, vy, vz) = self.params, self.x[VEL].tolist()
        roll, pitch, _ = self.euler
        self.landed = (-vz <= p.land_max_sink and math.hypot(vx, vy) <= p.land_max_speed
                       and abs(roll) <= p.land_max_bank and p.land_pitch[0] <= pitch <= p.land_pitch[1])
        self.crashed = not self.landed

    def _bungee(self) -> tuple[float, float, float]:
        """Acceleration from the bungee while it is still stretched."""
        c = self.launch
        if c is None or self.tow >= c.pull_length:
            return 0.0, 0.0, 0.0
        a = (c.speed / c.pull_length) ** 2 * (c.pull_length - self.tow)
        d = self._stake - self.x[POS]
        d *= a / math.sqrt(d.dot(d))
        self.tow += math.sqrt(float(self.x[VEL].dot(self.x[VEL]))) * self.params.dt
        return float(d[0]), float(d[1]), float(d[2])

    def _rail_step(self, u: tuple[float, float, float, float]) -> None:
        """Slide along the rails: attitude is fixed, only the speed changes."""
        p, c, dt = self.params, self.launch, self.params.dt
        x = self.x = self.x.copy()
        for i, cmd in enumerate(u):
            rate = (cmd - x[13 + i]) / (p.tau_servo if i < 2 else p.tau_motor)
            x[13 + i] += dt * (max(-p.servo_rate, min(p.servo_rate, rate)) if i < 2 else rate)
        T = sum(propeller(p, float(x[15 + i]), self._rail_speed)[0] * p.motor_health[i] for i in range(2))
        a = (c.speed / c.pull_length) ** 2 * (c.pull_length - self.tow) + T / p.m - p.g * math.sin(c.angle)
        self._rail_speed = max(0.0, self._rail_speed + a * dt)
        self.tow += self._rail_speed * dt
        x[VEL] = self._rail_speed * self._along
        x[POS] += dt * x[VEL]
        self._update_airdata()

    def _update_airdata(self) -> None:
        vx, vy, vz, w, x, y, z = self.x[3:10].tolist()
        body = lambda a, b, c: (
            (1 - 2 * (y * y + z * z)) * a + 2 * (x * y + w * z) * b + 2 * (x * z - w * y) * c,
            2 * (x * y - w * z) * a + (1 - 2 * (x * x + z * z)) * b + 2 * (y * z + w * x) * c,
            2 * (x * z + w * y) * a + 2 * (y * z - w * x) * b + (1 - 2 * (x * x + y * y)) * c)
        self.vel_body = body(vx, vy, vz)                       # ground velocity in body axes
        e, n, u = self._wind_now
        ub, vb, wb = body(vx - e, vy - n, vz - u)
        self.airspeed = math.sqrt(ub * ub + vb * vb + wb * wb)
        self.alpha = math.atan2(-wb, ub) if self.airspeed > 1e-6 else 0.0
        self.beta = math.asin(max(-1.0, min(1.0, -vb / self.airspeed))) if self.airspeed > 1e-6 else 0.0

    # Read-only views of the state
    pos = property(lambda self: self.x[POS])
    vel = property(lambda self: self.x[VEL])
    quat = property(lambda self: self.x[QUAT])
    omega = property(lambda self: self.x[OMEGA])
    elevons = property(lambda self: self.x[ELEVON])
    throttle_actual = property(lambda self: 0.5 * float(self.x[15] + self.x[16]))
    wind_velocity = property(lambda self: self._wind_now)

    @property
    def euler(self) -> tuple[float, float, float]:
        """(roll right +, pitch up +, yaw CCW from East), rad."""
        return euler_from_quat(self.quat)

    @property
    def rpm(self) -> tuple[float, float]:
        p = self.params
        return tuple(p.rpm_max * h * max(0.0, float(m)) ** p.rpm_exponent
                     for h, m in zip(p.motor_health, self.x[MOTOR]))
