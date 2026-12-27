"""Physical constants of the AWRAS flying wing (v1.2 / 1.3).

Every number the flight model uses lives in the frozen dataclass below. Each
block says where its values come from:

* [MEASURED]  measured on the airframe, or on the Onshape CAD export
* [SPEC]      given in the project specification
* [VLM]       vortex-lattice estimate, see ``scripts/vlm_derivatives.py``
* [ESTIMATED] engineering estimate, not verified in flight
* [REPO]      taken from the AWRAS GitHub repos (build notes, photos, video)

SI units and radians throughout. Coefficients use the standard aircraft sign
convention: roll right +, nose up +, nose right +, trailing edge down +.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

DEG = math.pi / 180.0


@dataclass(frozen=True, slots=True)
class AwrasParams:
    # --- Environment -----------------------------------------------------
    g: float = 9.81
    rho: float = 1.225                 # sea-level ISA air density

    # --- Geometry [SPEC, confirmed against the CAD] ----------------------
    b: float = 0.850                   # wingspan
    S: float = 0.21916                 # reference area
    c: float = 0.27519                 # mean aerodynamic chord
    AR: float = 3.30
    y_motor: float = 0.100             # motor offset from the centreline [MEASURED, CAD]

    # --- Mass ------------------------------------------------------------
    m: float = 1.284                   # all-up weight [MEASURED]
    Ixx: float = 0.028                 # principal inertias [ESTIMATED]: 366 g LiPo in the
    Iyy: float = 0.022                 # nose, motors aft, light LW-PLA wing panels
    Izz: float = 0.048
    static_margin: float = 0.12        # fraction of MAC, sensible range 0.10-0.15 [SPEC]

    # --- Lift ------------------------------------------------------------
    # CL_alpha: Helmbold gives 3.54, VLM 3.46. CL_max 0.92 is the *trimmed*
    # maximum. The up-elevon needed at the stall costs about 0.08, so the wing
    # itself peaks at 0.97. With a slope of 3.55 that lift needs ~16 deg, so
    # alpha_stall = 13 deg is modelled as where separation begins, not the peak.
    alpha_0: float = -0.88 * DEG       # zero-lift angle [SPEC, XFOIL MH60]
    CL_alpha: float = 3.55             # per rad [SPEC range 3.3-3.6]
    alpha_stall: float = 13.0 * DEG    # where separation begins (HUD warning) [SPEC]
    alpha_sep: float = 18.3 * DEG      # angle at which the flow is half separated
    sep_width: float = 1.15 * DEG      # sharpness of the stall
    CL_sep: float = 0.78               # post-stall lift amplitude, CL = CL_sep * sin(2 alpha)
    stall_asymmetry: float = 0.8 * DEG # 1-sigma left/right difference in stall angle, drawn at
                                       # each reset; makes one wing drop first [ESTIMATED]
    CL_q: float = 3.5                  # per q c / 2V [VLM 4.6, reduced]
    # VLM gives 0.8 after derating. Kept low because the 0.92 CL_max is already a
    # trimmed figure, so the full value would count the trim loss twice.
    CL_de: float = 0.25                # per rad

    # --- Drag ------------------------------------------------------------
    CD_0: float = 0.028                # [SPEC]
    oswald: float = 0.78               # [SPEC]
    CD_90: float = 1.20                # flat plate broadside, AR 3.3 [ESTIMATED]
    CD_de: float = 0.06                # elevon drag, per rad^2 [ESTIMATED]
    CD_beta: float = 0.30              # sideslip drag, times sin^2(beta) [ESTIMATED]

    # --- Pitching moment -------------------------------------------------
    # Cm_alpha is not free: it equals -static_margin * CL_alpha.
    Cm_0: float = 0.010                # reflex airfoil [SPEC]
    Cm_q: float = -1.80                # per q c / 2V [VLM -1.32, raised for wake lag and feel]
    Cm_de: float = -0.33               # per rad [VLM -0.47, times 0.7 viscous derate]
    Cm_sep: float = -0.30              # post-stall nose-down moment per unit normal force

    # --- Lateral-directional ---------------------------------------------
    CY_beta: float = -0.33             # [VLM -0.34]
    CY_r: float = 0.18                 # [VLM]
    Cl_beta_0: float = -0.020          # [ESTIMATED, tuned for a neutral spiral at cruise]
    Cl_beta_CL: float = -0.070         # sweep-induced dihedral effect, per unit CL [ESTIMATED]
    Cl_p: float = -0.300               # roll damping in attached flow [VLM -0.294]. Applied through
                                       # two half-wings, so it fades and can reverse in a stall
    Cl_r_CL: float = 0.130             # per unit CL [VLM]
    Cl_da: float = 0.180               # [VLM 0.255, times 0.7 viscous derate]
    Cn_beta: float = 0.055             # four fins less the body [VLM 0.076, derated]
    Cn_p_CL: float = -0.120            # per unit CL [VLM -0.139]
    Cn_r: float = -0.065               # [VLM -0.042, raised for fins in the prop inflow and feel]
    Cn_da: float = -0.008              # mild adverse yaw [ESTIMATED]

    # --- Elevons ---------------------------------------------------------
    elevon_max: float = 25.0 * DEG     # hard stop per surface [SPEC]
    aileron_throw: float = 15.0 * DEG  # elevon travel at full roll stick
    elevator_throw: float = 18.0 * DEG # elevon travel at full pitch stick
    tau_servo: float = 0.04            # first-order lag [SPEC]
    servo_rate: float = 500.0 * DEG    # top speed per second. MG90S [REPO], ~600 deg/s unloaded
    sep_control_loss: float = 0.55     # elevon effectiveness lost once fully separated

    # --- Propulsion ------------------------------------------------------
    # Thrust falls to zero when airspeed reaches the prop's pitch speed, which
    # scales with rpm: T = T_max * n * (n - V / V_pitch), n = rpm fraction. ESC
    # throttle to rpm is concave, n = throttle ** rpm_exponent.
    T_max_static: float = 25.0         # both motors together [SPEC]
    V_pitch: float = 40.0              # pitch speed at full rpm [SPEC]
    rpm_exponent: float = 0.66         # puts 15 m/s cruise at 30-40% throttle
    rpm_max: float = 19000.0
    prop_torque_max: float = 0.15      # N m per motor at full throttle, static [ESTIMATED, momentum theory]
    prop_inertia: float = 3.5e-5       # kg m^2, 7 inch 3-blade prop plus motor bell [ESTIMATED]
    # Spin seen from behind, (left, right): +1 clockwise. The real props are a mirrored
    # pair [REPO, thrust-test video], so torque cancels until one motor slows or fails.
    prop_spin: tuple[float, float] = (1.0, -1.0)
    tau_motor: float = 0.08            # first-order lag [SPEC]
    motor_health: tuple[float, float] = (1.0, 1.0)  # (left, right): 0 = failed, 1 = healthy

    # --- Simulation ------------------------------------------------------
    dt: float = 0.01                   # RK4 step (100 Hz)
    crash_altitude: float = 0.15       # CG height that counts as ground contact
    # A touchdown inside these limits is a belly landing instead of a crash [ESTIMATED]
    land_max_sink: float = 1.5         # m/s
    land_max_speed: float = 17.0       # m/s, over the ground
    land_max_bank: float = 12.0 * DEG
    land_pitch: tuple[float, float] = (-4.0 * DEG, 20.0 * DEG)

    @property
    def Cm_alpha(self) -> float:
        return -self.static_margin * self.CL_alpha

    @property
    def half_wing_arm(self) -> float:
        """Effective half-wing centre / span that reproduces ``Cl_p`` in attached flow."""
        return math.sqrt(-self.Cl_p / (2.0 * self.CL_alpha))

    @property
    def weight(self) -> float:
        return self.m * self.g

    def with_(self, **changes) -> "AwrasParams":
        """Copy with some fields changed, e.g. ``params.with_(static_margin=0.10)``."""
        return replace(self, **changes)


@dataclass(frozen=True, slots=True)
class DomainRandomization:
    """Relative half-widths for per-episode parameter randomisation (uniform)."""

    mass: float = 0.05
    inertia: float = 0.15
    thrust: float = 0.20               # the 1.0 performance report quotes +-15-20%
    drag: float = 0.15
    lift_slope: float = 0.05
    control_power: float = 0.15
    damping: float = 0.20
    static_margin: tuple[float, float] = (0.10, 0.15)

    def sample(self, base: AwrasParams, rng: np.random.Generator) -> AwrasParams:
        k = lambda half_width: 1.0 + half_width * float(rng.uniform(-1.0, 1.0))
        control, damping = k(self.control_power), k(self.damping)
        return replace(
            base,
            m=base.m * k(self.mass),
            Ixx=base.Ixx * k(self.inertia), Iyy=base.Iyy * k(self.inertia), Izz=base.Izz * k(self.inertia),
            T_max_static=base.T_max_static * k(self.thrust),
            CD_0=base.CD_0 * k(self.drag),
            CL_alpha=base.CL_alpha * k(self.lift_slope),
            Cm_de=base.Cm_de * control, Cl_da=base.Cl_da * control,
            Cm_q=base.Cm_q * damping, Cl_p=base.Cl_p * damping, Cn_r=base.Cn_r * damping,
            static_margin=float(rng.uniform(*self.static_margin)),
        )


@dataclass(frozen=True, slots=True)
class WindParams:
    """Steady wind plus Dryden-style first-order gusts, held fixed for an episode."""

    speed: float = 0.0                 # mean wind speed, m/s
    direction: float = 0.0             # heading the wind blows TOWARDS, rad CCW from East
    sigma: float = 0.0                 # horizontal gust standard deviation, m/s
    length_scale: float = 60.0         # turbulence length scale, m
    shear: float = 0.15                # power law: mean wind = speed * (z / ref_height) ** shear
    ref_height: float = 20.0           # m

    @staticmethod
    def level(level: int, direction: float = 200.0 * DEG) -> "WindParams":
        """UI presets: 0 calm, 1 light, 2 moderate, 3 strong."""
        speed, sigma = ((0.0, 0.0), (2.0, 0.4), (4.5, 1.0), (7.5, 1.9))[int(np.clip(level, 0, 3))]
        return WindParams(speed=speed, direction=direction, sigma=sigma)


@dataclass(frozen=True, slots=True)
class LaunchParams:
    """A launch from the ground instead of a mid-air start.

    The bungee pulls hardest at the start and goes slack after ``pull_length``.
    ``speed`` is what it would reach alone; motor thrust adds to it. With both
    lengths zero the aircraft simply leaves the hand at ``speed``.
    """

    speed: float = 12.0                # m/s
    angle: float = 25.0 * DEG          # rail (or throw) angle and nose attitude
    height: float = 0.25               # CG height at the start, m
    rail_length: float = 1.3           # m
    pull_length: float = 8.0           # m

    @staticmethod
    def catapult() -> "LaunchParams":
        """The two-rail bungee catapult [REPO photos: size and angle judged by eye]."""
        return LaunchParams()

    @staticmethod
    def hand() -> "LaunchParams":
        """A throw from standing height [REPO video: 3.3 m/s, nose ~25 deg up]."""
        return LaunchParams(speed=3.3, angle=25.0 * DEG, height=1.8, rail_length=0.0, pull_length=0.0)


@dataclass(frozen=True, slots=True)
class SensorParams:
    """What an onboard computer can measure. Used by ``AwrasEnv(sensors=...)``.

    Defaults describe typical hobby-grade parts and assume a GPS and an airspeed
    sensor. All noise levels are [ESTIMATED].
    """

    gps: bool = True
    airspeed: bool = True
    delay_steps: int = 2               # measurement delay in control steps (20 ms each)
    gps_period_steps: int = 5          # 10 Hz updates, held in between
    gps_drift: float = 0.8             # m, slow horizontal wander
    gps_velocity: float = 0.15         # m/s
    baro_drift: float = 0.4            # m, slow wander
    baro_noise: float = 0.10           # m
    climb_noise: float = 0.20          # m/s
    attitude_bias: float = 1.0 * DEG   # constant within an episode
    attitude_noise: float = 0.3 * DEG
    gyro_bias: float = 0.5 * DEG       # per second
    gyro_noise: float = 1.5 * DEG      # per second
    airspeed_scale: float = 0.03       # constant within an episode
    airspeed_noise: float = 0.4        # m/s

    @staticmethod
    def as_built() -> "SensorParams":
        """AWRAS 1.3 as wired now: gyro, accelerometer, barometer; no GPS, no airspeed [REPO]."""
        return SensorParams(gps=False, airspeed=False)
