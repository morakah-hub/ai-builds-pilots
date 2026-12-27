"""AWRAS-X Agile Delta-Canard RC Fighter & Arcade Laser-Tag Ballistics Engine.

Built on top of Environment Claude's frozen 6-DOF quaternion aerodynamics engine
with a higher-agility delta-canard twin-tail RC airframe + ballistic laser-tag
tracer bolts (real projectile flight time, blaster heat/cooldown, 100 HP, 4 hits = KO).
"""
from __future__ import annotations

import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
_SIM_DIR = _ROOT / "Environment Claude"
for _p in (str(_ROOT), str(_SIM_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from awras_sim import AwrasParams, SensorParams, WindParams  # noqa: E402
from awras_sim.env import BASE_OBS_DIM, direct_control  # noqa: E402
from awras_sim.physics import AwrasSim, euler_from_quat, rotation_matrix  # noqa: E402
from awras_sim.sensors import Sensors  # noqa: E402
from benchmark.camera import CameraConfig, NoseCamera, _body_from_world_vec  # noqa: E402

DEG = math.pi / 180.0
OBS_DIM = BASE_OBS_DIM + 13  # 22 base + 5 nose cam + 8 tactical/blaster/HP


def make_awras_x_params() -> AwrasParams:
    """AWRAS-X: agile swept delta-canard twin-tail RC fighter (0.96 m span, 1.15 kg, T/W ~ 2.8)."""
    return AwrasParams(
        b=0.960,
        S=0.255,
        c=0.285,
        AR=3.61,
        m=1.150,
        Ixx=0.024,
        Iyy=0.020,
        Izz=0.042,
        static_margin=0.09,         # crisper pitch agility
        CL_alpha=3.85,
        alpha_stall=15.0 * DEG,     # delta vortex lift delays stall
        alpha_sep=21.0 * DEG,
        CD_0=0.026,
        Cm_q=-1.65,
        Cm_de=-0.42,                # stronger canard + elevon pitch authority
        Cl_p=-0.27,
        Cl_da=0.24,                 # faster roll rate (~450 deg/s)
        Cn_beta=0.075,              # twin vertical tails for sharp yaw stability
        Cn_r=-0.085,
        elevon_max=28.0 * DEG,
        aileron_throw=20.0 * DEG,
        elevator_throw=22.0 * DEG,
        tau_servo=0.025,            # fast digital metal-gear servos
        servo_rate=720.0 * DEG,
        T_max_static=32.0,          # T/W = 2.84!
        V_pitch=52.0,               # V_max ~ 42 m/s
        tau_motor=0.05,
    )


AWRAS_X_PARAMS = make_awras_x_params()


@dataclass(frozen=True, slots=True)
class BlasterConfig:
    bolt_speed: float = 180.0      # m/s added along nose forward axis
    bolt_lifetime: float = 1.20    # s (~215 m max range)
    hit_radius: float = 4.2        # m spherical hit detection
    damage: float = 25.0           # 4 hits = 100 HP KO
    cooldown_s: float = 0.18       # ~5.5 shots/sec max burst
    heat_per_shot: float = 0.14    # ~7 rapid shots before thermal lockout
    cool_rate: float = 0.38        # heat cooled per second
    overheat_release: float = 0.50 # must cool below this if overheated
    max_hp: float = 100.0
    arena_radius: float = 340.0    # soft warning radius
    max_alt: float = 170.0
    min_alt_floor: float = 6.0


@dataclass
class Bolt:
    owner: int          # 0 or 1
    pos: np.ndarray     # current ENU position
    vel: np.ndarray     # ENU velocity
    t_fire: float
    age: float = 0.0
    alive: bool = True
    # Recorded for 3D replay visualization
    start_pos: np.ndarray | None = None
    hit_t: float | None = None
    hit_pos: np.ndarray | None = None


def _wrap_pi(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _segment_point_dist(p0: np.ndarray, p1: np.ndarray, q: np.ndarray) -> float:
    """Closest distance from point q to line segment [p0, p1] (prevents bullet tunneling!)."""
    d = p1 - p0
    l2 = float(d.dot(d))
    if l2 < 1e-12:
        return float(np.linalg.norm(q - p0))
    t = max(0.0, min(1.0, float(np.dot(q - p0, d)) / l2))
    proj = p0 + t * d
    return float(np.linalg.norm(q - proj))


class DogfightArena:
    """Two-aircraft 6-DOF AWRAS-X laser-tag combat simulation (50 Hz control, 100 Hz physics)."""

    SUBSTEPS = 2
    DT = 0.02

    def __init__(
        self,
        blaster: BlasterConfig | None = None,
        wind_level: int = 1,
        max_seconds: float = 45.0,
    ) -> None:
        self.blaster = blaster or BlasterConfig()
        self.wind_level = wind_level
        self.max_seconds = max_seconds
        self.params = make_awras_x_params()
        self.sims: list[AwrasSim] = []
        self.sensors: list[Sensors] = []
        self.cams: list[NoseCamera] = []
        self.hp = [100.0, 100.0]
        self.heat = [0.0, 0.0]
        self.overheated = [False, False]
        self.cooldown = [0.0, 0.0]
        self.shots_fired = [0, 0]
        self.hits_landed = [0, 0]
        self.bolts: list[Bolt] = []
        self.bolt_log: list[dict[str, Any]] = []
        self.hit_log: list[dict[str, Any]] = []
        self.t = 0.0
        self.done = False
        self.winner = -1  # 0, 1, or -1 (draw)
        self.reason = ""
        self._rng = np.random.default_rng(0)

    def reset(self, seed: int | None = None, scenario: str = "neutral") -> tuple[np.ndarray, np.ndarray]:
        self._rng = np.random.default_rng(seed)
        wdir = float(self._rng.uniform(-math.pi, math.pi))
        wind = WindParams.level(self.wind_level, direction=wdir)

        self.sims = [AwrasSim(self.params, wind), AwrasSim(self.params, wind)]
        self.sensors = [Sensors(SensorParams()), Sensors(SensorParams())]
        cam_cfg = CameraConfig(hfov_deg=66.0, vfov_deg=51.0, frame_period_steps=2, delay_steps=2, max_range=260.0)
        self.cams = [NoseCamera(cam_cfg), NoseCamera(cam_cfg)]

        # Spawn configurations (symmetric neutral merge or randomized offensive/defensive)
        base_yaw = float(self._rng.uniform(-math.pi, math.pi))
        cy, sy = math.cos(base_yaw), math.sin(base_yaw)
        lx, ly = -sy, cy
        z0 = float(self._rng.uniform(45.0, 68.0))
        dz = float(self._rng.uniform(-8.0, 8.0))

        if scenario == "neutral":
            sep = float(self._rng.uniform(65.0, 85.0))
            lat = float(self._rng.uniform(10.0, 18.0)) * float(self._rng.choice([-1.0, 1.0]))
            p0 = (-sep * cy - lat * lx, -sep * sy - lat * ly, z0)
            p1 = (sep * cy + lat * lx, sep * sy + lat * ly, z0 + dz)
            y0, y1 = base_yaw, _wrap_pi(base_yaw + math.pi)
        elif scenario == "random":
            # Random angles/positions within 130 m
            sep = float(self._rng.uniform(50.0, 95.0))
            p0 = (-sep * 0.5 * cy, -sep * 0.5 * sy, z0)
            p1 = (sep * 0.5 * cy, sep * 0.5 * sy, z0 + dz)
            y0 = _wrap_pi(base_yaw + float(self._rng.uniform(-0.8, 0.8)))
            y1 = _wrap_pi(base_yaw + math.pi + float(self._rng.uniform(-1.2, 1.2)))
        else:
            # Advantageous start for plane 0 (for curriculum)
            sep = float(self._rng.uniform(55.0, 85.0))
            p0 = (-sep * cy, -sep * sy, z0)
            p1 = (0.0, 0.0, z0 + dz)
            y0 = base_yaw
            y1 = _wrap_pi(base_yaw + float(self._rng.uniform(-0.6, 0.6)))

        v0 = float(self._rng.uniform(20.0, 25.0))
        v1 = float(self._rng.uniform(20.0, 25.0))
        self.sims[0].reset(np.random.default_rng(int(self._rng.integers(0, 2**31 - 1))), position=p0, yaw=y0, airspeed=v0)
        self.sims[1].reset(np.random.default_rng(int(self._rng.integers(0, 2**31 - 1))), position=p1, yaw=y1, airspeed=v1)
        for i in (0, 1):
            self.sensors[i].reset(self.sims[i], np.random.default_rng(int(self._rng.integers(0, 2**31 - 1))))
            self.cams[i].reset(
                np.random.default_rng(int(self._rng.integers(0, 2**31 - 1))),
                self.sims[i].pos, self.sims[i].quat, self.sims[1 - i].pos, 1.3, 0.0,
            )

        self.hp = [self.blaster.max_hp, self.blaster.max_hp]
        self.heat = [0.0, 0.0]
        self.overheated = [False, False]
        self.cooldown = [0.0, 0.0]
        self.shots_fired = [0, 0]
        self.hits_landed = [0, 0]
        self.bolts = []
        self.bolt_log = []
        self.hit_log = []
        self.t = 0.0
        self.done = False
        self.winner = -1
        self.reason = ""
        return self.obs(0), self.obs(1)

    def _can_fire(self, idx: int) -> bool:
        return (not self.overheated[idx]) and (self.cooldown[idx] <= 0.0) and (not self.sims[idx].ended)

    def _is_threatened(self, idx: int) -> float:
        """1.0 if opponent nose is pointed within 25 deg and < 170 m (RWR chime)."""
        opp = self.sims[1 - idx]
        me = self.sims[idx]
        bx, by, bz = _body_from_world_vec(opp.quat, me.pos - opp.pos)
        dist = math.sqrt(bx * bx + by * by + bz * bz)
        if bx <= 1.0 or dist > 170.0:
            return 0.0
        off = math.atan2(math.hypot(by, bz), bx)
        return 1.0 if off < math.radians(25.0) else 0.0

    def obs(self, idx: int) -> np.ndarray:
        s = self.sensors[idx].view
        opp_true = self.sims[1 - idx]
        out = np.empty(OBS_DIM, dtype=np.float32)
        out[0:3], out[3:6], out[6:9] = s.pos, s.vel, s.vel_body
        out[9:13], out[13:16] = s.quat, s.omega
        out[16:19] = s.airspeed, s.alpha, s.beta
        out[19:21] = s.elevons
        out[21] = s.throttle_actual
        out[22:27] = self.cams[idx].obs()

        # Coarse 30-deg RWR bearing & altitude band (situational awareness when out of camera FOV)
        dx = float(opp_true.pos[0] - s.pos[0])
        dy = float(opp_true.pos[1] - s.pos[1])
        dz = float(opp_true.pos[2] - s.pos[2])
        yaw = euler_from_quat(s.quat)[2]
        rel_b = _wrap_pi(math.atan2(dy, dx) - yaw)
        sector = math.radians(30.0)
        coarse = round(rel_b / sector) * sector
        dist = math.sqrt(dx * dx + dy * dy + dz * dz)

        out[27] = math.sin(coarse)
        out[28] = math.cos(coarse)
        out[29] = 1.0 if dz > 8.0 else (-1.0 if dz < -8.0 else 0.0)
        out[30] = min(1.5, dist / 200.0)
        out[31] = float(self.heat[idx])
        out[32] = 1.0 if self._can_fire(idx) else 0.0
        out[33] = float(self.hp[idx] / self.blaster.max_hp)
        out[34] = self._is_threatened(idx)
        return out

    def step(self, act0: np.ndarray, act1: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        """Step both aircraft + laser-tag projectiles by 0.02 s (50 Hz)."""
        a0 = np.asarray(act0, dtype=np.float64).reshape(4)
        a1 = np.asarray(act1, dtype=np.float64).reshape(4)
        acts = (a0, a1)
        b = self.blaster
        dt = self.DT

        prev_pos = [self.sims[0].pos.copy(), self.sims[1].pos.copy()]

        # 1. Advance aircraft physics
        for i in (0, 1):
            r, p, th, _ = acts[i]
            r = max(-1.0, min(1.0, float(r)))
            p = max(-1.0, min(1.0, float(p)))
            th = max(0.0, min(1.0, float(th)))
            for _ in range(self.SUBSTEPS):
                ail, ele = direct_control(self.sims[i].params, self.sims[i].trim, r, p)
                if self.sims[i].step(ail, ele, th):
                    break

        self.t = self.sims[0].t

        # 2. Update sensors & nose cameras
        for i in (0, 1):
            self.sensors[i].update(self.sims[i])
            self.cams[i].update(self.sims[i].pos, self.sims[i].quat, self.sims[1 - i].pos, 1.3, self.t)

        # 3. Blaster cooling & firing
        fired_this_step = [False, False]
        for i in (0, 1):
            self.cooldown[i] = max(0.0, self.cooldown[i] - dt)
            self.heat[i] = max(0.0, self.heat[i] - b.cool_rate * dt)
            if self.overheated[i] and self.heat[i] <= b.overheat_release:
                self.overheated[i] = False
            if float(acts[i][3]) > 0.5 and self._can_fire(i):
                R = rotation_matrix(self.sims[i].quat)
                fwd = R[:, 0]
                muzzle = self.sims[i].pos + 0.45 * fwd
                bvel = self.sims[i].vel + b.bolt_speed * fwd
                bolt = Bolt(owner=i, pos=muzzle.copy(), vel=bvel, t_fire=self.t, start_pos=muzzle.copy())
                self.bolts.append(bolt)
                self.shots_fired[i] += 1
                fired_this_step[i] = True
                self.cooldown[i] = b.cooldown_s
                self.heat[i] = min(1.0, self.heat[i] + b.heat_per_shot)
                if self.heat[i] >= 0.99:
                    self.overheated[i] = True

        # 4. Advance bolts & check swept-segment hit detection
        hits_this_step = [0, 0]
        still_alive: list[Bolt] = []
        for bolt in self.bolts:
            p_old = bolt.pos.copy()
            bolt.pos = bolt.pos + bolt.vel * dt
            bolt.age += dt
            target_idx = 1 - bolt.owner
            # Approximate target midpoint during dt
            t_mid = 0.5 * (prev_pos[target_idx] + self.sims[target_idx].pos)
            d_hit = _segment_point_dist(p_old, bolt.pos, t_mid)
            if d_hit <= b.hit_radius and not self.sims[target_idx].ended:
                bolt.alive = False
                bolt.hit_t = self.t
                bolt.hit_pos = bolt.pos.copy()
                self.hp[target_idx] = max(0.0, self.hp[target_idx] - b.damage)
                self.hits_landed[bolt.owner] += 1
                hits_this_step[bolt.owner] += 1
                self.hit_log.append({
                    "t": round(self.t, 3),
                    "attacker": bolt.owner,
                    "victim": target_idx,
                    "pos": np.round(bolt.pos, 2).tolist(),
                    "victim_hp": float(self.hp[target_idx]),
                })
                self._archive_bolt(bolt)
            elif bolt.age >= b.bolt_lifetime or float(bolt.pos[2]) <= 0.0:
                bolt.alive = False
                self._archive_bolt(bolt)
            else:
                still_alive.append(bolt)
        self.bolts = still_alive

        # 5. Mid-air collision check (< 1.5 m)
        sep_dist = float(np.linalg.norm(self.sims[0].pos - self.sims[1].pos))
        if sep_dist < 1.5:
            self.sims[0].crashed = True
            self.sims[1].crashed = True

        # 6. Check termination
        c0, c1 = self.sims[0].crashed, self.sims[1].crashed
        ko0, ko1 = self.hp[0] <= 0.0, self.hp[1] <= 0.0
        if (c0 or ko0) and (c1 or ko1):
            self.done, self.winner, self.reason = True, -1, "mutual_ko"
        elif c1 or ko1:
            self.done, self.winner, self.reason = True, 0, ("laser_ko" if ko1 else "opponent_crash")
        elif c0 or ko0:
            self.done, self.winner, self.reason = True, 1, ("laser_ko" if ko0 else "opponent_crash")
        elif self.t >= self.max_seconds:
            self.done = True
            if self.hp[0] > self.hp[1]:
                self.winner, self.reason = 0, "hp_advantage"
            elif self.hp[1] > self.hp[0]:
                self.winner, self.reason = 1, "hp_advantage"
            else:
                self.winner, self.reason = -1, "timeout_draw"

        if self.done:
            for bolt in self.bolts:
                self._archive_bolt(bolt)
            self.bolts = []

        info = {
            "t": self.t,
            "hp": list(self.hp),
            "heat": list(self.heat),
            "fired": fired_this_step,
            "hits": hits_this_step,
            "shots_fired": list(self.shots_fired),
            "hits_landed": list(self.hits_landed),
            "dist": sep_dist,
            "done": self.done,
            "winner": self.winner,
            "reason": self.reason,
        }
        return self.obs(0), self.obs(1), info

    def _archive_bolt(self, bolt: Bolt) -> None:
        self.bolt_log.append({
            "o": bolt.owner,
            "t0": round(bolt.t_fire, 3),
            "t1": round(bolt.hit_t if bolt.hit_t is not None else self.t, 3),
            "p0": np.round(bolt.start_pos, 2).tolist(),
            "p1": np.round(bolt.pos, 2).tolist(),
            "hit": bolt.hit_t is not None,
        })
