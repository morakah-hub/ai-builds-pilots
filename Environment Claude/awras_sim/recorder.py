"""Save and load flights as compact JSON, for human pilots and AI agents alike.

    rec = Recorder("ppo-seed0", pilot="PPO")
    rec.add(env.sim, action)              # once per env.step
    rec.save("replays")                   # -> replays/ppo-seed0.json
"""
from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path
from typing import Any, Sequence

from .physics import AwrasSim

FORMAT, VERSION = "awras-replay", 1
COLUMNS = ("t", "x", "y", "z", "qw", "qx", "qy", "qz", "elevon_L_deg", "elevon_R_deg", "rpm",
           "airspeed", "alpha_deg", "g_load", "throttle", "roll_cmd", "pitch_cmd", "throttle_cmd")
_DIGITS = (3, 3, 3, 3, 5, 5, 5, 5, 2, 2, 0, 2, 2, 2, 3, 3, 3, 3)


def safe_name(name: str) -> str:
    """Reduce a name to letters, digits, dash and underscore (no path tricks)."""
    return re.sub(r"[^A-Za-z0-9_-]+", "-", name).strip("-")[:80] or "flight"


class Recorder:
    def __init__(self, name: str = "flight", pilot: str = "human", metadata: dict[str, Any] | None = None):
        self.name, self.pilot, self.metadata = name, pilot, metadata or {}
        self.frames: list[list[float]] = []
        self.crashed = False

    def add(self, sim: AwrasSim, action: Sequence[float] = (0.0, 0.0, 0.0)) -> None:
        eL, eR = sim.elevons.tolist()
        row = (sim.t, *sim.pos.tolist(), *sim.quat.tolist(), math.degrees(eL), math.degrees(eR),
               sum(sim.rpm) / 2, sim.airspeed, math.degrees(sim.alpha), sim.load_factor, sim.throttle_actual,
               *(float(a) for a in action))
        self.frames.append([round(v, d) for v, d in zip(row, _DIGITS)])
        self.crashed = sim.crashed

    def to_dict(self) -> dict[str, Any]:
        return {"format": FORMAT, "version": VERSION, "name": self.name, "pilot": self.pilot,
                "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "crashed": self.crashed,
                "duration": self.frames[-1][0] - self.frames[0][0] if self.frames else 0.0,
                "metadata": self.metadata, "columns": list(COLUMNS), "frames": self.frames}

    def save(self, folder: str | Path = "replays") -> Path:
        """Write ``<folder>/<name>.json``, adding -2, -3... instead of overwriting."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        stem, n = safe_name(self.name), 1
        path = folder / f"{stem}.json"
        while path.exists():
            n += 1
            path = folder / f"{stem}-{n}.json"
        path.write_text(json.dumps(self.to_dict(), separators=(",", ":")), encoding="utf-8")
        return path


def load_replay(path: str | Path) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("format") != FORMAT:
        raise ValueError(f"{path} is not an {FORMAT} file")
    if data.get("version") != VERSION:
        raise ValueError(f"{path} has replay version {data.get('version')}, expected {VERSION}")
    return data
