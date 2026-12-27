"""Live simulation server: FastAPI + WebSocket.

    uvicorn server.app:app --host 0.0.0.0 --port 8000

Every browser tab gets its own aircraft. The live loop steps the same
``AwrasEnv`` the benchmark uses, so a human flies exactly what an agent flies.

Browser -> server, any subset of:
    {"roll", "pitch", "throttle", "reset", "control_mode", "wind_level", "pause", "record", "start"}
Server -> browser: a state packet per tick (see ``Session.packet``).
"""
from __future__ import annotations

import asyncio
import json
import math
import mimetypes
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles

from awras_sim import (AwrasEnv, AwrasParams, FreeFlightTask, LaunchParams, Recorder, Start, WindParams,
                       load_replay)
from awras_sim.env import CONTROL_MODES
from awras_sim.recorder import safe_name

ROOT = Path(__file__).resolve().parents[1]
WEB, ASSETS, REPLAYS = ROOT / "web", ROOT / "assets", ROOT / "replays"
ASSETS.mkdir(exist_ok=True)
REPLAYS.mkdir(exist_ok=True)

TICK = 1.0 / 60.0            # target loop period
LINK_TIMEOUT = 1.0           # hold the simulation if the browser goes quiet (hidden tab)
MAX_RECORD_SECONDS = 600.0
LAUNCH_THROTTLE = 0.5        # a launch waits until the pilot pushes past this

STARTS = {
    "air": Start(),
    "catapult": Start(position=(-120.0, 0.0, 0.0), launch=LaunchParams.catapult()),
    "hand": Start(position=(-120.0, 0.0, 0.0), launch=LaunchParams.hand()),
}

# Some Windows PCs register .js as text/plain, and browsers then refuse to run it
mimetypes.add_type("text/javascript", ".js")

app = FastAPI(title="AWRAS flight simulator")


class Session:
    """One pilot, one aircraft."""

    def __init__(self) -> None:
        self.env = AwrasEnv(FreeFlightTask(max_seconds=1e9))
        self.start = "air"
        self.episode = 0
        self.wind_level = 0
        self.paused = True                      # until the browser says it is ready
        self.recorder: Recorder | None = None
        self.saved: str | None = None
        self.wake = asyncio.Event()
        self.last_message = time.perf_counter()
        self._backlog = 0.0
        self.reset()

    def reset(self) -> None:
        self.stop_recording()
        self.env.task.start = STARTS[self.start]
        self.env.reset(seed=self.episode)
        self.episode += 1
        self.action = self.env.trim_action.astype(float)
        self.waiting = self.start != "air"      # on the catapult, or in the hand
        self.armed = False
        if self.waiting:
            self.action[2] = 0.0
        self._backlog = 0.0

    def handle(self, msg: dict[str, Any]) -> None:
        """Apply one control packet. Unknown keys and bad values are ignored."""
        self.last_message = time.perf_counter()
        if msg.get("start") in STARTS and msg["start"] != self.start:
            self.start = msg["start"]
            self.reset()
        elif msg.get("reset"):
            self.reset()
        for i, (key, lo) in enumerate((("roll", -1.0), ("pitch", -1.0), ("throttle", 0.0))):
            v = msg.get(key)
            if isinstance(v, (int, float)) and math.isfinite(v):
                self.action[i] = max(lo, min(1.0, float(v)))
        if msg.get("control_mode") in CONTROL_MODES:
            self.env.set_control_mode(msg["control_mode"])
        level = msg.get("wind_level")
        if isinstance(level, int) and 0 <= level <= 3 and level != self.wind_level:
            self.wind_level = level
            self.env.sim.set_wind(WindParams.level(level))
        if isinstance(msg.get("pause"), bool):
            self.paused = msg["pause"]
        if msg.get("record") is True and self.recorder is None and not self.env.sim.ended:
            self.recorder = Recorder(time.strftime("human-%Y%m%d-%H%M%S"), pilot="human",
                                     metadata={"control_mode": self.env.control_mode, "wind_level": self.wind_level,
                                               "start": self.start})
        elif msg.get("record") is False:
            self.stop_recording()

    def stop_recording(self) -> None:
        if self.recorder is not None and self.recorder.frames:
            self.saved = self.recorder.save(REPLAYS).stem
        self.recorder = None

    def advance(self, elapsed: float) -> None:
        """Step the 50 Hz environment up to wall-clock time."""
        sim = self.env.sim
        if self.waiting and not self.paused:
            # Throttle must start low, so a reset with the stick up cannot fire the launch
            self.armed |= self.action[2] < LAUNCH_THROTTLE
            self.waiting = not (self.armed and self.action[2] >= LAUNCH_THROTTLE)
        if self.paused or self.waiting or sim.ended or time.perf_counter() - self.last_message > LINK_TIMEOUT:
            self._backlog = 0.0
            return
        self._backlog += min(elapsed, 0.1)
        while self._backlog >= self.env.dt:
            self._backlog -= self.env.dt
            self.env.step(self.action)
            if self.recorder is not None:
                self.recorder.add(sim, self.action)
                if sim.ended or len(self.recorder.frames) * self.env.dt >= MAX_RECORD_SECONDS:
                    self.stop_recording()
            if sim.ended:
                break

    def packet(self) -> dict[str, Any]:
        s = self.env.sim
        pos = [round(v, 3) for v in s.pos.tolist()]
        out = {
            "t": round(s.t, 3), "ep": self.episode,
            "p": pos, "q": [round(v, 5) for v in s.quat.tolist()],
            "e": [round(math.degrees(v), 2) for v in s.elevons.tolist()],
            "rpm": [round(v) for v in s.rpm],
            "v": round(s.airspeed, 2), "aoa": round(math.degrees(s.alpha), 2), "beta": round(math.degrees(s.beta), 2),
            "alt": pos[2], "vz": round(float(s.vel[2]), 2), "g": round(s.load_factor, 2), "thr": round(s.throttle_actual, 3),
            "trail": pos,
            "crashed": s.crashed, "landed": s.landed, "waiting": self.waiting, "start": self.start,
            "tow": s.launch is not None and s.tow < s.launch.pull_length, "paused": self.paused, "mode": self.env.control_mode,
            "wind": [round(v, 2) for v in s.wind_velocity], "wind_level": self.wind_level,
            "start_thr": round(s.trim.throttle, 3) if self.start == "air" else 0.0, "rec": self.recorder is not None,
        }
        if self.saved:
            out["saved"], self.saved = self.saved, None
        return out


@app.websocket("/ws")
async def fly(ws: WebSocket) -> None:
    await ws.accept()
    session = Session()

    async def receive() -> None:
        while True:
            try:
                msg = json.loads(await ws.receive_text())
            except ValueError:
                continue
            if isinstance(msg, dict):
                session.handle(msg)
                session.wake.set()

    async def loop() -> None:
        # Control packets arrive at 60 Hz and also pace the loop. That sidesteps
        # the coarse sleep timer on Windows; the timeout covers a silent browser.
        last = time.perf_counter()
        while True:
            try:
                await asyncio.wait_for(session.wake.wait(), 1.5 * TICK)
            except (asyncio.TimeoutError, TimeoutError):
                pass
            session.wake.clear()
            now = time.perf_counter()
            session.advance(now - last)
            last = now
            await ws.send_text(json.dumps(session.packet(), separators=(",", ":")))

    tasks = [asyncio.create_task(receive()), asyncio.create_task(loop())]
    try:
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for t in done:
            err = t.exception()
            if err and not isinstance(err, (WebSocketDisconnect, RuntimeError)):
                raise err
    finally:
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        session.stop_recording()


@app.get("/api/config")
def config() -> dict[str, Any]:
    p, rail = AwrasParams(), LaunchParams.catapult()
    cad = next((f"/assets/{n}" for n in ("awras.glb", "awras.stl") if (ASSETS / n).is_file()), None)
    return {"span": p.b, "alpha_stall_deg": math.degrees(p.alpha_stall), "elevon_max_deg": math.degrees(p.elevon_max),
            "crash_altitude": p.crash_altitude, "cad": cad,
            "catapult": {"x": STARTS["catapult"].position[0], "y": STARTS["catapult"].position[1], "z": rail.height,
                         "angle": rail.angle, "rail": rail.rail_length, "stake": rail.pull_length + 4.0}}


@app.get("/api/replays")
def list_replays() -> list[dict[str, Any]]:
    out = []
    for path in sorted(REPLAYS.glob("*.json"), key=lambda f: f.stat().st_mtime, reverse=True):
        try:
            d = load_replay(path)
            out.append({"id": path.stem, "name": str(d["name"]), "pilot": str(d["pilot"]),
                        "duration": float(d["duration"]), "crashed": bool(d["crashed"])})
        except (ValueError, KeyError, TypeError, OSError):
            continue                                          # not one of ours: skip it
    return out


@app.get("/api/replays/{replay_id}")
def get_replay(replay_id: str) -> dict[str, Any]:
    path = REPLAYS / f"{safe_name(replay_id)}.json"
    if not path.is_file():
        raise HTTPException(404, "no such replay")
    try:
        return load_replay(path)
    except ValueError as err:
        raise HTTPException(422, str(err)) from err


app.mount("/assets", StaticFiles(directory=ASSETS), name="assets")
app.mount("/", StaticFiles(directory=WEB, html=True), name="web")
