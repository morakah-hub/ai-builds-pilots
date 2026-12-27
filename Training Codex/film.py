"""Optional silent film generated from seed 100 Recorder exports. Requires Pillow + imageio-ffmpeg."""

import json
import subprocess
import sys
from functools import lru_cache
from math import cos, pi, sin

import numpy as np
from imageio_ffmpeg import get_ffmpeg_exe
from PIL import Image, ImageDraw, ImageFont

from submission import ROOT, TASKS

W, H = 1920, 1080
BG = "#07131f"
PANEL = "#0d1e2e"
TEXT = "#edf5fa"
MUTED = "#a4bbce"
GRID = "#213849"
GOLD = "#ffcf74"
COLORS = ["#ff826e", "#8eb9ff", "#59e4bc"]
TITLES = ["Catapult cruise", "Visual gate slalom", "Visual intercept", "Engine-out landing"]
NOTES = [
    "Track the stepped altitude, heading and airspeed commands.",
    "Fly through five gates using delayed camera frames and coarse cues.",
    "Get within 4 m of the target while staying above 4.6 m without GPS or an airspeed sensor.",
    "Land within 55 m of the zone centre after one motor fails.",
]
RATES = [4, 3, 3, 4]
FONTDIR = "C:/Windows/Fonts/"


@lru_cache(None)
def font(size, face):
    return ImageFont.truetype(FONTDIR + face + ".ttf", size)


def label(d, x, y, s, size, fill=TEXT, face="segoeuib", anchor="lm"):
    d.text((x, y), s, font=font(size, face), fill=fill, anchor=anchor)


def mono(d, x, y, s, size=23, fill=MUTED, anchor="lm"):
    label(d, x, y, s, size, fill, "consolab", anchor)


def circle(d, p, r, fill=None, edge=None, width=2):
    x, y = p
    d.ellipse((x - r, y - r, x + r, y + r), fill, edge, width)


def airplane(d, p, frame, project, color):
    w, x, y, z = frame[4:8]
    forward = np.array([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)])
    left = np.array([2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)])

    def point(a, b):
        dx, dy = project(a * forward + b * left, marker=True)
        return p[0] + dx, p[1] + dy

    wing = [
        (0.28, 0),
        (0.04, 0.50),
        (-0.17, 0.50),
        (-0.16, 0.06),
        (-0.23, 0),
        (-0.16, -0.06),
        (-0.17, -0.50),
        (0.04, -0.50),
    ]
    body = [(0.43, 0), (0.33, 0.06), (-0.2, 0.06), (-0.2, -0.06), (0.33, -0.06)]
    d.polygon([point(*r) for r in wing], color, BG, 2)
    d.polygon([point(*r) for r in body], TEXT, BG, 1)
    d.line([point(0.10, 0), point(0.26, 0)], BG, 3)


class Scene:
    def __init__(self, k):
        self.k = k
        self.rate = RATES[k]
        self.r = [
            json.loads((ROOT / "progression_replays" / f"astra_6_3_{TASKS[k]}_{stage}.json").read_text())
            for stage in ["early", "mid", "final"]
        ]
        self.frames = [np.asarray(r["frames"]) for r in self.r]
        self.duration = max(f[-1, 0] for f in self.frames)
        self.nframes = round(25 * (self.duration / self.rate + 1.65))
        self.ceiling = [80, 70, 60, 60][k]
        self.base = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(self.base)
        mono(d, 70, 62, f"AWRAS    /    FLIGHT  0{k + 1}   OF   04", 25, COLORS[2])
        label(d, 66, 128, TITLES[k], 68)
        label(d, 71, 195, NOTES[k], 27, MUTED, "segoeui")
        label(d, 1849, 82, "ASTRA 6.3   /   V2", 46, TEXT, "segoeuib", "rm")
        mono(d, 1849, 141, "MIT SUNDAI HACK   /   156", 24, MUTED, "rm")
        mono(d, 1849, 195, "SIMULATION    /    DEV SEED 100", 22, MUTED, "rm")
        # Same oblique projection, extent and altitude scale across the three stages.
        a = [3.76, -1.52, -1.24, -1.40][k]
        self.rot = np.array([[cos(a), sin(a), 0], [0.56 * sin(a), -0.56 * cos(a), -1.33]])
        both = np.vstack([f[:, 1:4] for f in self.frames])
        pos = np.vstack([both, both * [1, 1, 0]])
        if k == 2:
            pos = np.vstack([pos, np.asarray(self.r[0]["metadata"]["target_track"])[:, 1:]])
        bound = pos @ self.rot.T
        self.centre = (bound.max(0) + bound.min(0)) * 0.5
        self.scale = min(460 / max(np.ptp(bound[:, 0]), 1), 294 / max(np.ptp(bound[:, 1]), 1))
        self.paths = []
        self.shadow = []
        self.heights = []
        self.target = []
        for j, (f, r, color) in enumerate(zip(self.frames, self.r, COLORS)):
            left = 64 + 606 * j
            left + 290
            label(d, left + 10, 285, ["Initial", "Mid-training", "Final"][j], 37, color)
            mono(d, left + 568, 285, ["UNTRAINED", "IMITATION", "DAgger + ES"][j], 22, MUTED, "rm")
            d.rectangle((left, 331, left + 579, 937), PANEL)
            d.rectangle((left, 329, left + 579, 332), color)
            tile = Image.new("RGB", (580, 411), PANEL)
            t = ImageDraw.Draw(tile)

            def local(pt):
                x, y = self.project(pt)
                return x + 290, y + 225

            step = [50, 50, 25, 40][k]
            for i in range(-18, 19):
                u = i * step
                for p, q in [((u, -990, 0), (u, 990, 0)), ((-990, u, 0), (990, u, 0))]:
                    t.line([local(p), local(q)], GRID if i % 2 == 0 else "#192f41", 1)
            m = r["metadata"]
            if k == 1:
                for g, n in zip(m["gates"], m["gate_normals"]):
                    lateral = np.array([-n[1], n[0], 0])
                    t.line(
                        [
                            local(np.array(g) + 8 * (cos(v) * lateral + np.array([0, 0, sin(v)])))
                            for v in np.linspace(0, 2 * pi, 40)
                        ],
                        GOLD,
                        3,
                    )
                    t.line([local(g), local([*g[:2], 0])], "#695d47", 1)
            if k == 3:
                x, y, _ = m["lz_pos"]
                ring = [
                    local((x + 55 * cos(v), y + 55 * sin(v), 0)) for v in np.linspace(0, 2 * pi, 100)
                ]
                t.polygon(ring, "#373537", GOLD, 2)
                circle(t, local((x, y, 0)), 4, GOLD)
            self.target.append([self.mappt(j, a[1:]) for a in m.get("target_track", [])])
            self.base.paste(tile, (left, 334))
            self.paths.append([self.mappt(j, row[1:4]) for row in f])
            self.shadow.append([self.mappt(j, (row[1], row[2], 0)) for row in f])
            self.heights.append([self.profile(j, row[0], row[3]) for row in f])
            mono(d, left + 19, 778, "ALTITUDE   /   M", 21)
            for alt in (0, self.ceiling):
                x, y = self.profile(j, 0, alt)
                d.line([(x, y), self.profile(j, self.duration, alt)], GRID, 2)
                mono(d, x - 9, y, str(alt), 20, MUTED, "rm")
            if k == 0:
                for i, (start, alt, *_) in enumerate(m["phases"]):
                    end = m["phases"][i + 1][0] if i < 2 else self.duration
                    d.line([self.profile(j, start, alt), self.profile(j, end, alt)], GOLD, 2)
            if k == 2:
                d.line([self.profile(j, 0, 4.6), self.profile(j, self.duration, 4.6)], GOLD, 2)
            if k == 3:
                d.line([self.profile(j, 2.5, 0), self.profile(j, 2.5, self.ceiling)], GOLD, 2)
        d.line((66, 969, 1854, 969), GRID, 2)
        mono(d, 70, 1018, "AWRAS   /   SIM TELEMETRY", 25, TEXT)
        mono(
            d,
            960,
            1018,
            [
                "COMMAND ALTITUDE",
                "GATE POSITIONS",
                "TARGET  +  ALTITUDE FLOOR",
                "LANDING ZONE  +  FAILURE TIME",
            ][k],
            24,
            GOLD,
            "mm",
        )
        mono(d, 1848, 1018, f"{self.rate:g}x PLAYBACK", 25, TEXT, "rm")

    def project(self, point, marker=False):
        if marker:
            x, y, z = point
            return 67 * (self.rot @ np.array([x, y, z * 0.64]))
        return self.scale * (self.rot @ point - self.centre)

    def mappt(self, j, point):
        x, y = self.project(point)
        return (x + 354 + j * 606, y + 559)

    def profile(self, j, t, alt):
        return (119 + j * 606 + 501 * t / self.duration, 911 - 101 * alt / self.ceiling)

    def draw(self, i):
        now = max(0.0, (i / 25 - 0.2) * self.rate)
        im = self.base.copy()
        d = ImageDraw.Draw(im)
        for j, (f, r, color) in enumerate(zip(self.frames, self.r, COLORS)):
            left = 64 + 606 * j
            idx = max(0, min(len(f) - 1, int(np.searchsorted(f[:, 0], now))))
            done = idx == len(f) - 1
            m = r["metadata"]
            p = self.paths[j][idx]
            if idx > 0:
                d.line(self.shadow[j][: idx + 1], "#466070", 2)
                d.line(self.paths[j][: idx + 1], color, 5, joint="curve")
                d.line(self.heights[j][: idx + 1], color, 4)
            if self.k == 2:
                d.line(self.target[j][: idx + 2], GOLD, 2)
                circle(d, self.target[j][idx + 1], 7, GOLD)
            d.line([self.shadow[j][idx], p], color, 1)
            circle(d, self.heights[j][idx], 6, color)
            if done:
                circle(d, p, 11, PANEL, color, 4)
                circle(d, p, 4, color)
                msg = "SUCCESS" if m["success"] else "CRASH" if r["crashed"] else "INCOMPLETE"
                mono(d, left + 19, 368, msg, 24, color if m["success"] else COLORS[0])
                mono(d, left + 559, 368, f"{m['score']:.2f} PTS", 24, TEXT, "rm")
            else:
                airplane(d, p, f[idx], self.project, color)
                mono(d, left + 19, 368, "IN FLIGHT", 23, color)
                mono(d, left + 559, 368, f"AIR   {f[idx, 11]:.1f} m/s", 23, TEXT, "rm")
            mono(d, left + 559, 778, f"{f[idx, 3]:.1f} m    {f[idx, 0]:05.2f} s", 22, TEXT, "rm")
        d.rectangle((0, H - 6, int(W * min(now / self.duration, 1.0)), H), COLORS[2])
        return im


if __name__ == "__main__":
    if "--preview" in sys.argv:
        for k in range(4):
            s = Scene(k)
            s.draw(round(s.nframes * 0.74)).resize((960, 540), Image.Resampling.LANCZOS).save(
                ROOT / f"preview{k}.png"
            )
    else:
        cmd = [
            get_ffmpeg_exe(),
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "1920x1080",
            "-r",
            "25",
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-threads",
            "3",
            "-preset",
            "veryfast",
            "-crf",
            "16",
            "-movflags",
            "+faststart",
            str(ROOT / "astra_6_3_v2_progression.mp4"),
        ]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
            for k in range(4):
                scene = Scene(k)
                print(TITLES[k], scene.nframes, flush=True)
                for i in range(scene.nframes):
                    proc.stdin.write(scene.draw(i).tobytes())
            proc.stdin.close()
            assert proc.wait() == 0
