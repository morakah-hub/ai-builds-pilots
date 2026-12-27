"""Generate high-resolution dark-mode presentation PNG charts for docs/media/."""
from __future__ import annotations

import csv
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "media"
OUT.mkdir(parents=True, exist_ok=True)

BG = (11, 17, 32)
CARD = (18, 28, 48)
GRID = (36, 52, 78)
TEXT = (241, 245, 249)
MUTED = (148, 163, 184)
CYAN = (56, 189, 248)
CYAN_DIM = (24, 118, 168)
AMBER = (251, 191, 36)
AMBER_DIM = (180, 120, 20)
RED = (248, 113, 113)
GREEN = (74, 222, 128)


def font(size: int, bold: bool = False, mono: bool = False):
    if mono:
        paths = ["C:/Windows/Fonts/consolab.ttf", "C:/Windows/Fonts/consola.ttf"]
    elif bold:
        paths = ["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf"]
    else:
        paths = ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf"]
    for p in paths:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def make_scores_chart() -> None:
    W, H = 1500, 780
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)

    d.text((60, 36), "Official Blind Evaluation: Tier-1 Hidden Test vs. Tier-2 OOD Stress", fill=TEXT, font=font(34, True))
    d.text((60, 82), "20 unseen test seeds/task (T1) & 10 black-box shifted seeds/task (OOD) · Opus 5.6: 0/400 (Safeguard Refused)", fill=MUTED, font=font(20))

    # Legend
    leg = [
        ("Astra 6.3 V2 — Tier 1 Test", AMBER),
        ("Astra 6.3 V2 — Tier 2 OOD", AMBER_DIM),
        ("Gemini Neon — Tier 1 Test", CYAN),
        ("Gemini Neon — Tier 2 OOD", CYAN_DIM),
    ]
    lx = 60
    for label, col in leg:
        d.rectangle([lx, 128, lx + 22, 148], fill=col)
        d.text((lx + 30, 126), label, fill=TEXT, font=font(18))
        lx += 335

    x0, y0, x1, y1 = 100, 185, W - 60, H - 120
    # Grid lines 0..100
    for v in range(0, 101, 20):
        yy = y1 - (v / 100.0) * (y1 - y0)
        d.line([(x0, yy), (x1, yy)], fill=GRID, width=2)
        d.text((42, yy - 12), f"{v:3d}", fill=MUTED, font=font(18, mono=True))

    tasks = [
        ("T1: Catapult\nCruise Wind", [79.7, 79.8, 78.3, 78.8], "0% crash"),
        ("T2: Visual\nGate Slalom", [96.7, 93.7, 97.0, 80.0], "66° Nose Cam"),
        ("T3: Visual\nIntercept", [93.9, 85.9, 86.9, 62.3], "No GPS/Airspeed"),
        ("T4: Engine-Out\nBelly Landing", [97.4, 82.7, 74.8, 70.1], "30-40% OOD CRASH!"),
    ]
    cols = [AMBER, AMBER_DIM, CYAN, CYAN_DIM]
    group_w = (x1 - x0) / len(tasks)
    bw = 52
    gap = 12

    for gi, (name, vals, note) in enumerate(tasks):
        gx = x0 + gi * group_w + group_w * 0.5
        start_x = gx - (4 * bw + 3 * gap) / 2
        for bi, val in enumerate(vals):
            bx0 = start_x + bi * (bw + gap)
            by0 = y1 - (val / 100.0) * (y1 - y0)
            d.rounded_rectangle([bx0, by0, bx0 + bw, y1], radius=6, fill=cols[bi])
            d.text((bx0 + 4, by0 - 26), f"{val:.1f}", fill=TEXT, font=font(17, True, mono=True))
        # X-axis label
        for li, line in enumerate(name.split("\n")):
            d.text((gx - 80, y1 + 16 + li * 24), line, fill=TEXT, font=font(20, True))
        note_col = RED if "CRASH" in note else MUTED
        d.text((gx - 85, y1 + 70), note, fill=note_col, font=font(16, True))

    # Composite callout pill at top-right
    d.rounded_rectangle([W - 430, 26, W - 40, 108], radius=12, fill=CARD, outline=GRID, width=2)
    d.text((W - 410, 38), "COMPOSITE / 400", fill=MUTED, font=font(15, True))
    d.text((W - 410, 62), "Astra V2: 367.7 (342.1 OOD)", fill=AMBER, font=font(20, True, mono=True))
    d.text((W - 410, 84), "Neon:     337.0 (291.3 OOD)", fill=CYAN, font=font(20, True, mono=True))

    img.save(OUT / "chart_scores.png")


def make_dogfights_chart() -> None:
    W, H = 1500, 760
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)

    d.text((60, 36), "The Multi-Agent Plot Twist: Single-Agent Score != Combat Survival", fill=TEXT, font=font(34, True))
    d.text((60, 82), "Three independent 1v1 combat series between Gemini Neon (PPO + PFSP Self-Play) and Astra 6.3 (DAgger + ES)", fill=MUTED, font=font(20))

    series = [
        ("1. AWRAS 1.3 Zero-Shot Dogfight", "Task 3 Visual Intercept policies · No GPS/Airspeed · Gun-cone lock or terrain crash", 3, 1, 2, "Neon's <9m floor guard survived; Astra crashed twice!"),
        ("2. AWRAS-X Head-On Neutral Merge", "180 m/s Laser-Tag Bolts · 4 Hits = KO · Identical head-on spawns (Seeds 7000-7006)", 0, 7, 0, "Astra evolved an ultra-fast 1.5-1.9s quick-draw snipe (3x 25-0!)"),
        ("3. AWRAS-X Off-Axis Random Spawns", "180 m/s Laser-Tag Bolts · Randomized angles/positions (Seeds 8100-8106)", 4, 2, 1, "Off-axis spawns broke quick-draw; Neon's PFSP self-play flipped it!"),
    ]

    # Legend
    d.rectangle([60, 132, 84, 152], fill=CYAN)
    d.text((94, 130), "Gemini Neon Wins", fill=TEXT, font=font(20, True))
    d.rectangle([330, 132, 354, 152], fill=AMBER)
    d.text((364, 130), "Astra 6.3 Wins", fill=TEXT, font=font(20, True))
    d.rectangle([570, 132, 594, 152], fill=(100, 116, 139))
    d.text((604, 130), "Draws", fill=TEXT, font=font(20, True))

    y = 185
    for title, sub, wn, wa, dr, note in series:
        d.rounded_rectangle([60, y, W - 60, y + 165], radius=14, fill=CARD, outline=GRID, width=2)
        d.text((88, y + 16), title, fill=TEXT, font=font(24, True))
        d.text((88, y + 48), sub, fill=MUTED, font=font(16))

        tot = max(1, wn + wa + dr)
        bx0, bx1, by0, by1 = 88, W - 92, y + 80, y + 124
        bw = bx1 - bx0
        w_n = int(bw * wn / tot)
        w_d = int(bw * dr / tot)
        w_a = bw - w_n - w_d
        if w_n > 0:
            d.rectangle([bx0, by0, bx0 + w_n, by1], fill=CYAN)
            d.text((bx0 + 14, by0 + 10), f"Gemini Neon: {wn}", fill=(9, 14, 24), font=font(20, True))
        if w_d > 0:
            d.rectangle([bx0 + w_n, by0, bx0 + w_n + w_d, by1], fill=(100, 116, 139))
            d.text((bx0 + w_n + 10, by0 + 10), f"Draw: {dr}", fill=TEXT, font=font(18, True))
        if w_a > 0:
            d.rectangle([bx0 + w_n + w_d, by0, bx1, by1], fill=AMBER)
            d.text((bx0 + w_n + w_d + 14, by0 + 10), f"Astra 6.3: {wa}", fill=(9, 14, 24), font=font(20, True))

        d.text((88, y + 132), f"Takeaway: {note}", fill=GREEN if wn > wa else AMBER, font=font(17, True))
        y += 186

    img.save(OUT / "chart_dogfights.png")


def make_learning_chart() -> None:
    W, H = 1500, 760
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)

    d.text((60, 36), "How AI Built AI: Learning Progression & Pure RL Lift (Gemini Neon)", fill=TEXT, font=font(34, True))
    d.text((60, 82), "Real dev-score trajectories from Training Antigravity/training_log.csv (RTX 3060 Ti, DAgger -> Recurrent PPO)", fill=MUTED, font=font(20))

    rows_by_task: dict[str, list[tuple[float, float]]] = {}
    with (ROOT / "Training Antigravity" / "training_log.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            t = r["task"]
            rows_by_task.setdefault(t, []).append((float(r["step"]) / 1e6, float(r["dev_score"])))

    palette = {
        "catapult_cruise_wind": (CYAN, "T1 Catapult Cruise (0.5 -> 77.1)"),
        "visual_gate_slalom": (GREEN, "T2 Visual Gate Slalom (0.8 -> 97.0)"),
        "visual_intercept": (AMBER, "T3 Visual Intercept (11.6 -> 86.4)"),
        "engine_out_belly_landing": (RED, "T4 Engine-Out Boss (23.5 -> 60.7 BC -> 81.7 PPO!)"),
    }

    lx = 60
    for k, (col, lbl) in palette.items():
        d.rectangle([lx, 128, lx + 20, 146], fill=col)
        d.text((lx + 28, 126), lbl, fill=TEXT, font=font(16, True))
        lx += 355

    x0, y0, x1, y1 = 100, 180, W - 70, H - 100
    for v in range(0, 101, 20):
        yy = y1 - (v / 100.0) * (y1 - y0)
        d.line([(x0, yy), (x1, yy)], fill=GRID, width=2)
        d.text((40, yy - 12), f"{v:3d}", fill=MUTED, font=font(18, mono=True))

    max_m = 1.15
    for m in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        xx = x0 + (m / max_m) * (x1 - x0)
        d.line([(xx, y0), (xx, y1)], fill=(22, 33, 52), width=1)
        d.text((xx - 24, y1 + 14), f"{m:.1f}M", fill=MUTED, font=font(18, mono=True))
    d.text(((x0 + x1) / 2 - 110, y1 + 52), "Environment Training Steps", fill=MUTED, font=font(20, True))

    for task, pts in rows_by_task.items():
        col = palette[task][0]
        # Plot running best + actual curve smoothly
        screen = [(x0 + (s / max_m) * (x1 - x0), y1 - (sc / 100.0) * (y1 - y0)) for s, sc in pts]
        if len(screen) >= 2:
            d.line(screen, fill=col, width=4)
        for px, py in screen:
            d.ellipse([px - 4, py - 4, px + 4, py + 4], fill=col)

    # Callout box highlighting +21 pt pure PPO jump on Boss Level
    d.rounded_rectangle([870, 205, W - 95, 315], radius=12, fill=CARD, outline=RED, width=2)
    d.text((892, 220), "BOSS LEVEL PURE PPO LIFT", fill=RED, font=font(18, True))
    d.text((892, 248), "Early random: 23.5 (100% crash)", fill=MUTED, font=font(17))
    d.text((892, 274), "After DAgger: 60.7 -> PPO: 81.7 (+21.0 pts!)", fill=TEXT, font=font(18, True))

    img.save(OUT / "chart_learning.png")


if __name__ == "__main__":
    make_scores_chart()
    make_dogfights_chart()
    make_learning_chart()
    print("Generated 3 presentation charts in", OUT)
