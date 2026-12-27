"""AWRAS 2027 Benchmark Video Renderer & Highlight-Reel Merger.

Renders any 1-4 `awras-replay` JSON files into crisp 720p/1080p H.264 MP4 clips
with:
  - 3D oblique flight arena (runway, gates, moving target, landing zone, trails)
  - Picture-in-Picture Simulated AWRAS 1.3 Nose Camera HUD (66x51 deg, YOLO bbox)
  - Live aviation telemetry (airspeed vs V_stall, altitude vs 4.6m floor, AoA, score)

Usage:
    # Single or multi-plane comparison (up to 4 replays overlaid):
    python benchmark/render_video.py --replays r1.json r2.json --title "Visual Intercept: Neon vs Astra" --out clip.mp4

    # Merge multiple MP4 clips into one presentation highlight reel:
    python benchmark/render_video.py --concat clip1.mp4 clip2.mp4 clip3.mp4 --out highlight_reel.mp4
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

# Palette: Cyan (Gemini Neon), Amber (Astra 6.3), Coral (Opus / Early), Emerald (Mid/Ref)
COLORS = [
    (56, 189, 248),   # sky cyan
    (251, 191, 36),   # amber gold
    (244, 114, 182),  # rose pink
    (52, 211, 153),   # emerald
]


def _find_ffmpeg() -> str:
    try:
        from imageio_ffmpeg import get_ffmpeg_exe
        return get_ffmpeg_exe()
    except Exception:
        exe = shutil.which("ffmpeg")
        if exe:
            return exe
    raise RuntimeError(
        "ffmpeg not found. Install imageio-ffmpeg (`pip install pillow imageio-ffmpeg`) "
        "or run with a Python environment that has Pillow + imageio-ffmpeg."
    )


def _load_font(size: int, mono: bool = False):
    from PIL import ImageFont
    candidates = (
        ["C:/Windows/Fonts/consolab.ttf", "C:/Windows/Fonts/consola.ttf"]
        if mono
        else ["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/segoeui.ttf"]
    )
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def _project_iso(pts: np.ndarray, center: np.ndarray, scale: float, cx: float, cy: float, yaw_deg: float = -38.0, pitch_deg: float = 28.0):
    """Project world ENU points (N, 3) to 2D canvas pixel coordinates."""
    rel = pts - center
    ry = math.radians(yaw_deg)
    rp = math.radians(pitch_deg)
    cyw, syw = math.cos(ry), math.sin(ry)
    cp, sp = math.cos(rp), math.sin(rp)
    rx = rel[:, 0] * cyw - rel[:, 1] * syw
    ry_ = rel[:, 0] * syw + rel[:, 1] * cyw
    rz = rel[:, 2] * 1.35  # slight vertical exaggeration for readability
    sx = cx + rx * scale
    sy = cy - (rz * cp - ry_ * sp) * scale
    return np.column_stack((sx, sy))


def _interp_by_time(rows: list[list[float]], t: float) -> list[float] | None:
    if not rows:
        return None
    if t <= rows[0][0]:
        return rows[0]
    if t >= rows[-1][0]:
        return rows[-1]
    lo, hi = 0, len(rows) - 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if rows[mid][0] <= t:
            lo = mid
        else:
            hi = mid
    return rows[lo]


def render_comparison(
    replay_paths: list[Path],
    out_mp4: Path,
    title: str = "AWRAS 2027 — AI-Builds-AI Control Eval",
    subtitle: str = "",
    width: int = 1280,
    height: int = 720,
    fps: int = 25,
    speed: float = 1.5,
) -> Path:
    from PIL import Image, ImageDraw

    replays = [json.loads(p.read_text(encoding="utf-8")) for p in replay_paths]
    if not replays:
        raise ValueError("Need at least one replay JSON")

    # Gather all positions to frame the 3D scene nicely
    all_pts = []
    max_t = 0.0
    for r in replays:
        frames = np.asarray(r["frames"], dtype=np.float64)
        if len(frames) > 0:
            all_pts.append(frames[:, 1:4])
            max_t = max(max_t, float(frames[-1, 0]))
        meta = r.get("metadata", {})
        if "gates" in meta:
            all_pts.append(np.asarray(meta["gates"], dtype=np.float64))
        if "target_track" in meta and meta["target_track"]:
            all_pts.append(np.asarray(meta["target_track"], dtype=np.float64)[:, 1:4])
        if "lz_pos" in meta:
            all_pts.append(np.asarray([meta["lz_pos"]], dtype=np.float64))

    stacked = np.vstack(all_pts)
    pmin, pmax = stacked.min(axis=0), stacked.max(axis=0)
    center = 0.5 * (pmin + pmax)
    center[2] = max(12.0, center[2] * 0.6)
    span = max(float(np.linalg.norm(pmax[:2] - pmin[:2])), 80.0)
    arena_w = int(width * 0.68)
    scale = min((arena_w * 0.72) / span, (height * 0.62) / max(span * 0.65, 50.0))
    cx, cy = arena_w * 0.50, height * 0.57

    font_title = _load_font(24)
    font_sub = _load_font(15)
    font_mono = _load_font(14, mono=True)
    font_small = _load_font(12, mono=True)

    # Pre-build ground grid lines in ENU around center
    gx0 = math.floor((pmin[0] - 40) / 50) * 50
    gx1 = math.ceil((pmax[0] + 40) / 50) * 50
    gy0 = math.floor((pmin[1] - 40) / 50) * 50
    gy1 = math.ceil((pmax[1] + 40) / 50) * 50

    ffmpeg = _find_ffmpeg()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg, "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "fast",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

    total_frames = max(1, int(math.ceil((max_t / speed) * fps)) + int(fps * 1.2))
    meta0 = replays[0].get("metadata", {})

    try:
        for fi in range(total_frames):
            sim_t = min(max_t, (fi / fps) * speed)
            img = Image.new("RGB", (width, height), (11, 16, 26))
            draw = ImageDraw.Draw(img)

            # Ground grid
            for gx in range(int(gx0), int(gx1) + 1, 50):
                seg = _project_iso(np.array([[gx, gy0, 0.0], [gx, gy1, 0.0]]), center, scale, cx, cy)
                draw.line([tuple(seg[0]), tuple(seg[1])], fill=(24, 34, 52), width=1)
            for gy in range(int(gy0), int(gy1) + 1, 50):
                seg = _project_iso(np.array([[gx0, gy, 0.0], [gx1, gy, 0.0]]), center, scale, cx, cy)
                draw.line([tuple(seg[0]), tuple(seg[1])], fill=(24, 34, 52), width=1)

            # Task-specific 3D props (gates, landing zone, moving target)
            if "gates" in meta0:
                r_g = float(meta0.get("gate_radius", 8.0))
                for idx, g in enumerate(meta0["gates"]):
                    gpos = np.asarray(g, dtype=np.float64)
                    # Draw ground drop-line + ring
                    drop = _project_iso(np.array([[gpos[0], gpos[1], 0.0], gpos]), center, scale, cx, cy)
                    draw.line([tuple(drop[0]), tuple(drop[1])], fill=(45, 70, 95), width=1)
                    angs = np.linspace(0, 2 * math.pi, 24)
                    ring = np.column_stack((
                        gpos[0] + r_g * np.cos(angs) * 0.4,
                        gpos[1] + r_g * np.cos(angs) * 0.9,
                        gpos[2] + r_g * np.sin(angs),
                    ))
                    rp = _project_iso(ring, center, scale, cx, cy)
                    draw.line([tuple(p) for p in rp], fill=(74, 222, 128), width=2)
                    draw.text((drop[1][0] + 6, drop[1][1] - 14), f"G{idx+1}", fill=(134, 239, 172), font=font_small)

            if "lz_pos" in meta0:
                lz = np.asarray(meta0["lz_pos"], dtype=np.float64)
                r_lz = float(meta0.get("lz_radius", 55.0))
                angs = np.linspace(0, 2 * math.pi, 40)
                ring = np.column_stack((lz[0] + r_lz * np.cos(angs), lz[1] + r_lz * np.sin(angs), np.zeros_like(angs)))
                rp = _project_iso(ring, center, scale, cx, cy)
                draw.line([tuple(p) for p in rp], fill=(34, 197, 94), width=2)
                c_pt = _project_iso(np.array([[lz[0], lz[1], 0.0]]), center, scale, cx, cy)[0]
                draw.text((c_pt[0] - 28, c_pt[1] - 8), "LZ 55m", fill=(134, 239, 172), font=font_small)

            if "target_track" in meta0 and meta0["target_track"]:
                t_row = _interp_by_time(meta0["target_track"], sim_t)
                if t_row is not None:
                    tpos = np.array(t_row[1:4], dtype=np.float64)
                    tp = _project_iso(np.array([[tpos[0], tpos[1], 0.0], tpos]), center, scale, cx, cy)
                    draw.line([tuple(tp[0]), tuple(tp[1])], fill=(120, 40, 40), width=1)
                    tx, ty = tp[1]
                    draw.ellipse([tx - 7, ty - 7, tx + 7, ty + 7], fill=(239, 68, 68), outline=(254, 202, 202), width=2)
                    draw.text((tx + 10, ty - 8), "TARGET", fill=(252, 165, 165), font=font_small)

            # Plot each replay's trajectory, ground shadow & aircraft marker
            active_rows = []
            for idx, r in enumerate(replays):
                col = COLORS[idx % len(COLORS)]
                frames = r["frames"]
                if not frames:
                    continue
                # Binary search current frame index
                cur = _interp_by_time(frames, sim_t)
                pts = np.asarray([f[1:4] for f in frames if f[0] <= sim_t + 1e-6], dtype=np.float64)
                if len(pts) >= 2:
                    # Ground shadow
                    sh = pts.copy()
                    sh[:, 2] = 0.0
                    sh2 = _project_iso(sh[::3], center, scale, cx, cy)
                    if len(sh2) >= 2:
                        draw.line([tuple(p) for p in sh2], fill=(28, 38, 56), width=1)
                    # 3D flight path
                    tr2 = _project_iso(pts[::2], center, scale, cx, cy)
                    if len(tr2) >= 2:
                        draw.line([tuple(p) for p in tr2], fill=col, width=3)
                if cur is not None:
                    p3 = np.array([cur[1:4]], dtype=np.float64)
                    p2 = _project_iso(p3, center, scale, cx, cy)[0]
                    ax, ay = p2[0], p2[1]
                    draw.ellipse([ax - 6, ay - 6, ax + 6, ay + 6], fill=col, outline=(255, 255, 255), width=2)
                    label = r.get("pilot") or r.get("name", f"Plane {idx+1}")
                    draw.text((ax + 9, ay - 10), label, fill=col, font=font_small)
                    active_rows.append((idx, r, cur, col))

            # Right Sidebar Panel
            px0 = arena_w + 10
            draw.rectangle([px0, 0, width, height], fill=(15, 23, 42))
            draw.line([(px0, 0), (px0, height)], fill=(51, 65, 85), width=2)

            # Simulated Nose Camera PiP (from first replay's camera_frames if present)
            cam_x0, cam_y0, cam_w, cam_h = px0 + 18, 74, width - px0 - 36, 220
            draw.rectangle([cam_x0, cam_y0, cam_x0 + cam_w, cam_y0 + cam_h], fill=(6, 10, 18), outline=(71, 85, 105), width=2)
            draw.text((cam_x0 + 8, cam_y0 + 6), "SIMULATED NOSE CAM (66x51 deg | 12.5Hz | 120ms LAG)", fill=(148, 163, 184), font=font_small)
            # Crosshair
            ccx, ccy = cam_x0 + cam_w / 2, cam_y0 + cam_h / 2
            draw.line([(ccx - 14, ccy), (ccx + 14, ccy)], fill=(51, 65, 85), width=1)
            draw.line([(ccx, ccy - 14), (ccx, ccy + 14)], fill=(51, 65, 85), width=1)

            cam_frames = meta0.get("camera_frames", [])
            cf = _interp_by_time(cam_frames, sim_t) if cam_frames else None
            if cf is not None and cf[1] > 0.5:
                u, v, sz = cf[2], cf[3], cf[4]
                bx = ccx + u * (cam_w * 0.45)
                by = ccy - v * (cam_h * 0.42)
                br = max(8.0, sz * (cam_w * 0.35))
                draw.rectangle([bx - br, by - br, bx + br, by + br], outline=(34, 197, 94), width=2)
                draw.text((cam_x0 + 8, cam_y0 + cam_h - 20), f"YOLO LOCKED  u={u:+.2f} v={v:+.2f} sz={sz:.2f}", fill=(74, 222, 128), font=font_small)
            elif cam_frames:
                draw.text((cam_x0 + 8, cam_y0 + cam_h - 20), "NO DETECTION (OUT OF FOV / DROPOUT)", fill=(248, 113, 113), font=font_small)
            else:
                draw.text((cam_x0 + 8, cam_y0 + cam_h - 20), "NOSE CAM: INACTIVE FOR THIS TASK", fill=(100, 116, 139), font=font_small)

            # Live Telemetry Cards
            ty = cam_y0 + cam_h + 18
            draw.text((px0 + 18, ty), f"SIM TIME: {sim_t:5.2f} s", fill=(226, 232, 240), font=font_mono)
            ty += 28
            for idx, r, cur, col in active_rows:
                name = r.get("pilot") or r.get("name", f"Model {idx+1}")
                alt = cur[3]
                spd = cur[11]
                aoa = cur[12]
                thr = cur[14] * 100.0
                sc = r.get("metadata", {}).get("score", None)
                crashed = r.get("crashed", False) and sim_t >= r["frames"][-1][0] - 0.05
                draw.rectangle([px0 + 18, ty, width - 18, ty + 86], fill=(22, 32, 52), outline=col, width=2)
                sc_str = f"  Score: {sc:.1f}" if isinstance(sc, (int, float)) else ""
                draw.text((px0 + 28, ty + 8), f"{name}{sc_str}", fill=col, font=font_mono)
                draw.text((px0 + 28, ty + 32), f"ALT {alt:5.1f}m | SPD {spd:5.1f}m/s", fill=(226, 232, 240), font=font_small)
                warn = " STALL!" if abs(aoa) > 13.0 else (" CRASH" if crashed else "")
                draw.text((px0 + 28, ty + 54), f"AoA {aoa:+5.1f}d | THR {thr:4.0f}%{warn}", fill=(248, 113, 113) if warn else (148, 163, 184), font=font_small)
                ty += 98

            # Header banner
            draw.rectangle([0, 0, width, 58], fill=(15, 23, 42))
            draw.line([(0, 58), (width, 58)], fill=(51, 65, 85), width=2)
            draw.text((18, 10), title, fill=(248, 250, 252), font=font_title)
            if subtitle:
                draw.text((18, 38), subtitle, fill=(148, 163, 184), font=font_sub)

            proc.stdin.write(img.tobytes())
    finally:
        if proc.stdin:
            proc.stdin.close()
        proc.wait()

    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed with exit code {proc.returncode}")
    return out_mp4


def concat_videos(clips: list[Path], out_mp4: Path) -> Path:
    ffmpeg = _find_ffmpeg()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as f:
        for c in clips:
            f.write(f"file '{c.resolve().as_posix()}'\n")
        list_file = Path(f.name)
    try:
        subprocess.run(
            [ffmpeg, "-y", "-f", "concat", "-safe", "0", "-i", str(list_file), "-c", "copy", str(out_mp4)],
            check=True,
        )
    finally:
        list_file.unlink(missing_ok=True)
    return out_mp4


def main() -> None:
    parser = argparse.ArgumentParser(description="Render AWRAS benchmark replays to MP4 or merge highlight clips.")
    parser.add_argument("--replays", nargs="+", type=Path, help="1-4 replay JSONs to render together")
    parser.add_argument("--concat", nargs="+", type=Path, help="MP4 files to concatenate into one reel")
    parser.add_argument("--title", default="AWRAS 2027 — AI-Builds-AI Control Benchmark")
    parser.add_argument("--subtitle", default="6-DOF Noisy Sensors + 66x51 deg Delayed Nose Camera")
    parser.add_argument("--speed", type=float, default=1.5, help="Playback speed multiplier")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    if args.concat:
        out = concat_videos(args.concat, args.out)
        print(f"Merged {len(args.concat)} clips -> {out}")
    elif args.replays:
        out = render_comparison(args.replays, args.out, title=args.title, subtitle=args.subtitle, speed=args.speed)
        print(f"Rendered video -> {out}")
    else:
        parser.error("Specify either --replays or --concat")


if __name__ == "__main__":
    main()
