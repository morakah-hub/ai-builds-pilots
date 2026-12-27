"""Sync latest leaderboard.json and curated replays into docs/data/ for GitHub Pages."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS_DATA = ROOT / "docs" / "data"
DOCS_REPLAYS = DOCS_DATA / "replays"
SIM_REPLAYS = ROOT / "Environment Claude" / "replays"

TASKS = [
    ("catapult_cruise_wind", "Task 1: Catapult Launch & Stepped Cruise"),
    ("visual_gate_slalom", "Task 2: Visual 3D Gate Slalom (Nose Cam)"),
    ("visual_intercept", "Task 3: AWRAS 1.3 Visual Intercept (No GPS/Airspeed)"),
    ("engine_out_belly_landing", "Task 4: 2027 Boss — Engine-Out Belly Landing"),
]


def _copy_if(src: Path, dst_name: str) -> str | None:
    if not src.exists():
        return None
    DOCS_REPLAYS.mkdir(parents=True, exist_ok=True)
    dst = DOCS_REPLAYS / dst_name
    shutil.copy2(src, dst)
    return f"./data/replays/{dst_name}"


def main() -> None:
    DOCS_DATA.mkdir(parents=True, exist_ok=True)
    DOCS_REPLAYS.mkdir(parents=True, exist_ok=True)

    # Copy official leaderboard (or preview if final not run yet)
    for cand in (ROOT / "results" / "leaderboard.json", ROOT / "results_neon_preview" / "leaderboard.json"):
        if cand.exists():
            shutil.copy2(cand, DOCS_DATA / "leaderboard.json")
            break

    presets = []

    # 1. Head-to-head best test flights per task
    for task_key, task_title in TASKS:
        files = []
        neon_best = SIM_REPLAYS / f"gemini_neon_{task_key}_best.json"
        if not neon_best.exists():
            neon_best = ROOT / "Training Antigravity" / "progression_replays" / f"gemini_neon_{task_key}_final.json"
        u = _copy_if(neon_best, f"neon_{task_key}_best.json")
        if u:
            files.append({"label": "Gemini Neon (GRU)", "url": u})

        astra_best = SIM_REPLAYS / f"astra_6_3_{task_key}_best.json"
        if not astra_best.exists():
            astra_best = ROOT / "Training Codex" / "progression_replays" / f"astra_6_3_{task_key}_final.json"
        u2 = _copy_if(astra_best, f"astra_{task_key}_best.json")
        if u2:
            files.append({"label": "Astra 6.3", "url": u2})

        if files:
            presets.append({
                "title": task_title,
                "subtitle": "Side-by-side head-to-head comparison" if len(files) > 1 else "Gemini Neon trained Residual-GRU",
                "files": files,
            })

    # 2. Gemini Neon Early -> Mid -> Final progression on Task 4 & Task 3
    for task_key, label in (("engine_out_belly_landing", "Engine-Out Landing"), ("visual_intercept", "Visual Intercept")):
        files = []
        for stage, nice in (("early", "Early (Untrained)"), ("mid", "Mid (DAgger)"), ("final", "Final (PPO)")):
            p = ROOT / "Training Antigravity" / "progression_replays" / f"gemini_neon_{task_key}_{stage}.json"
            u = _copy_if(p, f"neon_{task_key}_{stage}.json")
            if u:
                files.append({"label": nice, "url": u})
        if len(files) >= 2:
            presets.append({
                "title": f"Learning Progression: {label}",
                "subtitle": "Gemini Neon Early -> Mid -> Final checkpoints (Seed 100)",
                "files": files,
            })

    # 3. 1v1 Dogfight if present
    for p_a in sorted(SIM_REPLAYS.glob("dogfight_*_A.json")):
        p_b = p_a.with_name(p_a.name.replace("_A.json", "_B.json"))
        if p_b.exists():
            ua = _copy_if(p_a, p_a.name)
            ub = _copy_if(p_b, p_b.name)
            if ua and ub:
                presets.append({
                    "title": "Bonus: 1v1 Visual Dogfight",
                    "subtitle": "Zero-shot Task 3 policies hunting via Nose Camera only",
                    "files": [{"label": "Plane A", "url": ua}, {"label": "Plane B", "url": ub}],
                })
                break

    (DOCS_DATA / "manifest.json").write_text(json.dumps({"presets": presets}, indent=2), encoding="utf-8")
    print(f"Published {len(presets)} replay presets into {DOCS_DATA}")


if __name__ == "__main__":
    main()
