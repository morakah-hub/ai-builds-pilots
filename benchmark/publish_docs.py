"""Sync latest leaderboard.json and curated same-seed replays into docs/data/ for GitHub Pages."""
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

    # Copy official leaderboard
    for cand in (ROOT / "results" / "leaderboard.json", ROOT / "results_neon_preview" / "leaderboard.json"):
        if cand.exists():
            shutil.copy2(cand, DOCS_DATA / "leaderboard.json")
            break

    presets = []

    # 0. AWRAS-X Laser-Tag Championship rounds (top billing!)
    turn_json = ROOT / "results" / "awrasx_turning.json"
    if turn_json.exists():
        shutil.copy2(turn_json, DOCS_DATA / "awrasx_turning.json")
        turn = json.loads(turn_json.read_text(encoding="utf-8"))
        # Pick the 2 longest action-packed off-axis laser battles (R3 & R5)
        for idx in (4, 2):
            if idx < len(turn.get("rounds", [])):
                rnd = turn["rounds"][idx]
                reps = rnd.get("replays", [])
                if len(reps) == 2:
                    ua = _copy_if(Path(reps[0]), Path(reps[0]).name)
                    ub = _copy_if(Path(reps[1]), Path(reps[1]).name)
                    if ua and ub:
                        presets.append({
                            "title": f"AWRAS-X Off-Axis Laser Shootout · {rnd['winner']} KO ({rnd['duration_s']}s)",
                            "subtitle": f"Random spawn (Neon 4-2-1) · HP {rnd['hp_a']:.0f}-{rnd['hp_b']:.0f} · Hits {rnd['hits_a']}/{rnd['shots_a']} vs {rnd['hits_b']}/{rnd['shots_b']}",
                            "files": [
                                {"label": f"{turn['model_a']} (AWRAS-X)", "url": ua},
                                {"label": f"{turn['model_b']} (AWRAS-X)", "url": ub},
                            ],
                        })

    champ_json = ROOT / "results" / "awrasx_championship.json"
    if champ_json.exists():
        shutil.copy2(champ_json, DOCS_DATA / "awrasx_championship.json")
        champ = json.loads(champ_json.read_text(encoding="utf-8"))
        for idx in (0, 3):
            if idx < len(champ.get("rounds", [])):
                rnd = champ["rounds"][idx]
                reps = rnd.get("replays", [])
                if len(reps) == 2:
                    ua = _copy_if(Path(reps[0]), Path(reps[0]).name)
                    ub = _copy_if(Path(reps[1]), Path(reps[1]).name)
                    if ua and ub:
                        presets.append({
                            "title": f"AWRAS-X Head-On Joust R{idx+1} · {rnd['winner']} KO ({rnd['duration_s']}s)",
                            "subtitle": f"Neutral merge (Astra 7-0) · HP {rnd['hp_a']:.0f}-{rnd['hp_b']:.0f} · Hits {rnd['hits_a']}/{rnd['shots_a']} vs {rnd['hits_b']}/{rnd['shots_b']}",
                            "files": [
                                {"label": f"{champ['model_a']} (AWRAS-X)", "url": ua},
                                {"label": f"{champ['model_b']} (AWRAS-X)", "url": ub},
                            ],
                        })

    # 1. 1v1 Visual Dogfight Rounds (AWRAS 1.3 zero-shot)
    dogfight_rounds = [
        ("dogfight_gemini_neon_vs_astra_6_3_s5000", "1v1 Visual Dogfight · Round 1 (Neon Wins @ 12.6s)", "Zero-shot Task 3 policies hunting via 66° Nose Camera only"),
        ("dogfight_gemini_neon_vs_astra_6_3_s5001", "1v1 Visual Dogfight · Round 2 (Astra Wins @ 23.1s)", "Zero-shot Task 3 policies · Overall series: Neon 3–1–2"),
    ]
    for prefix, title, sub in dogfight_rounds:
        ua = _copy_if(SIM_REPLAYS / f"{prefix}_A.json", f"{prefix}_A.json")
        ub = _copy_if(SIM_REPLAYS / f"{prefix}_B.json", f"{prefix}_B.json")
        if ua and ub:
            presets.append({
                "title": title,
                "subtitle": sub,
                "files": [
                    {"label": "Gemini Neon (PPO-GRU)", "url": ua},
                    {"label": "Astra 6.3 V2 (ES-GRU)", "url": ub},
                ],
            })

    # 2. Same-Seed (Seed 100) Head-to-Head Comparisons across all 4 tasks
    for task_key, task_title in TASKS:
        files = []
        neon_s100 = ROOT / "Training Antigravity" / "progression_replays" / f"gemini_neon_{task_key}_final.json"
        astra_s100 = ROOT / "Training Codex" / "progression_replays" / f"astra_6_3_{task_key}_final.json"
        u1 = _copy_if(neon_s100, f"h2h_neon_{task_key}_s100.json")
        u2 = _copy_if(astra_s100, f"h2h_astra_{task_key}_s100.json")
        if u1:
            files.append({"label": "Gemini Neon (PPO-GRU)", "url": u1})
        if u2:
            files.append({"label": "Astra 6.3 V2 (ES-GRU)", "url": u2})
        if files:
            presets.append({
                "title": f"H2H · {task_title}",
                "subtitle": "Same seed (100) head-to-head in identical wind & gates/target",
                "files": files,
            })

    # 3. Learning Progression (Early -> Mid -> Final) on Boss Level & Visual Intercept
    for model_slug, folder, pretty in (
        ("gemini_neon", "Training Antigravity", "Gemini Neon"),
        ("astra_6_3", "Training Codex", "Astra 6.3 V2"),
    ):
        files = []
        for stage, nice in (("early", "Early (Untrained)"), ("mid", "Mid (Imitation)"), ("final", "Final (RL/ES)")):
            p = ROOT / folder / "progression_replays" / f"{model_slug}_engine_out_belly_landing_{stage}.json"
            u = _copy_if(p, f"prog_{model_slug}_boss_{stage}.json")
            if u:
                files.append({"label": nice, "url": u})
        if len(files) >= 2:
            presets.append({
                "title": f"Progression: {pretty} on Boss Level",
                "subtitle": "Early crash -> Mid -> Final engine-out belly landing (Seed 100)",
                "files": files,
            })

    (DOCS_DATA / "manifest.json").write_text(json.dumps({"presets": presets}, indent=2), encoding="utf-8")
    print(f"Published {len(presets)} replay presets into {DOCS_DATA}")


if __name__ == "__main__":
    main()
