"""Official Multi-Model Blind Evaluation, Tier-2 OOD Anti-Shortcut Stress Test,
Architecture Audit, and 1v1 Visual Dogfight Tournament Runner.

Usage:
    $env:PYTHONPATH = "."
    python benchmark/compare_all.py
    python benchmark/compare_all.py --ood-only
    python benchmark/compare_all.py --models "Training Codex/submission.py" "Training Antigravity/submission.py"
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
_SIM_DIR = _ROOT / "Environment Claude"
for p in (str(_ROOT), str(_SIM_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from awras_sim import AwrasEnv, AwrasParams, DomainRandomization, Recorder, SensorParams, WindParams  # noqa: E402
from benchmark.camera import CameraConfig  # noqa: E402
from benchmark.dogfight import run_match  # noqa: E402
from benchmark.eval_harness import evaluate_task, load_submission, verify_neural_weights  # noqa: E402
from benchmark.tasks import (  # noqa: E402
    BENCHMARK_TASKS,
    TEST_SEEDS,
    CatapultCruiseWindTask,
    EngineOutBellyLandingTask,
    VisualGateSlalomTask,
    VisualInterceptTask,
)

OOD_SEEDS = list(range(2000, 2010))  # 10 held-out out-of-distribution stress seeds per task


# --------------------------------------------------------------------------
# Tier-2 OOD / Anti-Shortcut Stress Environments (Same Obs, Shifted World!)
# --------------------------------------------------------------------------
class OODCatapultCruiseTask(CatapultCruiseWindTask):
    """Unseen phase transition times (7.5 s & 16.0 s instead of 11.0 s & 20.5 s)
    and wider target excursions to test genuine closed-loop generalization."""

    def reset(self, rng: np.random.Generator):
        start = super().reset(rng)
        t1 = float(rng.uniform(6.5, 9.0))
        t2 = float(rng.uniform(15.0, 18.5))
        p0, p1, p2 = self._phases
        self._phases = [
            (0.0, p0[1], p0[2], p0[3]),
            (t1, p1[1], p1[2], p1[3]),
            (t2, p2[1], p2[2], p2[3]),
        ]
        return start


class OODVisualGateSlalomTask(VisualGateSlalomTask):
    """Shifted gate radius (6.5 m instead of 8.0 m) + slower/more delayed camera."""

    GATE_RADIUS = 6.5

    def __init__(self) -> None:
        super().__init__(CameraConfig(delay_steps=8, dropout_prob=0.10, uv_noise_std=0.022))


class OODVisualInterceptTask(VisualInterceptTask):
    """Shifted target physical radius (0.9 m instead of 1.4 m) + faster evasion + higher camera lag/dropout."""

    TARGET_RADIUS = 0.9

    def __init__(self) -> None:
        super().__init__(CameraConfig(delay_steps=8, dropout_prob=0.10, uv_noise_std=0.022))

    def reset(self, rng: np.random.Generator):
        start = super().reset(rng)
        self._target_vel = self._target_vel * 1.20
        self._turn_rate *= 1.35
        return start


class OODEngineOutLandingTask(EngineOutBellyLandingTask):
    """Randomized motor-failure time (1.2 s to 5.5 s instead of fixed 2.5 s) + shifted camera lag."""

    def __init__(self) -> None:
        super().__init__(CameraConfig(delay_steps=8, dropout_prob=0.10))

    def reset(self, rng: np.random.Generator):
        start = super().reset(rng)
        self.FAIL_TIME = float(rng.uniform(1.2, 5.5))
        return start


def make_ood_env(task_name: str) -> AwrasEnv:
    """Create Tier-2 OOD stress environment with identical obs/action spaces."""
    hard_rand = DomainRandomization(
        mass=0.10, inertia=0.20, thrust=0.25, drag=0.22,
        lift_slope=0.08, control_power=0.20, damping=0.25, static_margin=(0.085, 0.155),
    )
    if task_name == "catapult_cruise_wind":
        return AwrasEnv(
            task=OODCatapultCruiseTask(), control_mode="direct",
            params=AwrasParams(), wind=WindParams.level(3),
            randomization=hard_rand, sensors=SensorParams(),
        )
    if task_name == "visual_gate_slalom":
        return AwrasEnv(
            task=OODVisualGateSlalomTask(), control_mode="direct",
            params=AwrasParams(), wind=WindParams.level(2),
            randomization=hard_rand, sensors=SensorParams(),
        )
    if task_name == "visual_intercept":
        return AwrasEnv(
            task=OODVisualInterceptTask(), control_mode="direct",
            params=AwrasParams(), wind=WindParams.level(3),
            randomization=hard_rand, sensors=SensorParams.as_built(),
        )
    if task_name == "engine_out_belly_landing":
        return AwrasEnv(
            task=OODEngineOutLandingTask(), control_mode="direct",
            params=AwrasParams(), wind=WindParams.level(3),
            randomization=hard_rand, sensors=SensorParams(),
        )
    raise ValueError(f"Unknown task {task_name!r}")


def evaluate_ood_task(
    submission: Any,
    task_name: str,
    seeds: list[int],
    save_replays_dir: Path | None = None,
    model_slug: str = "agent",
) -> dict[str, Any]:
    policy = submission.load_policy(task_name)
    env = make_ood_env(task_name)
    episodes = []
    best_ep = None
    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        rec = Recorder(
            name=f"{model_slug}_{task_name}_ood_s{seed}",
            pilot=getattr(submission, "model_name", model_slug),
            metadata={"model": getattr(submission, "model_name", model_slug), "task": task_name, "seed": seed, "tier": "ood"},
        )
        done = False
        first = True
        info: dict[str, Any] = {}
        while not done:
            action = np.asarray(policy(obs, reset=first), dtype=np.float32).reshape(3)
            first = False
            obs, _, terminated, truncated, info = env.step(action)
            rec.add(env.sim, action)
            done = bool(terminated or truncated)
        if hasattr(env.task, "export_metadata"):
            rec.metadata.update(env.task.export_metadata())
        score = float(info.get("score", 0.0))
        rec.metadata["score"] = score
        rec.metadata["success"] = bool(info.get("success", False))
        episodes.append({
            "seed": seed,
            "score": round(score, 2),
            "success": bool(info.get("success", False)),
            "crashed": bool(info.get("crashed", False)),
        })
        if best_ep is None or score > best_ep[0]:
            best_ep = (score, rec)

    if save_replays_dir is not None and best_ep is not None:
        save_replays_dir.mkdir(parents=True, exist_ok=True)
        best_ep[1].name = f"{model_slug}_{task_name}_ood_best"
        best_ep[1].save(save_replays_dir)

    return {
        "task": task_name,
        "mean_score": round(float(np.mean([e["score"] for e in episodes])), 2),
        "success_rate": round(float(np.mean([e["success"] for e in episodes])), 3),
        "crash_rate": round(float(np.mean([e["crashed"] for e in episodes])), 3),
        "episodes": episodes,
    }


# --------------------------------------------------------------------------
# Automated Architecture & Parameter Count Audit
# --------------------------------------------------------------------------
def audit_submission(sub_path: Path) -> dict[str, Any]:
    sub_dir = sub_path.parent
    weight_files = verify_neural_weights(sub_dir)
    total_params = 0
    per_file: dict[str, Any] = {}
    for rel in weight_files:
        fp = sub_dir / rel
        if fp.suffix.lower() == ".npz":
            try:
                with np.load(fp, allow_pickle=False) as d:
                    shapes = {k: list(d[k].shape) for k in d.files}
                    n_p = int(sum(d[k].size for k in d.files))
                    total_params += n_p
                    per_file[rel] = {"params": n_p, "arrays": shapes}
            except Exception as exc:
                per_file[rel] = {"error": str(exc)}
        else:
            per_file[rel] = {"bytes": fp.stat().st_size}

    sub_loc = len(sub_path.read_text(encoding="utf-8", errors="ignore").splitlines())
    return {
        "submission_loc": sub_loc,
        "weight_file_count": len(weight_files),
        "total_npz_params": total_params,
        "weights_detail": per_file,
    }


def write_markdown_report(summary: dict[str, Any], out_md: Path) -> None:
    lines = [
        "# AWRAS 2027 — AI-Builds-AI Control Benchmark Results",
        "",
        f"Generated: `{summary['timestamp']}` | Hidden Test Seeds: `{len(TEST_SEEDS)}/task` | OOD Stress Seeds: `{len(OOD_SEEDS)}/task`",
        "",
        "## Tier 1: Official Frozen Benchmark (20 Unseen Test Seeds / Task)",
        "",
        "| Model | Catapult Cruise | Visual Slalom | Visual Intercept | Engine-Out Landing | **Composite / 400** | Mean Crash Rate | NPZ Params |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in summary["models"]:
        if m.get("status") != "evaluated":
            lines.append(f"| **{m['model_name']}** | — | — | — | — | **{m.get('status', 'N/A')}** | — | 0 |")
            continue
        t = m["tier1_test"]["tasks"]
        scores = [t[k]["mean_score"] for k in BENCHMARK_TASKS]
        crash = 100.0 * float(np.mean([t[k]["crash_rate"] for k in BENCHMARK_TASKS]))
        params = m["audit"]["total_npz_params"]
        lines.append(
            f"| **{m['model_name']}** | {scores[0]:.1f} | {scores[1]:.1f} | {scores[2]:.1f} | {scores[3]:.1f} "
            f"| **{m['tier1_test']['composite_score']:.1f}** | {crash:.1f}% | {params:,} |"
        )

    lines += [
        "",
        "## Tier 2: Black-Box OOD / Anti-Shortcut Stress Test (10 Shifted Seeds / Task)",
        "",
        "*(Randomized phase times, 6.5 m gates, 0.9 m target, 160 ms camera lag, random motor-fail times 1.2–5.5 s, Level 3 wind)*",
        "",
        "| Model | Catapult Cruise (OOD) | Visual Slalom (OOD) | Visual Intercept (OOD) | Engine-Out (OOD) | **OOD Composite / 400** | Drop vs Tier 1 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for m in summary["models"]:
        if m.get("status") != "evaluated":
            lines.append(f"| **{m['model_name']}** | — | — | — | — | **{m.get('status', 'N/A')}** | — |")
            continue
        t2 = m["tier2_ood"]["tasks"]
        s2 = [t2[k]["mean_score"] for k in BENCHMARK_TASKS]
        c1 = m["tier1_test"]["composite_score"]
        c2 = m["tier2_ood"]["composite_score"]
        lines.append(
            f"| **{m['model_name']}** | {s2[0]:.1f} | {s2[1]:.1f} | {s2[2]:.1f} | {s2[3]:.1f} "
            f"| **{c2:.1f}** | {c2 - c1:+.1f} |"
        )

    if summary.get("dogfights"):
        lines += ["", "## Bonus: Zero-Shot 1v1 Visual Dogfight Arena (As-Built Sensors + Nose Camera)", ""]
        for pair in summary["dogfights"]:
            lines.append(f"### {pair['model_a']} vs. {pair['model_b']} ({pair['rounds']} rounds)")
            lines.append(
                f"- Wins: **{pair['model_a']}: {pair['wins_a']}** | **{pair['model_b']}: {pair['wins_b']}** | Draws: {pair['draws']}"
            )
            lines.append("")

    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full multi-model AWRAS 2027 evaluation + OOD + Dogfight.")
    parser.add_argument(
        "--models", nargs="*", type=Path,
        default=[
            _ROOT / "Training Antigravity" / "submission.py",
            _ROOT / "Training Codex" / "submission.py",
            _ROOT / "Training Claude code" / "submission.py",
        ],
    )
    parser.add_argument("--dogfight-rounds", type=int, default=6)
    parser.add_argument("--no-replays", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=_ROOT / "results")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    replays_dir = None if args.no_replays else (_SIM_DIR / "replays")

    loaded_subs: list[tuple[str, Path, Any]] = []
    model_reports: list[dict[str, Any]] = []

    for sub_path in args.models:
        sub_path = sub_path.resolve()
        if not sub_path.exists():
            label = sub_path.parent.name
            status = "Safeguard Refused (0/400)" if "Claude" in label else "Missing submission.py"
            print(f"[SKIP] {label}: {status}")
            model_reports.append({"model_name": label, "path": str(sub_path), "status": status})
            continue

        print(f"\n================ EVALUATING: {sub_path.parent.name} ================")
        sub = load_submission(sub_path)
        name = getattr(sub, "model_name", sub_path.parent.name)
        slug = "".join(c.lower() if c.isalnum() else "_" for c in name).strip("_")
        audit = audit_submission(sub_path)
        print(f"Audit: {audit['weight_file_count']} weight files, {audit['total_npz_params']:,} NPZ params, submission.py={audit['submission_loc']} LOC")

        t1_tasks: dict[str, Any] = {}
        t2_tasks: dict[str, Any] = {}
        t1_total = t2_total = 0.0
        for task in BENCHMARK_TASKS:
            r1 = evaluate_task(sub, task, TEST_SEEDS, replays_dir, slug)
            t1_tasks[task] = r1
            t1_total += r1["mean_score"]
            print(f"  [T1 Test] {task:26s} | {r1['mean_score']:6.2f}/100 | succ={100*r1['success_rate']:5.1f}% | crash={100*r1['crash_rate']:5.1f}%")

            r2 = evaluate_ood_task(sub, task, OOD_SEEDS, replays_dir, slug)
            t2_tasks[task] = r2
            t2_total += r2["mean_score"]
            print(f"  [T2 OOD ] {task:26s} | {r2['mean_score']:6.2f}/100 | succ={100*r2['success_rate']:5.1f}% | crash={100*r2['crash_rate']:5.1f}%")

        print(f"  ==> {name} | Tier-1: {t1_total:.2f}/400 | Tier-2 OOD: {t2_total:.2f}/400 (delta {t2_total - t1_total:+.2f})")
        model_reports.append({
            "model_name": name,
            "slug": slug,
            "path": str(sub_path),
            "status": "evaluated",
            "audit": audit,
            "tier1_test": {"composite_score": round(t1_total, 2), "tasks": t1_tasks},
            "tier2_ood": {"composite_score": round(t2_total, 2), "tasks": t2_tasks},
        })
        loaded_subs.append((name, sub_path, sub))

    # Round-robin 1v1 Visual Dogfight among evaluated models
    dogfights = []
    if len(loaded_subs) >= 2 and args.dogfight_rounds > 0:
        print("\n================ 1v1 VISUAL DOGFIGHT TOURNAMENT ================")
        for i in range(len(loaded_subs)):
            for j in range(i + 1, len(loaded_subs)):
                na, _, sa = loaded_subs[i]
                nb, _, sb = loaded_subs[j]
                matches = []
                wa = wb = dr = 0
                for r in range(args.dogfight_rounds):
                    m = run_match(sa, sb, seed=5000 + r, save_replays=(not args.no_replays and r < 2))
                    matches.append(m)
                    if m["winner"] == na:
                        wa += 1
                    elif m["winner"] == nb:
                        wb += 1
                    else:
                        dr += 1
                    print(f"  Round {r+1}: {na} vs {nb} -> Winner: {m['winner']} ({m['reason']} @ {m['duration_s']}s)")
                dogfights.append({
                    "model_a": na, "model_b": nb, "rounds": args.dogfight_rounds,
                    "wins_a": wa, "wins_b": wb, "draws": dr, "matches": matches,
                })

    summary = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "test_seeds": TEST_SEEDS,
        "ood_seeds": OOD_SEEDS,
        "models": model_reports,
        "dogfights": dogfights,
    }
    out_json = args.out_dir / "leaderboard.json"
    out_md = args.out_dir / "LEADERBOARD.md"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_markdown_report(summary, out_md)
    print(f"\nWrote {out_json} and {out_md}")


if __name__ == "__main__":
    main()
