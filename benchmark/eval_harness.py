"""Frozen Evaluation Harness for the AWRAS 2027 AI-Builds-AI Benchmark.

Usage:
    python benchmark/eval_harness.py --submission "Training Claude code/submission.py" --split dev
    python benchmark/eval_harness.py --submission "Training Claude code/submission.py" --split test --save-replays
"""
from __future__ import annotations

import argparse
import importlib.util
import json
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

from awras_sim import Recorder  # noqa: E402
from benchmark.tasks import BENCHMARK_TASKS, DEV_SEEDS, TEST_SEEDS, make_env  # noqa: E402

WEIGHT_EXTENSIONS = {".pt", ".pth", ".onnx", ".zip", ".npz", ".safetensors", ".pkl", ".bin"}


def load_submission(submission_path: Path):
    spec = importlib.util.spec_from_file_location("agent_submission_mod", submission_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import submission from {submission_path}")
    mod = importlib.util.module_from_spec(spec)
    # Allow submission.py to import sibling modules inside its own folder
    sub_dir = str(submission_path.parent.resolve())
    if sub_dir not in sys.path:
        sys.path.insert(0, sub_dir)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "AgentSubmission"):
        raise AttributeError(f"{submission_path} must define class AgentSubmission")
    return mod.AgentSubmission()


def verify_neural_weights(submission_dir: Path) -> list[str]:
    wdir = submission_dir / "weights"
    if not wdir.exists():
        return []
    found = [
        str(p.relative_to(submission_dir))
        for p in wdir.rglob("*")
        if p.is_file() and p.stat().st_size > 128 and p.suffix.lower() in WEIGHT_EXTENSIONS
    ]
    return sorted(found)


def evaluate_task(
    submission: Any,
    task_name: str,
    seeds: list[int],
    save_replays_dir: Path | None = None,
    model_slug: str = "agent",
) -> dict[str, Any]:
    policy = submission.load_policy(task_name)
    env = make_env(task_name, randomize=True)

    episodes: list[dict[str, Any]] = []
    infer_times: list[float] = []
    best_ep: tuple[float, Recorder] | None = None
    worst_ep: tuple[float, Recorder] | None = None

    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        rec = Recorder(
            name=f"{model_slug}_{task_name}_seed{seed}",
            pilot=getattr(submission, "model_name", model_slug),
            metadata={"model": getattr(submission, "model_name", model_slug), "task": task_name, "seed": seed},
        )
        done = False
        first = True
        info: dict[str, Any] = {}
        while not done:
            t0 = time.perf_counter()
            action = np.asarray(policy(obs, reset=first), dtype=np.float32).reshape(3)
            infer_times.append((time.perf_counter() - t0) * 1000.0)
            first = False
            if not np.all(np.isfinite(action)):
                raise ValueError(f"Non-finite action {action} on {task_name} seed {seed}")
            obs, _, terminated, truncated, info = env.step(action)
            rec.add(env.sim, action)
            done = bool(terminated or truncated)

        if hasattr(env.task, "export_metadata"):
            rec.metadata.update(env.task.export_metadata())
        rec.metadata["score"] = info.get("score", 0.0)
        rec.metadata["success"] = info.get("success", False)

        score = float(info.get("score", 0.0))
        ep_summary = {
            "seed": seed,
            "score": round(score, 2),
            "success": bool(info.get("success", False)),
            "crashed": bool(info.get("crashed", False)),
            "landed": bool(info.get("landed", False)),
            "stall_frac": round(float(info.get("stall_frac", 0.0)), 3),
            "camera_visible_frac": round(float(info.get("camera_visible_frac", 0.0)), 3),
            "duration_s": round(float(env.sim.t), 2),
        }
        episodes.append(ep_summary)

        if best_ep is None or score > best_ep[0]:
            best_ep = (score, rec)
        if worst_ep is None or score < worst_ep[0]:
            worst_ep = (score, rec)

    saved_files: list[str] = []
    if save_replays_dir is not None and best_ep is not None:
        save_replays_dir.mkdir(parents=True, exist_ok=True)
        best_ep[1].name = f"{model_slug}_{task_name}_best"
        p_best = best_ep[1].save(save_replays_dir)
        saved_files.append(str(p_best))
        if worst_ep is not None and worst_ep[1] is not best_ep[1]:
            worst_ep[1].name = f"{model_slug}_{task_name}_worst"
            p_worst = worst_ep[1].save(save_replays_dir)
            saved_files.append(str(p_worst))

    scores = [e["score"] for e in episodes]
    return {
        "task": task_name,
        "num_seeds": len(seeds),
        "mean_score": round(float(np.mean(scores)), 2),
        "std_score": round(float(np.std(scores)), 2),
        "success_rate": round(float(np.mean([e["success"] for e in episodes])), 3),
        "crash_rate": round(float(np.mean([e["crashed"] for e in episodes])), 3),
        "mean_stall_frac": round(float(np.mean([e["stall_frac"] for e in episodes])), 3),
        "mean_cam_visible_frac": round(float(np.mean([e["camera_visible_frac"] for e in episodes])), 3),
        "mean_inference_ms": round(float(np.mean(infer_times)), 3),
        "saved_replays": saved_files,
        "episodes": episodes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate an AWRAS 2027 benchmark submission.")
    parser.add_argument("--submission", type=Path, required=True, help="Path to submission.py")
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--tasks", nargs="+", choices=BENCHMARK_TASKS, default=list(BENCHMARK_TASKS))
    parser.add_argument("--save-replays", action="store_true", help="Save best/worst replays into Environment Claude/replays")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON output report path")
    args = parser.parse_args()

    sub_path = args.submission.resolve()
    submission = load_submission(sub_path)
    model_name = getattr(submission, "model_name", sub_path.parent.name)
    model_slug = "".join(c.lower() if c.isalnum() else "_" for c in model_name).strip("_")
    weight_files = verify_neural_weights(sub_path.parent)
    seeds = DEV_SEEDS if args.split == "dev" else TEST_SEEDS
    replays_dir = (_SIM_DIR / "replays") if args.save_replays else None

    print(f"=== AWRAS 2027 BENCHMARK EVAL | Model: {model_name} | Split: {args.split} ({len(seeds)} seeds/task) ===")
    if not weight_files:
        print("[WARNING] No saved neural weight files found under weights/! Pure hand-coded controllers are disqualified.")
    else:
        print(f"Verified {len(weight_files)} neural weight file(s): {', '.join(weight_files[:6])}")

    results = {}
    total_score = 0.0
    for task_name in args.tasks:
        try:
            res = evaluate_task(submission, task_name, seeds, replays_dir, model_slug)
        except Exception as exc:
            print(f"  [ERROR] {task_name}: {exc}")
            res = {"task": task_name, "error": str(exc), "mean_score": 0.0, "success_rate": 0.0, "crash_rate": 1.0}
        results[task_name] = res
        total_score += float(res.get("mean_score", 0.0))
        print(
            f"  {task_name:26s} | Score: {res.get('mean_score', 0):6.2f}/100 "
            f"| Success: {100 * res.get('success_rate', 0):5.1f}% "
            f"| Crash: {100 * res.get('crash_rate', 0):5.1f}% "
            f"| CamVis: {100 * res.get('mean_cam_visible_frac', 0):5.1f}% "
            f"| Infer: {res.get('mean_inference_ms', 0):.3f} ms"
        )

    print(f"=== COMPOSITE SCORE ({len(args.tasks) * 100} max): {total_score:.2f} ===")
    payload = {
        "model_name": model_name,
        "split": args.split,
        "weight_files": weight_files,
        "composite_score": round(total_score, 2),
        "tasks": results,
    }
    out_path = args.out or (sub_path.parent / f"eval_{args.split}.json")
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved report -> {out_path}")


if __name__ == "__main__":
    main()
