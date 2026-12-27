"""Resolve a complete ES checkpoint lineage and regenerate seed 100 footage."""

from pathlib import Path
import re, json, csv, shutil, sys
from multiprocessing import Pool
from rollout import run, stats, DEV_SEEDS, TASKS
import numpy as np


def stage_elapsed(k, stage):
    text = Path(f"logs/bc{stage}.log").read_text(encoding="utf8")
    return float(re.search(rf"done {k} {stage} ([.0-9]+)", text)[1])


def lineage(k, name):
    # Each evolution experiment begins at an imitation or earlier ES checkpoint.
    if name.startswith("bc"):
        return int(name[2:]), []
    tag, n = re.fullmatch("([a-z]+)([0-9]+)", name).groups()
    log = json.loads(Path(f"logs/{k}_{tag}.json").read_text())
    stage, history = lineage(k, log[0]["initial"])
    return stage, history + [log[: int(n)]]


def export(winners):
    details = {}
    Path("weights").mkdir(exist_ok=True)
    Path("checkpoints/progression").mkdir(exist_ok=True)
    Path("progression_replays").mkdir(exist_ok=True)
    with Pool(4) as pool, open("training_log.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["task", "step", "wall_time_s", "mean_reward", "dev_score"])
        for k, (name, winner) in enumerate(zip(TASKS, winners)):
            stage, history = lineage(k, winner)
            t = 0.0
            step = 0
            interactions = 0
            rows = []

            def record(label, scores):
                out.writerow([name, step, round(t, 3), round(scores[0], 6), round(scores[1], 6)])
                rows.append(dict(checkpoint=label, step=step, seconds=t, dev=list(scores)))
                f.flush()

            for i in range(-1, stage + 1):
                label = "early" if i < 0 else "bc" + str(i)
                src = f"checkpoints/{k}_{label}.npz"
                if i >= 0:
                    t += stage_elapsed(k, i)
                    step += [2200, 1600, 2200, 3800][i]
                results = pool.map(run, [(k, s, src, False, None) for s in DEV_SEEDS])
                record(label, stats(results))
                print(name, label, step, np.round(stats(results), 3), flush=True)
            for group in history:
                base = t
                for g in group:
                    step += 1
                    t = base + g["elapsed"]
                    if "dev" in g:
                        record(g["checkpoint"], g["dev"])
                interactions += group[-1]["steps"]
            assert rows[-1]["checkpoint"] == winner
            shutil.copyfile(f"checkpoints/{k}_{winner}.npz", f"weights/{name}.npz")
            args = []
            for label, checkpoint in [("early", "early"), ("mid", "bc0"), ("final", winner)]:
                path = f"checkpoints/progression/{name}_{label}.npz"
                shutil.copyfile(f"checkpoints/{k}_{checkpoint}.npz", path)
                args.append((k, 100, path, False, label))
            rec = pool.map(run, args)
            print(name, winner, interactions, [round(r["score"], 2) for r in rec], flush=True)
            details[name] = dict(winner=winner, es_steps=interactions, history=rows, replays=rec)
            Path("lineage.json").write_text(json.dumps(details, indent=2))


if __name__ == "__main__":
    assert len(sys.argv) == 5
    export(sys.argv[1:])
