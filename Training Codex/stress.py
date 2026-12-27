"""Extra validation with disjoint, non-official random seeds."""

from multiprocessing import Pool
import json
from pathlib import Path
from rollout import TASKS, run, stats

if __name__ == "__main__":
    rows = []
    with Pool(4) as pool:
        for shifted, start in [(False, 42100), (True, 42200)]:
            for k, task in enumerate(TASKS):
                batch = pool.map(
                    run,
                    [
                        (k, i, Path("weights") / (task + ".npz"), shifted, None)
                        for i in range(start, start + 24)
                    ],
                    chunksize=1,
                )
                rows.extend(batch)
                print(shifted, task, stats(batch), flush=True)
                Path("stress.json").write_text(json.dumps(rows, indent=2))
