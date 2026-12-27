"""Fast 4-worker Round-Robin League Tournament across all saved checkpoints."""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
for _p in (str(_HERE / "deps"), str(_HERE), str(_HERE / "Environment Claude")):
    if Path(_p).exists() and _p not in sys.path:
        sys.path.insert(0, _p)

from train_dogfight import VecDogfightEnv  # noqa: E402


def main() -> None:
    cands = sorted(Path(p) for p in glob.glob(str(_HERE / "weights" / "pool" / "*.npz")))
    for extra in (_HERE / "weights" / "fighter.npz",):
        if extra.exists():
            cands.append(extra)

    env = VecDogfightEnv(n_workers=4, envs_per_worker=1, seed=123)
    try:
        print(f"=== Evaluating {len(cands)} league candidates ===", flush=True)
        bench = {}
        for c in cands:
            name = c.name
            bench[name] = {}
            for opp in ("drone", "rookie", "ace", "sparring"):
                bench[name][opp] = env.eval_parallel(c, opp, rounds=16, seed_base=9100)
            bench[name]["ace_def"] = env.eval_parallel(c, "ace", rounds=8, seed_base=9600, scenario="defensive")
            b = bench[name]
            print(
                f"{name:18s} | drone={b['drone']['wins']:2d}/16(cr={b['drone']['crashes']}) "
                f"rookie={b['rookie']['wins']:2d}/16 "
                f"ace={b['ace']['wins']:2d}/16(acc={b['ace']['acc']*100:4.1f}%,hp={b['ace']['avg_hp_diff']:+5.1f}) "
                f"spar={b['sparring']['wins']:2d}/16 "
                f"def={b['ace_def']['wins']}/8",
                flush=True,
            )

        print("\n=== Head-to-Head Round Robin (12 rounds each pair) ===", flush=True)
        h2h_wins = {c.name: 0.0 for c in cands}
        h2h_games = {c.name: 0 for c in cands}
        h2h_hp = {c.name: 0.0 for c in cands}
        for i in range(len(cands)):
            for j in range(i + 1, len(cands)):
                r = env.eval_parallel(cands[i], str(cands[j]), rounds=12, seed_base=7500 + 31 * i + 7 * j)
                ni, nj = cands[i].name, cands[j].name
                wi = r["wins"] + 0.5 * r["draws"]
                wj = r["losses"] + 0.5 * r["draws"]
                h2h_wins[ni] += wi
                h2h_wins[nj] += wj
                h2h_games[ni] += r["rounds"]
                h2h_games[nj] += r["rounds"]
                h2h_hp[ni] += r["avg_hp_diff"]
                h2h_hp[nj] -= r["avg_hp_diff"]

        ranked = []
        for c in cands:
            n = c.name
            b = bench[n]
            h2h_wr = h2h_wins[n] / max(1, h2h_games[n])
            bench_wr = (
                0.15 * b["drone"]["win_rate"]
                + 0.15 * b["rookie"]["win_rate"]
                + 0.30 * b["ace"]["win_rate"]
                + 0.30 * b["sparring"]["win_rate"]
                + 0.10 * b["ace_def"]["win_rate"]
            )
            tot_cr = b["drone"]["crashes"] + b["rookie"]["crashes"] + b["ace"]["crashes"] + b["sparring"]["crashes"]
            combined = 0.55 * h2h_wr + 0.45 * bench_wr - 0.02 * tot_cr
            ranked.append((combined, h2h_wr, bench_wr, tot_cr, n, str(c)))
        ranked.sort(reverse=True)
        print("\n=== LEADERBOARD ===", flush=True)
        for comb, hwr, bwr, cr, n, path in ranked:
            print(f"{n:18s} | combined={comb:.3f} | league_h2h={hwr*100:5.1f}% | bench={bwr*100:5.1f}% | crashes={cr}", flush=True)

        winner_path = Path(ranked[0][5])
        out_summary = {
            "winner": ranked[0][4],
            "winner_path": str(winner_path),
            "leaderboard": [
                {"name": n, "combined": round(comb, 4), "league_h2h": round(hwr, 4), "bench": round(bwr, 4), "crashes": cr}
                for comb, hwr, bwr, cr, n, _ in ranked
            ],
            "bench": bench,
        }
        (_HERE / "weights" / "tournament_results.json").write_text(json.dumps(out_summary, indent=2), encoding="utf-8")
        print(f"\nCHAMPION SELECTED: {winner_path.name}", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
