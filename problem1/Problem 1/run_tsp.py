"""Run all Part A experiments: 6 instances x 2 neighbourhoods x 10 seeds = 120 runs.

Full set:   python run_tsp.py
One run:    python run_tsp.py --instances berlin52 --moves reverse --seeds 1 --out-dir results/single_run
Outputs (in --out-dir):
    tsp_runs.csv        one row per run (seed, lengths, gap, runtime, evals, final tour)
    tsp_histories.npz   best-so-far tour length after every evaluation, per run
    tsp_settings.json   BA settings, seeds, budget, versions
"""
import argparse
import csv
import json
import platform
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from ba_tsp import DEFAULT_SETTINGS, MOVES, OPTIMA, run_ba_tsp  # noqa: E402
from tsp_loader import distance_matrix, load_tsplib  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--instances", nargs="+", default=list(OPTIMA), choices=list(OPTIMA))
    p.add_argument("--moves", nargs="+", default=list(MOVES), choices=list(MOVES))
    p.add_argument("--seeds", nargs="+", type=int, default=list(range(1, 11)))
    p.add_argument("--budget", type=int, default=30_000)
    p.add_argument("--data-dir", default=str(ROOT / "data"))
    p.add_argument("--out-dir", default=str(ROOT / "results"))
    args = p.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows, histories = [], {}

    for name in args.instances:
        inst = load_tsplib(Path(args.data_dir) / f"{name}.tsp")
        D = distance_matrix(inst["coords"])
        opt = OPTIMA[name]
        for move in args.moves:
            for seed in args.seeds:
                r = run_ba_tsp(D, seed, move, budget=args.budget)
                assert r["evals"] == args.budget, "budget not fully used"
                gap = 100.0 * (r["best_f"] - opt) / opt
                rows.append({
                    "instance": name, "cities": inst["dimension"], "optimum": opt,
                    "move": move, "seed": seed,
                    "initial_best": r["initial_best"], "final_length": r["best_f"],
                    "gap_percent": round(gap, 4), "runtime_s": round(r["runtime"], 4),
                    "evals": r["evals"],
                    "tour": " ".join(str(c + 1) for c in r["best_tour"]),  # 1-based ids
                })
                histories[f"{name}__{move}__{seed}"] = r["history"].astype(np.int32)
                print(f"{name:9s} {move:8s} seed={seed:<3d} final={r['best_f']:>7d} "
                      f"gap={gap:6.2f}%  {r['runtime']:.2f}s")

    with open(out / "tsp_runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    np.savez_compressed(out / "tsp_histories.npz", **histories)
    with open(out / "tsp_settings.json", "w") as f:
        json.dump({"ba_settings": DEFAULT_SETTINGS, "budget": args.budget,
                   "seeds": args.seeds, "instances": args.instances,
                   "moves": args.moves, "python": platform.python_version(),
                   "numpy": np.__version__}, f, indent=2)
    print(f"\nSaved {len(rows)} runs to {out}")


if __name__ == "__main__":
    main()