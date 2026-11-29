"""Run all Part B experiments: 4 functions x D in {10, 30} x 10 seeds = 80 runs.

Full set:   python run_continuous.py
One run:    python run_continuous.py --functions rastrigin --dims 10 --seeds 1 --out-dir results/single_run
Outputs (in --out-dir):
    continuous_runs.csv        one row per run (seed, values, runtime, evals, final vector)
    continuous_histories.npz   best-so-far objective after every evaluation, per run
    continuous_settings.json   BA settings, bounds, seeds, budget, versions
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
from ba_continuous import DEFAULT_SETTINGS, run_ba_continuous  # noqa: E402
from functions import FUNCTIONS  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--functions", nargs="+", default=list(FUNCTIONS), choices=list(FUNCTIONS))
    p.add_argument("--dims", nargs="+", type=int, default=[10, 30])
    p.add_argument("--seeds", nargs="+", type=int, default=list(range(1, 11)))
    p.add_argument("--budget", type=int, default=30_000)
    p.add_argument("--out-dir", default=str(ROOT / "results"))
    args = p.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows, histories = [], {}

    for name in args.functions:
        func, lo, hi, _ = FUNCTIONS[name]   # known minimiser is NOT used in the search
        for dim in args.dims:
            for seed in args.seeds:
                r = run_ba_continuous(func, lo, hi, dim, seed, budget=args.budget)
                assert r["evals"] == args.budget, "budget not fully used"
                rows.append({
                    "function": name, "dim": dim, "seed": seed,
                    "initial_best": r["initial_best"], "final_value": r["best_f"],
                    "runtime_s": round(r["runtime"], 4), "evals": r["evals"],
                    "vector": " ".join(repr(float(v)) for v in r["best_x"]),
                })
                histories[f"{name}__{dim}__{seed}"] = r["history"]
                print(f"{name:11s} D={dim:<3d} seed={seed:<3d} "
                      f"final={r['best_f']:.4e}  {r['runtime']:.2f}s")

    with open(out / "continuous_runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    np.savez_compressed(out / "continuous_histories.npz", **histories)
    with open(out / "continuous_settings.json", "w") as f:
        json.dump({"ba_settings": DEFAULT_SETTINGS, "budget": args.budget,
                   "seeds": args.seeds, "functions": args.functions,
                   "bounds": {k: [FUNCTIONS[k][1], FUNCTIONS[k][2]] for k in FUNCTIONS},
                   "dims": args.dims, "python": platform.python_version(),
                   "numpy": np.__version__}, f, indent=2)
    print(f"\nSaved {len(rows)} runs to {out}")


if __name__ == "__main__":
    main()