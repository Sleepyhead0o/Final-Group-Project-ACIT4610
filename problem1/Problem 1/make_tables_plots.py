import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from tsp_loader import distance_matrix, load_tsplib, tour_length, validate_tour  # noqa: E402

MOVE_LABEL = {"swap": "Swap", "reverse": "Segment reversal"}
MOVE_COLOR = {"swap": "tab:orange", "reverse": "tab:blue"}


def to_markdown(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines) + "\n"


def save_table(df, display, path_stem):
    df.to_csv(path_stem.with_suffix(".csv"), index=False)
    path_stem.with_suffix(".md").write_text(to_markdown(display))
    print(f"\n{path_stem.name}\n" + to_markdown(display))


def histories_matrix(hist, prefix):
    keys = sorted(k for k in hist.files if k.startswith(prefix))
    return np.vstack([hist[k] for k in keys]), keys


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results-dir", default=str(ROOT / "results"))
    p.add_argument("--data-dir", default=str(ROOT / "data"))
    args = p.parse_args()
    res = Path(args.results_dir)
    tables, figs = res / "tables", res / "figures"
    tables.mkdir(exist_ok=True)
    figs.mkdir(exist_ok=True)

    # ------------------------------------------------------------ Part A
    tsp = pd.read_csv(res / "tsp_runs.csv")
    th = np.load(res / "tsp_histories.npz")

    g = tsp.groupby(["instance", "cities", "optimum", "move"], sort=False)
    a = g.agg(best=("final_length", "min"), mean=("final_length", "mean"),
              std=("final_length", "std"), mean_gap_pct=("gap_percent", "mean"),
              mean_runtime_s=("runtime_s", "mean")).reset_index()
    a_disp = a.copy()
    a_disp["move"] = a_disp["move"].map(MOVE_LABEL)
    a_disp["mean"] = a_disp["mean"].map("{:.1f}".format)
    a_disp["std"] = a_disp["std"].map("{:.1f}".format)
    a_disp["mean_gap_pct"] = a_disp["mean_gap_pct"].map("{:.2f}".format)
    a_disp["mean_runtime_s"] = a_disp["mean_runtime_s"].map("{:.3f}".format)
    save_table(a, a_disp, tables / "tsp_summary")

    # convergence plots (berlin52, ch150)
    for name in ("berlin52", "ch150"):
        if name not in set(tsp["instance"]):
            continue
        opt = int(tsp.loc[tsp["instance"] == name, "optimum"].iloc[0])
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for move in ("swap", "reverse"):
            mat, keys = histories_matrix(th, f"{name}__{move}__")
            x = np.arange(1, mat.shape[1] + 1)
            ax.plot(x, mat.mean(axis=0), color=MOVE_COLOR[move],
                    label=f"{MOVE_LABEL[move]} (mean of {len(keys)} runs)")
        ax.axhline(opt, color="k", linestyle="--", label=f"Optimal length ({opt})")
        ax.set_xlabel("Objective evaluations")
        ax.set_ylabel("Mean best-so-far tour length (distance units)")
        ax.set_title(f"{name}: convergence of the Bees Algorithm")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(figs / f"convergence_{name}.png", dpi=200)
        plt.close(fig)

    # berlin52 route plot: shortest valid tour over both neighbourhoods and all runs
    if "berlin52" in set(tsp["instance"]):
        sub = tsp[tsp["instance"] == "berlin52"]
        best = sub.loc[sub["final_length"].idxmin()]
        inst = load_tsplib(Path(args.data_dir) / "berlin52.tsp")
        D = distance_matrix(inst["coords"])
        tour = np.array([int(c) for c in best["tour"].split()]) - 1
        assert validate_tour(tour, inst["dimension"])
        assert tour_length(tour, D) == best["final_length"]
        closed = np.append(tour, tour[0])
        xy = inst["coords"]
        fig, ax = plt.subplots(figsize=(7, 6))
        ax.plot(xy[closed, 0], xy[closed, 1], "-", color="tab:blue", lw=1.3, zorder=1)
        ax.scatter(xy[:, 0], xy[:, 1], s=18, color="k", zorder=2)
        ax.scatter(*xy[tour[0]], s=140, color="red", marker="*", zorder=3,
                   label="Start/end: city 1 (return leg drawn)")
        ax.set_aspect("equal")
        ax.set_xlabel("x coordinate")
        ax.set_ylabel("y coordinate")
        ax.set_title(f"berlin52 shortest tour found: {MOVE_LABEL[best['move']]}, "
                     f"seed {int(best['seed'])}\nlength {int(best['final_length'])} "
                     f"(optimal {int(best['optimum'])}), gap {best['gap_percent']:.2f}%")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1))
        fig.tight_layout()
        fig.savefig(figs / "route_berlin52.png", dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"Route plot: berlin52, move={best['move']}, seed={int(best['seed'])}, "
              f"length={int(best['final_length'])}, gap={best['gap_percent']:.2f}%")

    # ------------------------------------------------------------ Part B
    cont = pd.read_csv(res / "continuous_runs.csv")
    ch = np.load(res / "continuous_histories.npz")

    g = cont.groupby(["function", "dim"], sort=False)
    b = g.agg(best=("final_value", "min"), mean=("final_value", "mean"),
              std=("final_value", "std"), mean_runtime_s=("runtime_s", "mean")).reset_index()
    b_disp = b.copy()
    for c in ("best", "mean", "std"):
        b_disp[c] = b_disp[c].map("{:.4e}".format)
    b_disp["mean_runtime_s"] = b_disp["mean_runtime_s"].map("{:.3f}".format)
    save_table(b, b_disp, tables / "continuous_summary")

    # Rastrigin D = 10 convergence (log10 y axis)
    mat, keys = histories_matrix(ch, "rastrigin__10__")
    x = np.arange(1, mat.shape[1] + 1)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for row in mat:
        ax.plot(x, row, color="tab:blue", alpha=0.15, lw=0.8)
    ax.plot(x, mat.mean(axis=0), color="tab:blue", lw=2,
            label=f"Mean best-so-far ({len(keys)} runs)")
    ax.set_yscale("log")
    ax.set_xlabel("Objective evaluations")
    ax.set_ylabel("Best-so-far objective value (log10 scale)")
    ax.set_title("Rastrigin, D = 10: convergence of the Bees Algorithm")
    ax.legend()
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(figs / "convergence_rastrigin_D10.png", dpi=200)
    plt.close(fig)

    # D = 30 boxplots, four panels
    funcs = ["sphere", "rosenbrock", "rastrigin", "ackley"]
    fig, axes = plt.subplots(2, 2, figsize=(8, 7))
    for ax, name in zip(axes.ravel(), funcs):
        vals = cont[(cont["function"] == name) & (cont["dim"] == 30)]["final_value"]
        ax.boxplot(vals, widths=0.5)
        ax.set_title(f"{name.capitalize()} (D = 30)")
        ax.set_xticks([1], [f"BA, {len(vals)} runs"])
        ax.set_ylabel("Final objective value")
        ax.grid(alpha=0.3, axis="y")
    fig.suptitle("Final objective values after 30,000 evaluations (D = 30)")
    fig.tight_layout()
    fig.savefig(figs / "boxplots_D30.png", dpi=200)
    plt.close(fig)

    print(f"\nTables in {tables}\nFigures in {figs}")


if __name__ == "__main__":
    main()