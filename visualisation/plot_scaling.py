"""Scaling plots: median iterations / time / convergence rate vs n for each
function and algorithm."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SUMMARY = ROOT / "results" / "summary.csv"
OUT_DIR = ROOT / "results" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    df = pd.read_csv(SUMMARY)
    funcs = sorted(df["func"].unique())
    algos = sorted(df["algo"].unique())

    for metric, ylabel, ylog in [
        ("iterations", "iterations (median)", True),
        ("time_ms", "time, ms (median)", True),
        ("converged", "share converged", False),
    ]:
        fig, axes = plt.subplots(1, len(funcs), figsize=(5 * len(funcs), 4), sharey=True)
        if len(funcs) == 1:
            axes = [axes]
        for ax, fn in zip(axes, funcs):
            sub = df[df["func"] == fn]
            for algo in algos:
                s = sub[sub["algo"] == algo]
                if metric == "converged":
                    g = s.groupby("n")[metric].mean()
                else:
                    g = s.groupby("n")[metric].median()
                ax.plot(g.index, g.values, "-o", label=algo)
            ax.set_title(fn)
            ax.set_xlabel("n")
            if ylog:
                ax.set_yscale("log")
        axes[0].set_ylabel(ylabel)
        axes[-1].legend(fontsize=8, bbox_to_anchor=(1.02, 1.0), loc="upper left")
        fig.tight_layout()
        out = OUT_DIR / f"scaling_{metric}.png"
        fig.savefig(out, dpi=130, bbox_inches="tight")
        plt.close(fig)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
