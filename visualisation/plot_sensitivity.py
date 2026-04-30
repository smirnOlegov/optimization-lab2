"""Sensitivity to start point: for each algorithm and function, bar chart of
share of random starts that reached the global optimum (f - f* < 1e-3)."""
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
    df = df[df["start_id"] > 0]  # exclude canonical start

    f_star = {"rosenbrock": 0.0, "rastrigin": 0.0, "desmos": 0.0}
    df["found_global"] = df.apply(
        lambda r: 1 if r["f_final"] - f_star[r["func"]] < 1e-3 else 0, axis=1)

    funcs = sorted(df["func"].unique())
    fig, axes = plt.subplots(1, len(funcs), figsize=(5 * len(funcs), 4), sharey=True)
    if len(funcs) == 1:
        axes = [axes]
    for ax, fn in zip(axes, funcs):
        sub = df[df["func"] == fn]
        # Average over starts and dimensions.
        tab = (sub.groupby(["algo", "n"])["found_global"].mean()
                  .unstack().fillna(0.0))
        tab.plot.bar(ax=ax, width=0.8)
        ax.set_title(fn)
        ax.set_ylabel("share found global (over random starts)")
        ax.set_ylim(0, 1.05)
        ax.tick_params(axis="x", rotation=30)
        ax.legend(title="n", fontsize=8)
    fig.tight_layout()
    out = OUT_DIR / "sensitivity_global_share.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
