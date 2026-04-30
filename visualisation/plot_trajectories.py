"""For each 2D test function: contour map of f with each optimizer's trajectory
overlaid, plus a log-scale convergence-error curve f(x_k) - f*."""
from __future__ import annotations

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TRAJ_DIR = ROOT / "results" / "trajectories"
OUT_DIR = ROOT / "results" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def rosenbrock(x, y):
    return 100.0 * (y - x * x) ** 2 + (1.0 - x) ** 2


def rastrigin(x, y, A=10.0):
    return 2 * A + (x ** 2 - A * np.cos(2 * np.pi * x)) + (y ** 2 - A * np.cos(2 * np.pi * y))


def desmos(x, y, A=0.5):
    return x ** 2 + y ** 2 + A * (1 - np.cos(2 * np.pi * x)) + A * (1 - np.cos(2 * np.pi * y))


SURFACES = {
    "rosenbrock": (rosenbrock, (-2.0, 2.0, -1.0, 3.0), 0.0),
    "rastrigin":  (rastrigin,  (-3.0, 3.0, -3.0, 3.0), 0.0),
    "desmos":     (desmos,     (-3.0, 3.0, -3.0, 3.0), 0.0),
}


def plot_function(name: str) -> None:
    f, (xmin, xmax, ymin, ymax), f_star = SURFACES[name]
    xs = np.linspace(xmin, xmax, 300)
    ys = np.linspace(ymin, ymax, 300)
    X, Y = np.meshgrid(xs, ys)
    Z = f(X, Y)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    levels = np.logspace(-1, np.log10(max(Z.max(), 1.1)), 25)
    ax1.contour(X, Y, Z, levels=levels, cmap="viridis", linewidths=0.6)
    ax1.set_title(f"{name}: trajectories (n=2)")
    ax1.set_xlabel("x0"); ax1.set_ylabel("x1")

    paths = sorted(TRAJ_DIR.glob(f"{name}_*.csv"))
    cmap = plt.get_cmap("tab10")
    for i, p in enumerate(paths):
        df = pd.read_csv(p)
        if "x0" not in df.columns:
            continue
        algo = p.stem[len(name) + 1:]
        ax1.plot(df["x0"], df["x1"], "-o", ms=2, lw=1.0, color=cmap(i % 10), label=algo)

        err = np.maximum(df["f"] - f_star, 1e-16)
        ax2.semilogy(df["iter"], err, color=cmap(i % 10), label=algo)

    ax1.legend(fontsize=8, loc="upper right")
    ax2.set_title(f"{name}: f(x_k) - f*")
    ax2.set_xlabel("iteration"); ax2.set_ylabel("f - f* (log)")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    out = OUT_DIR / f"trajectory_{name}.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"wrote {out}")


def main() -> None:
    if not TRAJ_DIR.exists():
        raise SystemExit("results/trajectories not found — run `make bench` first")
    for name in SURFACES:
        plot_function(name)


if __name__ == "__main__":
    main()
