"""Class balance and how trades end (dev split only).

Written by Claude (Dec 9), noted in AI Usage.

Prints the label balance and, per exit reason, its share and mean R. Saves a histogram
of r_multiple. These outcome columns are plotted here but are never model inputs.

Usage:
    python -u -m orb.eda.outcomes
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from orb.eda.load import FIGURE_DIR, load_dev


def exit_table(dev: pd.DataFrame) -> pd.DataFrame:
    table = dev.groupby("exit_reason").agg(n=("label", "size"), mean_r=("r_multiple", "mean"))
    table["share"] = table["n"] / table["n"].sum()
    return table.sort_values("n", ascending=False)[["n", "share", "mean_r"]]


def plot_r_hist(dev: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(dev["r_multiple"].clip(-1.5, 1.6), bins=62)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("R multiple per trade (clipped to [-1.5, 1.6])")
    ax.set_ylabel("trades")
    ax.set_title(f"Trade outcomes (dev, n = {len(dev):,}): spikes at -1R (stop) and +1.5R (target)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"saved {path}", flush=True)


def main():
    dev = load_dev()
    print(f"\nwin rate {dev['label'].mean():.4f}   mean R {dev['r_multiple'].mean():+.4f}"
          f"   (always predicting 'loss' would be {1 - dev['label'].mean():.1%} accurate)",
          flush=True)
    print("\nby exit reason:", flush=True)
    print(exit_table(dev).to_string(float_format=lambda v: f"{v:.4f}"), flush=True)
    out_dir = Path(FIGURE_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_r_hist(dev, out_dir / "r_multiple_hist.png")


if __name__ == "__main__":
    main()
