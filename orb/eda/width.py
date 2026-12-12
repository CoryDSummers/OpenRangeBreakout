"""Win rate and mean R by or_width_atr decile (dev split only).

decile_table: Cory. plot_deciles: Claude (Dec 9, noted in AI Usage).

Usage:
    python -u -m orb.eda.width
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")            # save to files only, never open a window
import matplotlib.pyplot as plt
import pandas as pd

from orb.eda.load import FIGURE_DIR, load_dev

def decile_table(dev : pd.DataFrame, feature):
    bins = pd.qcut(dev[feature], 10, labels=False)
    return dev.groupby(bins).agg(
        n=("label", "size"),
        win_rate=("label", "mean"),
        mean_r=("r_multiple", "mean"),
        lo=(feature, "min"),
        hi=(feature, "max"),
    )


def plot_deciles(table: pd.DataFrame, feature: str, base_rate: float) -> Path:
    """Two stacked panels: win rate and mean R per decile. Returns the PNG path."""
    fig, (ax_win, ax_r) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    x = table.index

    ax_win.bar(x, table["win_rate"])
    ax_win.axhline(base_rate, color="gray", linestyle="--",
                   label=f"all trades ({base_rate:.3f})")
    ax_win.set_ylabel("win rate")
    ax_win.legend()

    # Red bars for negative mean R make the sign change easy to see
    colors = ["tab:blue" if r >= 0 else "tab:red" for r in table["mean_r"]]
    ax_r.bar(x, table["mean_r"], color=colors)
    ax_r.axhline(0, color="black", linewidth=0.8)
    ax_r.set_ylabel("mean R (before costs)")
    ax_r.set_xlabel(f"{feature} decile (0 = smallest)")
    ax_r.set_xticks(x)

    fig.suptitle(f"{feature}: win rate and mean R by decile "
                 f"(dev, n = {table['n'].sum():,})")
    fig.tight_layout()

    out_dir = Path(FIGURE_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"deciles_{feature}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"saved {out}", flush=True)
    return out


def main():
    dev = load_dev()
    table = decile_table(dev, "or_width_atr")
    print(table, flush=True)
    plot_deciles(table, "or_width_atr", dev["label"].mean())


if __name__ == "__main__":
    main()
