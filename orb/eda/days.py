"""Do trades on the same day win or lose together? And does the edge drift over time?

Written by Claude (Dec 9), noted in AI Usage.

Two checks on the dev split:
1. Same-day clustering. If the ~135 trades on a day were independent, daily win rates
   would scatter like a binomial with the day's n and the overall p. A much wider
   spread means trades on one day share an outcome, so rows are not independent and
   folds must be cut by date, never by row.
2. Drift. Win rate and mean R per quarter. If they move a lot, walk-forward folds
   (train on the past, validate on the future) are needed, and deployment needs
   drift monitoring.

Usage:
    python -u -m orb.eda.days
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from orb.eda.load import FIGURE_DIR, load_dev

SEED = 0


def daily_rates(dev: pd.DataFrame) -> pd.DataFrame:
    """One row per session: n trades, win rate, mean R."""
    return dev.groupby("session").agg(
        n=("label", "size"),
        win_rate=("label", "mean"),
        mean_r=("r_multiple", "mean"),
    )


def clustering_summary(daily: pd.DataFrame, p: float, r_sd: float) -> dict:
    """Observed spread of daily rates vs the spread expected if trades were independent."""
    expected_win_sd = np.sqrt((p * (1 - p) / daily["n"]).mean())
    expected_r_sd = np.sqrt((r_sd ** 2 / daily["n"]).mean())
    return {
        "sessions": len(daily),
        "observed_win_sd": daily["win_rate"].std(),
        "expected_win_sd": expected_win_sd,
        "win_sd_ratio": daily["win_rate"].std() / expected_win_sd,
        "observed_r_sd": daily["mean_r"].std(),
        "expected_r_sd": expected_r_sd,
        "r_sd_ratio": daily["mean_r"].std() / expected_r_sd,
    }


def quarterly_rates(dev: pd.DataFrame) -> pd.DataFrame:
    quarter = pd.PeriodIndex(pd.to_datetime(dev["session"]), freq="Q")
    return dev.groupby(quarter).agg(
        n=("label", "size"),
        win_rate=("label", "mean"),
        mean_r=("r_multiple", "mean"),
    )


def plot_clustering(daily: pd.DataFrame, p: float, path: Path) -> None:
    """Histogram of observed daily win rates vs simulated independent days."""
    rng = np.random.default_rng(SEED)
    simulated = rng.binomial(daily["n"].to_numpy(), p) / daily["n"].to_numpy()
    bins = np.linspace(0, max(daily["win_rate"].max(), simulated.max()), 40)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(simulated, bins=bins, alpha=0.6, label="if trades were independent (simulated)")
    ax.hist(daily["win_rate"], bins=bins, alpha=0.6, label="observed")
    ax.axvline(p, color="black", linewidth=0.8)
    ax.set_xlabel("daily win rate (~135 trades per day)")
    ax.set_ylabel("sessions")
    ax.set_title(f"Same-day outcomes cluster (dev, {len(daily):,} sessions)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"saved {path}", flush=True)


def plot_quarterly(quarterly: pd.DataFrame, p: float, path: Path) -> None:
    fig, (ax_win, ax_r) = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
    x = np.arange(len(quarterly))

    ax_win.plot(x, quarterly["win_rate"], marker="o")
    ax_win.axhline(p, color="gray", linestyle="--", label=f"all dev ({p:.3f})")
    ax_win.set_ylabel("win rate")
    ax_win.legend()

    colors = ["tab:blue" if r >= 0 else "tab:red" for r in quarterly["mean_r"]]
    ax_r.bar(x, quarterly["mean_r"], color=colors)
    ax_r.axhline(0, color="black", linewidth=0.8)
    ax_r.set_ylabel("mean R (before costs)")
    ax_r.set_xticks(x, [str(q) for q in quarterly.index], rotation=45, ha="right")

    fig.suptitle("Win rate and mean R by quarter (dev)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"saved {path}", flush=True)


def main():
    dev = load_dev()
    p = dev["label"].mean()
    out_dir = Path(FIGURE_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    daily = daily_rates(dev)
    summary = clustering_summary(daily, p, dev["r_multiple"].std())
    print("\nsame-day clustering:", flush=True)
    for key, value in summary.items():
        print(f"  {key:16s} {value:.4f}" if isinstance(value, float) else f"  {key:16s} {value}",
              flush=True)
    plot_clustering(daily, p, out_dir / "daily_win_rate_clustering.png")

    quarterly = quarterly_rates(dev)
    print("\nby quarter:", flush=True)
    print(quarterly.to_string(float_format=lambda v: f"{v:.4f}"), flush=True)
    plot_quarterly(quarterly, p, out_dir / "quarterly_rates.png")


if __name__ == "__main__":
    main()
