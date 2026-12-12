"""Walk-forward cross-validation folds cut by trading date, never by row.

Written by Claude (Dec 9), noted in AI Usage.

Why by date: all ~135 trades on a day share market conditions. orb/eda/days.py shows
daily win rates spread 3.1x wider than independent trades would, so a row-level split
would put half of one day in training and half in validation and leak that day's
outcome. sklearn's TimeSeriesSplit splits rows, so it is wrong here.

Scheme (expanding window):
- Validation days are the dev sessions from VAL_START on, cut into N_FOLDS blocks of
  consecutive sessions (2023-2025, about half a year each).
- Each fold trains on every session before its validation block, minus GAP sessions
  right before the block (the 1-session gap).
- Call it on dev rows only. The locked test split never goes in here.

The output is a list of (train_idx, val_idx) positional row arrays, which sklearn
accepts directly as cv=, e.g. cross_validate(pipe, X, y, cv=walk_forward_folds(...)).

Usage:
    python -u -m orb.folds            # print the folds on the dev split
"""
import argparse

import numpy as np
import pandas as pd

N_FOLDS = 6
GAP = 1
VAL_START = "2023-01-01"


def walk_forward_folds(sessions: pd.Series, n_folds: int = N_FOLDS, gap: int = GAP,
                       val_start: str = VAL_START) -> list[tuple[np.ndarray, np.ndarray]]:
    """Expanding-window folds by session. Returns [(train_idx, val_idx), ...], in time order."""
    day_of_row = pd.to_datetime(pd.Series(sessions)).to_numpy()
    days = np.unique(day_of_row)
    val_days = days[days >= np.datetime64(val_start)]
    if len(val_days) < n_folds:
        raise ValueError(f"only {len(val_days)} sessions from {val_start}, need {n_folds} folds")

    folds = []
    for block in np.array_split(val_days, n_folds):
        first = np.searchsorted(days, block[0])
        train_days = days[:max(first - gap, 0)]
        if len(train_days) == 0:
            raise ValueError(f"fold starting {block[0]} has no training sessions")
        train_idx = np.flatnonzero(np.isin(day_of_row, train_days))
        val_idx = np.flatnonzero(np.isin(day_of_row, block))
        folds.append((train_idx, val_idx))
    return folds


def describe_folds(sessions: pd.Series, folds: list[tuple[np.ndarray, np.ndarray]]) -> pd.DataFrame:
    """One row per fold: date ranges and row counts, for printing and the report."""
    day = pd.to_datetime(pd.Series(sessions)).reset_index(drop=True)
    rows = []
    for k, (train_idx, val_idx) in enumerate(folds):
        rows.append({
            "fold": k,
            "train_from": day[train_idx].min().date(),
            "train_to": day[train_idx].max().date(),
            "val_from": day[val_idx].min().date(),
            "val_to": day[val_idx].max().date(),
            "train_rows": len(train_idx),
            "val_rows": len(val_idx),
        })
    return pd.DataFrame(rows).set_index("fold")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n-folds", type=int, default=N_FOLDS)
    parser.add_argument("--gap", type=int, default=GAP)
    args = parser.parse_args()

    from orb.eda.load import load_dev   # only the CLI needs the data
    dev = load_dev()
    folds = walk_forward_folds(dev["session"], n_folds=args.n_folds, gap=args.gap)
    print(describe_folds(dev["session"], folds).to_string(), flush=True)


if __name__ == "__main__":
    main()
