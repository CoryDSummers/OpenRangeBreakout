"""Tests for orb/folds.py: folds by date, the gap holds, no day is split.

Written by Claude (Dec 9). Run from the project folder:
    python -m pytest
"""
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from orb.folds import walk_forward_folds


def fake_sessions(n_days=60, per_day=5, start=date(2022, 12, 1)):
    """per_day rows for each weekday, shuffled so row order is not date order."""
    days = [start + timedelta(d) for d in range(n_days * 2) if (start + timedelta(d)).weekday() < 5]
    days = days[:n_days]
    sessions = pd.Series(np.repeat(days, per_day))
    return sessions.sample(frac=1, random_state=0).reset_index(drop=True)


@pytest.fixture
def setup():
    sessions = fake_sessions()
    folds = walk_forward_folds(sessions, n_folds=4, gap=1, val_start="2023-01-01")
    return sessions, folds, pd.to_datetime(sessions).to_numpy()


def test_no_overlap_and_train_before_val(setup):
    sessions, folds, day = setup
    for train_idx, val_idx in folds:
        assert len(np.intersect1d(train_idx, val_idx)) == 0
        assert day[train_idx].max() < day[val_idx].min()


def test_gap_sessions_are_left_out(setup):
    sessions, folds, day = setup
    all_days = np.unique(day)
    for train_idx, val_idx in folds:
        last_train = np.searchsorted(all_days, day[train_idx].max())
        first_val = np.searchsorted(all_days, day[val_idx].min())
        assert first_val - last_train == 2      # exactly one session skipped


def test_no_day_is_split(setup):
    sessions, folds, day = setup
    for train_idx, val_idx in folds:
        train_days, val_days = set(day[train_idx]), set(day[val_idx])
        assert not train_days & val_days
        # every row of each validation day is in the validation block
        assert len(val_idx) == np.isin(day, list(val_days)).sum()


def test_blocks_in_order_and_cover_every_val_day_once(setup):
    sessions, folds, day = setup
    val_days = [np.unique(day[v]) for _, v in folds]
    for earlier, later in zip(val_days, val_days[1:]):
        assert earlier.max() < later.min()
    covered = np.concatenate(val_days)
    expected = np.unique(day[day >= np.datetime64("2023-01-01")])
    assert np.array_equal(np.sort(covered), expected)


def test_training_window_expands(setup):
    sessions, folds, day = setup
    sizes = [len(t) for t, _ in folds]
    assert sizes == sorted(sizes) and len(set(sizes)) == len(sizes)


def test_too_few_val_days_raises():
    sessions = fake_sessions(n_days=25)          # Dec 2022 plus a few January days
    with pytest.raises(ValueError):
        walk_forward_folds(sessions, n_folds=50, val_start="2023-01-01")
