"""Tests for orb/baseline.py on small fake data (no real events needed).

Written by Claude (Dec 9), noted in AI Usage. They follow the contract in each
function's docstring, so they fail with NotImplementedError until that function is
written. Work through them in order:

    python -m pytest tests/test_baseline.py -k pipeline     # step 1
    python -m pytest tests/test_baseline.py -k profit       # step 2
    python -m pytest tests/test_baseline.py -k score_fold   # step 3
    python -m pytest tests/test_baseline.py -k cross        # step 4
"""
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from orb import baseline as b

SCORE_KEYS = {"auc", "log_loss", "brier", "mean_profit_top", "mean_profit_all",
              "n_trades", "n_top_trades"}
OUTCOME_COLUMNS = ["label", "r_multiple", "exit_reason", "exit_minute", "entry", "stop", "target"]


def fake_dev(n_days=420, per_day=12, seed=0):
    """Fake dev rows from mid-2022 to 2023: every INPUT column, outcomes, and a real signal.

    Narrow or_width_atr -> more wins, like the real data, so a working model beats AUC 0.5.
    """
    rng = np.random.default_rng(seed)
    start = date(2022, 6, 1)
    days = [start + timedelta(d) for d in range(n_days * 2) if (start + timedelta(d)).weekday() < 5]
    days = days[:n_days]
    n = n_days * per_day

    df = pd.DataFrame({f: rng.normal(size=n) for f in b.NUMERIC})
    df["or_width_atr"] = rng.uniform(0.1, 1.5, size=n)
    df["direction"] = rng.choice([-1, 1], size=n)
    df["sector"] = rng.choice(["Tech", "Energy", "Health", "ETF"], size=n)
    df["session"] = np.repeat(days, per_day)
    df["day_of_week"] = [d.weekday() for d in df["session"]]

    p_win = 1 / (1 + np.exp(-(1.0 - 3.0 * df["or_width_atr"])))
    df["label"] = (rng.uniform(size=n) < p_win).astype(int)
    df["r_multiple"] = np.where(df["label"] == 1, 1.5, rng.choice([-1.0, 0.2, -0.3], size=n))
    df["exit_reason"] = np.where(df["label"] == 1, "target", "stop")
    df["exit_minute"] = rng.integers(1, 360, size=n)
    risk = rng.uniform(0.05, 2.0, size=n)
    df["entry"] = 100 + rng.normal(size=n)
    df["stop"] = df["entry"] - df["direction"] * risk
    df["target"] = df["entry"] + df["direction"] * 1.5 * risk
    return df


@pytest.fixture(scope="module")
def dev():
    return fake_dev()


# ---------------------------------------------------------------- step 1: make_pipeline

def test_pipeline_fits_and_returns_probabilities(dev):
    pipe = b.make_pipeline(1.0).fit(dev[b.INPUTS], dev["label"])
    p = pipe.predict_proba(dev[b.INPUTS])[:, 1]
    assert p.shape == (len(dev),)
    assert ((p > 0) & (p < 1)).all()


def test_pipeline_uses_the_given_C():
    pipe = b.make_pipeline(0.37)
    assert pipe.named_steps["model"].C == pytest.approx(0.37)


def test_pipeline_is_fresh_each_call():
    # A new, unfitted pipeline per fold is what keeps the scaler off validation rows
    assert b.make_pipeline(1.0) is not b.make_pipeline(1.0)


def test_pipeline_handles_a_sector_it_never_saw(dev):
    pipe = b.make_pipeline(1.0).fit(dev[b.INPUTS], dev["label"])
    row = dev[b.INPUTS].iloc[[0]].copy()
    row["sector"] = "NeverSeenSector"
    assert pipe.predict_proba(row).shape == (1, 2)


def test_pipeline_scaler_learns_from_training_rows_only(dev):
    train = dev.iloc[:1000]
    pipe = b.make_pipeline(1.0).fit(train[b.INPUTS], train["label"])
    scaler = pipe.named_steps["prep"].named_transformers_["num"]
    np.testing.assert_allclose(scaler.mean_, train[b.NUMERIC].mean().to_numpy())


# ---------------------------------------------------------------- step 2: profit_after_costs

def test_profit_subtracts_round_trip_cost_in_R():
    rows = pd.DataFrame({
        "r_multiple": [1.5, -1.0, 0.2],
        "entry":      [100.0, 50.0, 20.0],
        "stop":       [99.0, 50.5, 19.9],   # long risk $1, short risk $0.50, long risk $0.10
    })
    cost = 2 * b.COST_PER_SHARE
    expected = [1.5 - cost / 1.0, -1.0 - cost / 0.5, 0.2 - cost / 0.1]
    out = b.profit_after_costs(rows)
    assert isinstance(out, pd.Series)
    np.testing.assert_allclose(out.to_numpy(), expected, atol=1e-12)


def test_profit_keeps_the_index():
    rows = pd.DataFrame({"r_multiple": [0.0, 1.5], "entry": [10.0, 10.0], "stop": [9.0, 11.0]},
                        index=[7, 42])
    assert list(b.profit_after_costs(rows).index) == [7, 42]


# ---------------------------------------------------------------- step 3: score_fold

def test_score_fold_hand_example():
    y = np.array([0, 0, 1, 0, 1, 0, 0, 1, 0, 1])
    p = np.array([.05, .10, .80, .20, .30, .15, .25, .90, .12, .40])
    r = np.array([-1., .1, 1.5, -1., 1.5, .2, -1., 1.5, -.3, 1.5])
    s = b.score_fold(y, p, r)

    assert SCORE_KEYS <= set(s)
    assert s["auc"] == pytest.approx(roc_auc_score(y, p))
    assert s["log_loss"] == pytest.approx(log_loss(y, p))
    assert s["brier"] == pytest.approx(brier_score_loss(y, p))
    # top 20% of 10 rows = the 2 highest scores (0.90 and 0.80), both +1.5R
    assert s["n_top_trades"] == 2
    assert s["mean_profit_top"] == pytest.approx(1.5)
    assert s["mean_profit_all"] == pytest.approx(r.mean())
    assert s["n_trades"] == 10


def test_score_fold_top_set_follows_scores_not_outcomes():
    # Same outcomes, scores reversed: now the top 2 are the two worst rows
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    r = np.array([1.5, 1.5, -1, -1, -1, -1, -1, -1, -.5, -.5])
    p = np.linspace(0.1, 0.9, 10)              # highest scores on the last rows
    s = b.score_fold(y, p, r)
    assert s["mean_profit_top"] == pytest.approx(-0.5)


# ---------------------------------------------------------------- step 4: cross_validate

def test_cross_validate_one_row_per_fold(dev):
    table = b.cross_validate(dev, 1.0)
    assert isinstance(table, pd.DataFrame)
    assert len(table) == 6
    assert SCORE_KEYS <= set(table.columns)
    # validation blocks together cover every session from 2023 on, once
    in_val = (pd.to_datetime(dev["session"]) >= "2023-01-01").sum()
    assert table["n_trades"].sum() == in_val


def test_cross_validate_finds_the_planted_signal(dev):
    table = b.cross_validate(dev, 1.0)
    assert table["auc"].mean() > 0.6


def test_cross_validate_ignores_outcome_columns(dev):
    """Leak check: scrambling outcome columns must not change the model's predictions.

    auc, log_loss and brier depend only on the label and the predictions. If the model
    secretly read r_multiple, exit_reason, entry, stop, ... they would change.
    """
    before = b.cross_validate(dev, 1.0)
    scrambled = dev.copy()
    rng = np.random.default_rng(1)
    for col in ["r_multiple", "exit_reason", "exit_minute", "target"]:
        scrambled[col] = rng.permutation(scrambled[col].to_numpy())
    scrambled["entry"] = scrambled["entry"] + 5.0      # shift both so risk is unchanged
    scrambled["stop"] = scrambled["stop"] + 5.0
    after = b.cross_validate(scrambled, 1.0)
    for col in ["auc", "log_loss", "brier"]:
        np.testing.assert_allclose(after[col], before[col])


def test_cross_validate_does_not_depend_on_row_order(dev):
    # Folds are cut by date, so shuffling rows must give the same scores
    before = b.cross_validate(dev, 1.0)
    shuffled = dev.sample(frac=1, random_state=3)
    after = b.cross_validate(shuffled, 1.0)
    for col in ["auc", "mean_profit_top", "mean_profit_all", "n_trades"]:
        np.testing.assert_allclose(after[col], before[col], rtol=1e-6)
