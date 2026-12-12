"""Tests for orb/lgbm.py on small fake data (no real events needed).

Written by Claude (Dec 10), noted in AI Usage. They follow the contract in each
function's docstring, so they fail with NotImplementedError until that function is
written. Work through them in order:

    python -m pytest tests/test_lgbm.py -k same_as_baseline   # passes already
    python -m pytest tests/test_lgbm.py -k pipeline           # step 1
    python -m pytest tests/test_lgbm.py -k suggest            # step 2
    python -m pytest tests/test_lgbm.py -k cross              # step 3
"""
import numpy as np
import optuna
import pandas as pd
import pytest
from lightgbm import LGBMClassifier

from orb import baseline
from orb import lgbm as g
from tests.test_baseline import OUTCOME_COLUMNS, SCORE_KEYS, fake_dev

# Small and fast; the tests check wiring, not accuracy.
SMALL = {"n_estimators": 40, "num_leaves": 8, "min_child_samples": 20}


@pytest.fixture(scope="module")
def dev():
    return fake_dev()


def fit_small(rows, params=SMALL):
    return g.make_pipeline(params).fit(rows[g.INPUTS], rows["label"], **g.FIT_PARAMS)


# ---------------------------------------------------------------- the fair-comparison guard

def test_same_as_baseline():
    # Identical inputs, metrics, costs and Optuna budget: the comparison is only fair if so
    assert g.INPUTS == baseline.INPUTS
    assert g.score_fold is baseline.score_fold
    assert g.profit_after_costs is baseline.profit_after_costs
    assert g.N_TRIALS == baseline.N_TRIALS
    assert not set(OUTCOME_COLUMNS) & set(g.INPUTS)


# ---------------------------------------------------------------- step 1: make_pipeline

def test_pipeline_fits_and_returns_probabilities(dev):
    p = fit_small(dev).predict_proba(dev[g.INPUTS])[:, 1]
    assert p.shape == (len(dev),)
    assert ((p > 0) & (p < 1)).all()


def test_pipeline_uses_the_given_and_fixed_params():
    model = g.make_pipeline({"num_leaves": 13, "learning_rate": 0.07}).named_steps["model"]
    assert isinstance(model, LGBMClassifier)
    assert model.num_leaves == 13
    assert model.learning_rate == pytest.approx(0.07)
    assert model.random_state == g.SEED


def test_pipeline_is_fresh_each_call():
    assert g.make_pipeline(SMALL) is not g.make_pipeline(SMALL)


def test_pipeline_treats_categoricals_as_categories(dev):
    # LightGBM lists category values only for columns it was told are categorical
    infos = fit_small(dev).named_steps["model"].booster_.dump_model()["feature_infos"]
    columns = list(infos.values())
    for i in g.CAT_INDEX:
        assert columns[i]["values"], f"column {i} ({g.INPUTS[i]}) was treated as a number"
    for i in range(len(g.NUMERIC)):
        assert not columns[i]["values"], f"column {i} ({g.INPUTS[i]}) was treated as a category"


def test_pipeline_handles_a_sector_it_never_saw(dev):
    pipe = fit_small(dev)
    row = dev[g.INPUTS].iloc[[0]].copy()
    row["sector"] = "NeverSeenSector"
    assert pipe.predict_proba(row).shape == (1, 2)


def test_pipeline_encoder_learns_from_training_rows_only(dev):
    train = dev[dev["sector"] != "Energy"]
    encoder = fit_small(train).named_steps["prep"].named_transformers_["cat"]
    sectors = list(encoder.categories_[g.CATEGORICAL.index("sector")])
    assert "Energy" not in sectors
    assert sorted(sectors) == sorted(train["sector"].unique())


def test_pipeline_is_reproducible(dev):
    a = fit_small(dev).predict_proba(dev[g.INPUTS])[:, 1]
    b = fit_small(dev).predict_proba(dev[g.INPUTS])[:, 1]
    np.testing.assert_array_equal(a, b)


# ---------------------------------------------------------------- step 2: suggest_params

def test_suggest_params_returns_lgbm_arguments():
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    trial = study.ask()
    params = g.suggest_params(trial)
    assert isinstance(params, dict) and params
    unknown = set(params) - set(LGBMClassifier().get_params())
    assert not unknown, f"not LGBMClassifier arguments: {unknown}"
    assert not set(params) & set(g.FIXED_PARAMS), "FIXED_PARAMS are added by make_pipeline"
    # the tuned values come from the trial, so Optuna can record and steer them
    assert trial.params


def test_suggest_params_builds_a_working_pipeline(dev):
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=1))
    params = g.suggest_params(study.ask())
    small = dev.iloc[:2000]
    pipe = g.make_pipeline(params).fit(small[g.INPUTS], small["label"], **g.FIT_PARAMS)
    assert pipe.predict_proba(small[g.INPUTS]).shape == (len(small), 2)


def test_suggest_params_does_not_early_stop():
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=2))
    params = g.suggest_params(study.ask())
    assert "early_stopping_round" not in params and "early_stopping_rounds" not in params


# ---------------------------------------------------------------- step 3: cross_validate

def test_cross_validate_one_row_per_fold(dev):
    table = g.cross_validate(dev, SMALL)
    assert isinstance(table, pd.DataFrame)
    assert len(table) == 6
    assert SCORE_KEYS <= set(table.columns)
    in_val = (pd.to_datetime(dev["session"]) >= "2023-01-01").sum()
    assert table["n_trades"].sum() == in_val


def test_cross_validate_matches_the_baseline_folds(dev):
    # Identical splits: the same validation rows in every fold, so the same take-all profit
    ours = g.cross_validate(dev, SMALL)
    theirs = baseline.cross_validate(dev, 1.0)
    np.testing.assert_array_equal(ours["n_trades"], theirs["n_trades"])
    np.testing.assert_allclose(ours["mean_profit_all"], theirs["mean_profit_all"])


def test_cross_validate_finds_the_planted_signal(dev):
    assert g.cross_validate(dev, SMALL)["auc"].mean() > 0.6


def test_cross_validate_ignores_outcome_columns(dev):
    """Leak check: scrambling outcome columns must not change the model's predictions."""
    before = g.cross_validate(dev, SMALL)
    scrambled = dev.copy()
    rng = np.random.default_rng(1)
    for col in ["r_multiple", "exit_reason", "exit_minute", "target"]:
        scrambled[col] = rng.permutation(scrambled[col].to_numpy())
    scrambled["entry"] = scrambled["entry"] + 5.0      # shift both so risk is unchanged
    scrambled["stop"] = scrambled["stop"] + 5.0
    after = g.cross_validate(scrambled, SMALL)
    for col in ["auc", "log_loss", "brier"]:
        np.testing.assert_allclose(after[col], before[col])


def test_cross_validate_does_not_depend_on_row_order(dev):
    # Folds are cut by date. Trees can differ in the last float digits when rows are
    # summed in another order, so compare loosely.
    before = g.cross_validate(dev, SMALL)
    after = g.cross_validate(dev.sample(frac=1, random_state=3), SMALL)
    np.testing.assert_array_equal(after["n_trades"], before["n_trades"])
    np.testing.assert_allclose(after["auc"], before["auc"], atol=0.01)
