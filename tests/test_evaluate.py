"""Tests for the helpers in orb/evaluate.py (no real data, no MLflow).

Written by Claude (Dec 11), noted in AI Usage.
"""
import numpy as np
import pandas as pd
import pytest

from orb import evaluate as ev


def test_boot_mean_is_the_plain_mean_when_every_day_is_drawn_once():
    sessions = pd.Series(["d1", "d1", "d2", "d3", "d3", "d3"])
    codes, _ = pd.factorize(sessions)
    counts = np.ones((4, 3), dtype=int)
    values = np.array([1.0, -1.0, 0.5, 2.0, 0.0, -0.5])
    take = np.array([True, False, True, True, True, False])
    out = ev.boot_mean((codes, counts), values, take)
    np.testing.assert_allclose(out, values[take].mean())


def test_boot_mean_resamples_whole_days():
    sessions = pd.Series(["d1", "d1", "d2"])
    codes, _ = pd.factorize(sessions)
    counts = np.array([[2, 0]])          # day d1 drawn twice, d2 never
    values = np.array([1.0, 3.0, 100.0])
    out = ev.boot_mean((codes, counts), values, np.ones(3, bool))
    assert out[0] == pytest.approx(2.0)  # only d1's rows count


def test_day_counts_draw_as_many_days_as_there_are():
    codes, counts = ev.day_counts(pd.Series(["a", "b", "b", "c"]), n_boot=50)
    assert counts.shape == (50, 3)
    assert (counts.sum(axis=1) == 3).all()


def fold_table(lgbm_auc, logreg_auc):
    rows = [{"fold": k, "model": "lgbm", "auc": a} for k, a in enumerate(lgbm_auc)]
    rows += [{"fold": k, "model": "logreg", "auc": a} for k, a in enumerate(logreg_auc)]
    return pd.DataFrame(rows)


def test_one_se_rule_keeps_the_simpler_model_on_a_noisy_edge():
    folds = fold_table([0.71, 0.69, 0.72, 0.68, 0.70, 0.70], [0.70, 0.70, 0.70, 0.70, 0.70, 0.70])
    assert ev.one_se_choice(folds)["chosen"] == "logreg"


def test_one_se_rule_picks_lightgbm_on_a_consistent_edge():
    folds = fold_table([0.711, 0.712, 0.713, 0.711, 0.712, 0.713], [0.70] * 6)
    assert ev.one_se_choice(folds)["chosen"] == "lgbm"


def test_logged_params_parse_back_to_numbers():
    assert ev.parse_param("300") == 300 and isinstance(ev.parse_param("300"), int)
    assert ev.parse_param("0.05") == pytest.approx(0.05)
    assert ev.parse_param("lgbm") == "lgbm"


def test_run_metadata_is_not_passed_to_lightgbm():
    # "objective" is logged as "auc"; passed to LGBMClassifier it would break training
    assert {"model", "objective", "cost_per_share", "top_fraction"} <= ev.NOT_ESTIMATOR_PARAMS
