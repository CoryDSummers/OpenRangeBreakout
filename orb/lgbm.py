"""LightGBM model: walk-forward CV on dev, tuned with Optuna, logged to MLflow.

Skeleton (imports, constants, signatures, docstrings): Claude, Dec 10. Function bodies:
written by Claude from its guidance to Cory and inserted at Cory's request (Dec 11, deadline
crunch); they mirror Cory's orb/baseline.py line for line. Noted in AI Usage.

Same folds, metrics, costs and Optuna budget as orb/baseline.py, so the comparison is
fair. The shared pieces (INPUTS, profit_after_costs, score_fold, COST_PER_SHARE,
TOP_FRACTION, N_TRIALS, SEED) are imported from baseline, not copied, so the two models
can't drift apart.

What it does:
1. Builds a sklearn Pipeline: numeric columns pass straight through (trees don't need
   scaling), the categoricals get an OrdinalEncoder, then LGBMClassifier. The pipeline is
   refit inside every fold, so the encoder only learns categories from training rows.
2. Defines the Optuna search space.
3. Scores it on the same 6 walk-forward folds as the baseline (orb/folds.py).
4. Tunes with N_TRIALS Optuna trials and logs every trial to MLflow (model = "lgbm").

Usage:
    python -u -m orb.lgbm --defaults        # LightGBM defaults, print the fold table (no tuning)
    python -u -m orb.lgbm                   # Optuna tuning, N_TRIALS runs logged to MLflow
    python -u -m orb.lgbm --trials 3        # quick check
"""
import argparse

import mlflow
import numpy as np
import optuna
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from orb.baseline import (CATEGORICAL, COST_PER_SHARE, INPUTS, N_TRIALS, NUMERIC, SEED,
                          TOP_FRACTION, profit_after_costs, score_fold)
from orb.eda.load import load_dev
from orb.folds import walk_forward_folds
from orb.tracking import git_tag, setup_mlflow

# After the ColumnTransformer the columns are NUMERIC then CATEGORICAL, so the
# categoricals sit at these positions. LightGBM needs to be told which they are.
CAT_INDEX = list(range(len(NUMERIC), len(INPUTS)))
# Pass these to pipeline.fit(X, y, **FIT_PARAMS). The constructor route also works but
# prints a misleading "will be ignored" warning.
FIT_PARAMS = {"model__categorical_feature": CAT_INDEX}

# Set on every model, never tuned: reproducible and quiet.
FIXED_PARAMS = {"random_state": SEED, "verbose": -1, "n_jobs": -1}

# LightGBM's defaults, for --defaults (one plain run before tuning).
DEFAULT_PARAMS: dict = {}


# ---------------------------------------------------------------- step 1: the model

def make_pipeline(params: dict) -> Pipeline:
    """NUMERIC passed through, CATEGORICAL ordinal-encoded, then LGBMClassifier(**FIXED_PARAMS, **params).

    - "num": "passthrough" on NUMERIC (no scaler: tree splits don't care about scale).
    - "cat": OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1) on
      CATEGORICAL. LightGBM treats a negative category as missing, so a sector the
      training fold never saw still gets a prediction.
    - Name the steps "prep" and "model" (the tests and FIT_PARAMS use those names).

    Fit it with pipeline.fit(X, y, **FIT_PARAMS) so LightGBM splits sector and
    day_of_week as categories, not as numbers 0, 1, 2, ...
    """
    prep = ColumnTransformer([
      ("num", "passthrough", NUMERIC),
      ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CATEGORICAL),
    ])
    model = LGBMClassifier(**FIXED_PARAMS, **params)
    return Pipeline([("prep", prep), ("model", model)])


# ---------------------------------------------------------------- step 2: search space

def suggest_params(trial: optuna.Trial) -> dict:
    """Pick one set of LGBMClassifier settings with trial.suggest_*; return them as a dict.

    The dict goes straight into make_pipeline, so its keys must be LGBMClassifier
    arguments. Leave out FIXED_PARAMS; make_pipeline adds those.

    A starting space (tune it if you like, then say why in the report):
        n_estimators       100 - 800            int
        learning_rate      0.01 - 0.2           log
        num_leaves         8 - 128              int, log
        min_child_samples  50 - 2000            int, log (big data, weak signal: big leaves)
        subsample          0.5 - 1.0            with subsample_freq=1, or it does nothing
        colsample_bytree   0.5 - 1.0
        reg_lambda         1e-3 - 10            log

    No early stopping on the validation block: picking the number of trees by
    validation score is tuning on validation rows inside the fold. n_estimators is
    tuned by Optuna instead, like every other setting.
    """
    return dict(
      n_estimators      = trial.suggest_int("n_estimators", 100, 800),
      learning_rate     = trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
      num_leaves        = trial.suggest_int("num_leaves", 8, 128, log=True),
      min_child_samples = trial.suggest_int("min_child_samples", 50, 2000, log=True),
      subsample         = trial.suggest_float("subsample", 0.5, 1.0),
      subsample_freq    = 1,   # fixed; without it subsample does nothing
      colsample_bytree  = trial.suggest_float("colsample_bytree", 0.5, 1.0),
      reg_lambda        = trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
    )


# ---------------------------------------------------------------- step 3: all folds

def cross_validate(trades: pd.DataFrame, params: dict) -> pd.DataFrame:
    """Fit a fresh pipeline per fold on train rows, predict val rows, score.

    Same contract as baseline.cross_validate: the same folds, the same score_fold, one
    row per fold with the fold number as the index. The only differences are
    make_pipeline(params) and fitting with **FIT_PARAMS.
    """
    X      = trades[INPUTS]
    y      = trades["label"].to_numpy()
    profit = profit_after_costs(trades).to_numpy()

    rows = []
    for fold, (train_idx, val_idx) in enumerate(walk_forward_folds(trades["session"])):
      pipeline = make_pipeline(params)
      pipeline.fit(X.iloc[train_idx], y[train_idx], **FIT_PARAMS)
      y_prob   = pipeline.predict_proba(X.iloc[val_idx])[:, 1]
      rows.append(score_fold(y[val_idx], y_prob, profit[val_idx]))
      print(f"Fold {fold}: AUC {rows[-1]['auc']:.3f}", flush=True)
    results = pd.DataFrame(rows)
    results.index.name = "fold"
    return results


# ---------------------------------------------------------------- step 4: tune and log

def objective(trial: optuna.Trial, trades: pd.DataFrame) -> float:
    """One Optuna trial: suggest_params, cross-validate, log one MLflow run, return mean AUC.

    Log it like the baseline so the experiment table lines up:
    - run_name f"lgbm_trial{trial.number}", tags=git_tag()
    - params: model="lgbm", objective="auc", cost_per_share, top_fraction, plus every
      tuned setting
    - per-fold metrics with step=fold, then the cv_* means
    Return the mean AUC over folds (the same target the baseline tuned on).
    """
    params = suggest_params(trial)
    table  = cross_validate(trades, params)
    with mlflow.start_run(run_name=f"lgbm_trial{trial.number}", tags=git_tag()):
      mlflow.log_params({
        "model": "lgbm", "objective": "auc",
        "cost_per_share": COST_PER_SHARE,
        "top_fraction": TOP_FRACTION,
        **params,
      })
      for fold, row in table.iterrows():
        mlflow.log_metrics(row.to_dict(), step=fold)
      mlflow.log_metrics({f"cv_{name}": value for name, value in table.mean().items()})
    return table["auc"].mean()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--defaults", action="store_true",
                        help="run LightGBM defaults and print the fold table (no tuning, no MLflow)")
    parser.add_argument("--trials", type=int, default=N_TRIALS)
    args = parser.parse_args()

    trades = load_dev()

    # step 5: the same shape as baseline.main
    # - --defaults: cross_validate(trades, DEFAULT_PARAMS), print the table and its mean
    # - otherwise: setup_mlflow(), a TPESampler(seed=SEED) study maximising objective,
    #   then print the best params and their fold table
    if args.defaults:
      table = cross_validate(trades, DEFAULT_PARAMS)
      print(table.to_string())
      print("\n=== Mean over folds ===")
      print(table.mean().to_string())
      return
    setup_mlflow()
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(lambda trial: objective(trial, trades), n_trials=args.trials)
    print(f"\nBest params = {study.best_params}, mean AUC = {study.best_value:.4f}", flush=True)


if __name__ == "__main__":
    main()
