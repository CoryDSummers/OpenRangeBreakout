"""Logistic-regression baseline: walk-forward CV on dev, tuned with Optuna, logged to MLflow.

Skeleton (imports, constants, signatures, docstrings): Claude, Dec 9, noted in AI Usage.
Function bodies: Cory.

What it does:
1. Builds a sklearn Pipeline (scaler + one-hot + logistic regression). The pipeline is
   refit inside every fold, so the scaler and encoder never see validation rows.
2. Scores it on the 6 walk-forward folds from orb/folds.py (cut by date, 1-session gap).
3. Tunes C with Optuna (N_TRIALS trials, the same budget LightGBM gets) and logs every
   trial to MLflow.

Usage:
    python -u -m orb.baseline --c 1.0          # one fixed C, print the fold table (no tuning)
    python -u -m orb.baseline                  # Optuna tuning, N_TRIALS runs logged to MLflow
"""
import argparse

import mlflow
import numpy as np
import optuna
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from orb.build_events import FEATURES
from orb.eda.load import load_dev
from orb.folds import walk_forward_folds
from orb.tracking import git_tag, setup_mlflow

CATEGORICAL = ["sector", "day_of_week"]
NUMERIC = [f for f in FEATURES if f not in CATEGORICAL]
INPUTS = NUMERIC + CATEGORICAL     # the only columns the model may see

COST_PER_SHARE = 0.01              # trading cost each way (buy, then sell), in dollars (OPEN value)
TOP_FRACTION = 0.20                # trade only the top 20% of scores in each fold
N_TRIALS = 20                      # Optuna trials; LightGBM gets the same number
SEED = 0


# ---------------------------------------------------------------- step 1: the model

def make_pipeline(C: float) -> Pipeline:
    """Scaler on NUMERIC, one-hot on CATEGORICAL, then LogisticRegression(C=C).
    """
    prep = ColumnTransformer([
      ("num", StandardScaler(), NUMERIC), 
      ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)
    ])
    model = LogisticRegression(C=C, max_iter=1000)
    return Pipeline([("prep", prep), ("model", model)])


# ---------------------------------------------------------------- step 2: profit after costs

def profit_after_costs(trades: pd.DataFrame) -> pd.Series:
    """Profit per trade after costs, in units of risk (R): r_multiple - 2 * COST_PER_SHARE / |entry - stop|.

    R represents the distance between entry and stop. A large trade and a small 
    trade can both have 1R loss.
    Outcome columns (r_multiple, entry, stop) are used here for scoring only,
    never as model inputs.
    """
    
    risk = (trades["entry"] - trades["stop"]).abs() 
    return trades["r_multiple"] - 2.0 * COST_PER_SHARE / risk

# ---------------------------------------------------------------- step 3: score one fold

def score_fold(y_true: np.ndarray, y_prob: np.ndarray, profit: np.ndarray) -> dict:
    """Metrics for one validation block.

    Args:
        y_true: 1 if the trade reached its target, else 0.
        y_prob: the model's predicted probability of y_true == 1.
        profit: profit per trade after costs, in R (from profit_after_costs).

    Returns a dict with:
    - auc, log_loss, brier          from (y_true, y_prob)
    - mean_profit_top               mean profit of trades whose y_prob is in the top
                                    TOP_FRACTION (cutoff from this fold's own scores: np.quantile)
    - mean_profit_all               mean profit of every trade (take-every-trade benchmark)
    - n_trades, n_top_trades        counts, so every average comes with its n
    """
    
    auc     = roc_auc_score(y_true, y_prob) #Area under ROC Curve
    lg_loss = log_loss(y_true, y_prob)   #log loss due to namespace conflict
    brier   = brier_score_loss(y_true, y_prob)
    cutoff  = np.quantile(y_prob, 1 - TOP_FRACTION)
    is_top  = y_prob >= cutoff

    return dict(
      auc=auc, log_loss=lg_loss, brier=brier, 
      mean_profit_top=profit[is_top].mean(),
      mean_profit_all=profit.mean(),
      n_trades=len(y_true),
      n_top_trades=int(is_top.sum())
    )


# ---------------------------------------------------------------- step 4: all folds

def cross_validate(trades: pd.DataFrame, C: float) -> pd.DataFrame:
    """Fit a fresh pipeline per fold on train rows, predict val rows, score.

    Returns one row per fold (the dicts from score_fold), fold number as the index.
    """
    X        = trades[INPUTS]
    y        = trades["label"].to_numpy()
    profit   = profit_after_costs(trades).to_numpy() 

    rows = []
    for fold, (train_idx, val_idx) in enumerate(walk_forward_folds(trades["session"])):
      pipeline = make_pipeline(C)
      pipeline.fit(X.iloc[train_idx], y[train_idx])
      y_prob   = pipeline.predict_proba(X.iloc[val_idx])[:, 1]
      rows.append(score_fold(y[val_idx], y_prob, profit[val_idx]))
      print(f"Fold {fold}: AUC {rows[-1]['auc']:.3f}", flush=True)
    results = pd.DataFrame(rows)
    results.index.name = "fold"
    return results


# ---------------------------------------------------------------- step 5: tune and log

def objective(trial: optuna.Trial, trades: pd.DataFrame) -> float:
    """One Optuna trial: pick C, cross-validate, log one MLflow run, return the score.
    """
    C = trial.suggest_float("C", 1e-4, 10, log=True)
    table = cross_validate(trades, C)
    with mlflow.start_run(run_name=f"logreg_trial{trial.number}", tags=git_tag()):
      mlflow.log_params({
        "model": "logreg", "C": C, "objective": "auc",
        "cost_per_share": COST_PER_SHARE,
        "top_fraction": TOP_FRACTION
      })

      for fold, row in table.iterrows():
        mlflow.log_metrics(row.to_dict(), step=fold)
      mlflow.log_metrics({f"cv_{name}": value for name, value in table.mean().items()})
    return table["auc"].mean()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--c", type=float, default=None,
                        help="run one fixed C and print the fold table (no tuning, no MLflow)")
    parser.add_argument("--trials", type=int, default=N_TRIALS)
    args = parser.parse_args()

    trades = load_dev()

    if args.c is not None:
      table = cross_validate(trades, args.c)
      print(table.to_string())
      print("\n=== Mean over folds ===")
      print(table.mean().to_string())
      return
    setup_mlflow()
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(lambda trial: objective(trial, trades), n_trials=args.trials)
    best_c = study.best_params["C"]
    print(f"\nBest C = {best_c:.5f}, mean AUC = {study.best_value:.4f}", flush=True)
    print(cross_validate(trades, best_c).to_string(), flush=True)



if __name__ == "__main__":
    main()
