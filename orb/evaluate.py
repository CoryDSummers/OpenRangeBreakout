"""Model selection on dev, then one score on the locked test split.

Written by Claude (Dec 11), noted in AI Usage.

Two commands, run in this order:

1. select (dev rows only; the test split is never read):
   - Takes the best Optuna trial of each model from MLflow (highest cv_auc), refits it on the
     same 6 walk-forward folds and checks the AUC matches what was logged (reproducibility).
   - Also scores a no-fit rule, "narrowest opening range first" (score = -or_width_atr), the
     strongest single feature in the EDA, so we can see what the models add beyond it.
   - Picks the model with the one-standard-error rule on the paired fold AUC differences:
     LightGBM is chosen only if it beats logistic regression by more than one standard
     error; otherwise the simpler model wins.
   - Freezes each model's trade cutoff: the probability at the top-TOP_FRACTION point of its
     out-of-fold scores on the last validation block (2025 H2). The test cutoff never comes
     from test scores.
   - Refits each model on all of dev and saves it, with checksums, to models/. Writes
     reports/selection.json and logs an MLflow run named "selection".

2. test (the locked test split, once):
   - Refuses to run if reports/test_results.json exists, unless --force (then the MLflow run
     is tagged rescored=true, so a second look is never hidden).
   - Checks events.parquet and the saved models still have the checksums from select.
   - Scores the selected model, the other model (for context only; it did not influence the
     choice), the one-feature rule, and take-every-trade on identical test rows.
   - Day-block bootstrap CIs (whole trading days resampled, since all tickers on a day move
     together), cost sensitivity (0, 1, 2 cents a share), per-subgroup results, figures.
   - Writes reports/test_results.json and logs an MLflow run named "locked_test".

Usage:
    python -u -m orb.evaluate select
    python -u -m orb.evaluate test
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from orb import baseline, lgbm
from orb.folds import walk_forward_folds
from orb.tracking import EXPERIMENT, git_sha, git_tag, setup_mlflow

ROOT = Path(__file__).resolve().parents[1]
EVENT_PATH = ROOT / "data" / "events" / "events.parquet"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"
SELECTION_PATH = REPORT_DIR / "selection.json"
RESULTS_PATH = REPORT_DIR / "test_results.json"

TOP_FRACTION = baseline.TOP_FRACTION
COSTS = [0.0, 0.01, 0.02]            # dollars per share each way; 0.01 is the main setting
N_BOOT = 2000
SEED = baseline.SEED
RULE = "or_width_rule"               # score = -or_width_atr, no fitting
MODELS = ["logreg", "lgbm"]
# Fixed colors per model (reference palette slots 1-2); take-all is neutral gray.
COLORS = {"logreg": "#257de0", "lgbm": "#f47230", RULE: "#00b894", "take_all": "#666666"}
NAMES = {"logreg": "Logistic regression", "lgbm": "LightGBM", RULE: "Narrow-range rule",
         "take_all": "Take every trade"}
# MLflow params that describe the run, not the estimator. "objective" is also an LGBMClassifier
# argument, so it must be dropped here or LightGBM would get objective="auc".
NOT_ESTIMATOR_PARAMS = {"model", "objective", "cost_per_share", "top_fraction"}


# ---------------------------------------------------------------- small helpers

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_split(split: str) -> pd.DataFrame:
    if not EVENT_PATH.exists():
        sys.exit(f"{EVENT_PATH} does not exist (python -u -m orb.get_data)")
    events = pd.read_parquet(EVENT_PATH)
    rows = events[events["split"] == split].reset_index(drop=True)
    print(f"evaluate: {len(rows):,} {split} rows", flush=True)
    return rows


def profit_at(trades: pd.DataFrame, cents: float) -> np.ndarray:
    """baseline.profit_after_costs with a different cost, for the sensitivity table."""
    risk = (trades["entry"] - trades["stop"]).abs()
    return (trades["r_multiple"] - 2.0 * cents / risk).to_numpy()


def parse_param(value: str):
    for kind in (int, float):
        try:
            return kind(value)
        except ValueError:
            pass
    return value


def best_trials() -> dict:
    """Best MLflow trial (highest cv_auc) per model, with its estimator params and trial count."""
    runs = mlflow.search_runs(experiment_names=[EXPERIMENT])
    if "params.model" not in runs:
        sys.exit("no runs in MLflow yet: run orb.baseline and orb.lgbm first")
    best = {}
    for model in MODELS:
        trials = runs[(runs["params.model"] == model) & runs["metrics.cv_auc"].notna()]
        if trials.empty:
            sys.exit(f"no {model} trials in MLflow")
        top = trials.sort_values("metrics.cv_auc", ascending=False).iloc[0]
        params = {k[len("params."):]: parse_param(v) for k, v in top.items()
                  if k.startswith("params.") and isinstance(v, str)
                  and k[len("params."):] not in NOT_ESTIMATOR_PARAMS}
        best[model] = {"run_id": top["run_id"], "run_name": top["tags.mlflow.runName"],
                       "git_sha": top.get("tags.git_sha"), "cv_auc_logged": float(top["metrics.cv_auc"]),
                       "params": params, "n_trials": int(len(trials))}
    counts = {m: best[m]["n_trials"] for m in MODELS}
    if len(set(counts.values())) > 1:
        print(f"WARNING: unequal trial budgets {counts}; the report must say so", flush=True)
    return best


def make_model(model: str, params: dict):
    """A fresh, unfitted pipeline and the fit kwargs it needs."""
    if model == "logreg":
        return baseline.make_pipeline(params["C"]), {}
    return lgbm.make_pipeline(params), lgbm.FIT_PARAMS


def fit_predict(model: str, params: dict, train: pd.DataFrame, rows: pd.DataFrame):
    pipe, fit_kw = make_model(model, params)
    pipe.fit(train[baseline.INPUTS], train["label"], **fit_kw)
    return pipe, pipe.predict_proba(rows[baseline.INPUTS])[:, 1]


def rule_score(rows: pd.DataFrame) -> np.ndarray:
    return -rows["or_width_atr"].to_numpy()


# ---------------------------------------------------------------- select (dev only)

def out_of_fold(dev: pd.DataFrame, best: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-fold scores and out-of-fold predictions for both models and the rule."""
    y = dev["label"].to_numpy()
    profit = baseline.profit_after_costs(dev).to_numpy()
    oof = pd.DataFrame({"session": dev["session"], "label": y, "fold": -1})
    fold_rows = []
    for fold, (train_idx, val_idx) in enumerate(walk_forward_folds(dev["session"])):
        oof.loc[val_idx, "fold"] = fold
        val = dev.iloc[val_idx]
        scores = {RULE: rule_score(val)}
        for model in MODELS:
            _, scores[model] = fit_predict(model, best[model]["params"], dev.iloc[train_idx], val)
        for name, s in scores.items():
            oof.loc[val_idx, name] = s
            row = baseline.score_fold(y[val_idx], s, profit[val_idx]) if name != RULE else {
                "auc": roc_auc_score(y[val_idx], s),
                "mean_profit_top": profit[val_idx][s >= np.quantile(s, 1 - TOP_FRACTION)].mean(),
                "mean_profit_all": profit[val_idx].mean(), "n_trades": len(val_idx)}
            fold_rows.append({"fold": fold, "model": name, **row})
        print(f"fold {fold}: " + "  ".join(
            f"{n} AUC {r['auc']:.4f}" for r in fold_rows[-3:] for n in [r['model']]), flush=True)
    return pd.DataFrame(fold_rows), oof[oof["fold"] >= 0]


def one_se_choice(folds: pd.DataFrame) -> dict:
    auc = folds.pivot(index="fold", columns="model", values="auc")
    diff = auc["lgbm"] - auc["logreg"]
    se = diff.std(ddof=1) / np.sqrt(len(diff))
    chosen = "lgbm" if diff.mean() > se else "logreg"
    return {"chosen": chosen, "auc_diff_mean": float(diff.mean()), "auc_diff_se": float(se),
            "folds_lgbm_better": int((diff > 0).sum()), "n_folds": int(len(diff))}


def plot_reliability(y: np.ndarray, scores: dict, title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.plot([0, 0.6], [0, 0.6], color="#999999", linewidth=1, linestyle="--", label="perfect calibration")
    for name, p in scores.items():
        frac, mean_p = calibration_curve(y, p, n_bins=10, strategy="quantile")
        ax.plot(mean_p, frac, marker="o", markersize=5, linewidth=2, color=COLORS[name], label=NAMES[name])
    ax.set_xlabel("predicted P(target first), decile mean")
    ax.set_ylabel("observed win rate")
    ax.set_title(title)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_importance(pipe, path: Path) -> list:
    model = pipe.named_steps["model"]
    gain = model.booster_.feature_importance(importance_type="gain")
    names = lgbm.NUMERIC + lgbm.CATEGORICAL     # column order after the ColumnTransformer
    table = pd.Series(gain / gain.sum(), index=names).sort_values()
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.barh(table.index, table.values, color=COLORS["lgbm"], height=0.7)
    ax.set_xlabel("share of total split gain")
    ax.set_title("LightGBM feature importance (fit on all dev)")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return [[k, round(float(v), 4)] for k, v in table.sort_values(ascending=False).items()]


def cmd_select(args) -> None:
    setup_mlflow()
    best = best_trials()
    dev = load_split("dev")
    data_sha = sha256(EVENT_PATH)

    folds, oof = out_of_fold(dev, best)
    for model in MODELS:
        refit = folds.loc[folds["model"] == model, "auc"].mean()
        best[model]["cv_auc_refit"] = float(refit)
        ok = abs(refit - best[model]["cv_auc_logged"]) < 1e-3
        print(f"{model}: best trial {best[model]['run_name']}, logged cv_auc "
              f"{best[model]['cv_auc_logged']:.5f}, refit {refit:.5f} {'OK' if ok else 'MISMATCH'}", flush=True)
        if not ok:
            sys.exit(f"{model}: refit does not reproduce the logged AUC")

    choice = one_se_choice(folds)
    summary = folds.groupby("model")[["auc", "log_loss", "brier", "mean_profit_top", "mean_profit_all"]].mean()
    print("\n=== Dev CV, mean over 6 folds (1 cent/share) ===\n" + summary.to_string(), flush=True)
    print(f"\nLightGBM - logreg AUC: {choice['auc_diff_mean']:+.5f} (SE {choice['auc_diff_se']:.5f}, "
          f"LightGBM better in {choice['folds_lgbm_better']}/{choice['n_folds']} folds) "
          f"-> selected: {choice['chosen']}", flush=True)

    # Cost sensitivity on dev, out-of-fold, each fold's own top-20% (as in CV).
    sens = []
    for cents in COSTS:
        profit = pd.Series(profit_at(dev, cents))[oof.index]
        row = {"cents": cents, "take_all": float(profit.mean())}
        for name in MODELS + [RULE]:
            top = oof.groupby("fold")[name].transform(lambda s: s >= s.quantile(1 - TOP_FRACTION))
            row[name] = float(profit[top].mean())
        sens.append(row)
    print("\n=== Dev mean profit per trade (R) by cost, top 20% per fold ===\n"
          + pd.DataFrame(sens).to_string(index=False), flush=True)

    # Frozen cutoffs from the last validation block.
    last = oof[oof["fold"] == oof["fold"].max()]
    cutoffs = {name: float(np.quantile(last[name], 1 - TOP_FRACTION)) for name in MODELS + [RULE]}

    # Final models: refit on all of dev, save, checksum.
    MODEL_DIR.mkdir(exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    saved = {}
    for model in MODELS:
        pipe, fit_kw = make_model(model, best[model]["params"])
        pipe.fit(dev[baseline.INPUTS], dev["label"], **fit_kw)
        path = MODEL_DIR / f"{model}.joblib"
        joblib.dump(pipe, path)
        saved[model] = {"path": str(path.relative_to(ROOT)), "sha256": sha256(path)}
        if model == "lgbm":
            importance = plot_importance(pipe, FIGURE_DIR / "lgbm_importance.png")

    plot_reliability(oof["label"].to_numpy(), {m: oof[m].to_numpy() for m in MODELS},
                     "Dev out-of-fold calibration (2023-2025)", FIGURE_DIR / "reliability_dev.png")

    selection = {
        "git_sha": git_sha(), "data_sha256": data_sha, "top_fraction": TOP_FRACTION,
        "rule": choice, "best_trials": best, "cutoffs": cutoffs, "models": saved,
        "dev_cv_mean": summary.round(6).to_dict(orient="index"),
        "dev_cv_folds": folds.round(6).to_dict(orient="records"),
        "dev_cost_sensitivity": sens, "lgbm_importance": importance,
    }
    SELECTION_PATH.write_text(json.dumps(selection, indent=2, default=str))
    with mlflow.start_run(run_name="selection", tags=git_tag()):
        mlflow.log_params({"chosen": choice["chosen"], "data_sha256": data_sha,
                           "logreg_run": best["logreg"]["run_id"], "lgbm_run": best["lgbm"]["run_id"],
                           **{f"cutoff_{k}": round(v, 6) for k, v in cutoffs.items()}})
        mlflow.log_metrics({"auc_diff_mean": choice["auc_diff_mean"], "auc_diff_se": choice["auc_diff_se"]})
        mlflow.log_artifact(str(SELECTION_PATH))
        for name in ["reliability_dev.png", "lgbm_importance.png"]:
            mlflow.log_artifact(str(FIGURE_DIR / name))
    print(f"\nwrote {SELECTION_PATH.relative_to(ROOT)}; selected {choice['chosen']}; "
          f"cutoffs {cutoffs}", flush=True)


# ---------------------------------------------------------------- test (once)

def day_counts(sessions: pd.Series, n_boot: int = N_BOOT, seed: int = SEED):
    """Day-block bootstrap: row -> day code, and how often each day is drawn per resample."""
    codes, days = pd.factorize(sessions)
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(len(days), np.full(len(days), 1 / len(days)), size=n_boot)
    return codes, counts             # (n_rows,), (n_boot, n_days)


def boot_mean(boot, values: np.ndarray, take: np.ndarray) -> np.ndarray:
    """Mean of values[take] in every bootstrap resample, via per-day sums (no row matrix)."""
    codes, counts = boot
    n_days = counts.shape[1]
    day_sum = np.bincount(codes, weights=values * take, minlength=n_days)
    day_n = np.bincount(codes, weights=take.astype(float), minlength=n_days)
    return (counts @ day_sum) / (counts @ day_n)


def ci(values: np.ndarray) -> list:
    return [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))]


def trade_stats(profit: np.ndarray, label: np.ndarray, take: np.ndarray, boot) -> dict:
    """Mean profit of the taken trades, its day-bootstrap CI, and the paired difference vs take-all."""
    p = profit[take]
    mean_boot = boot_mean(boot, profit, take)
    all_boot = boot_mean(boot, profit, np.ones(len(profit), bool))
    wins, losses = p[p > 0].sum(), -p[p < 0].sum()
    return {"n_trades": int(take.sum()), "frac_traded": float(take.mean()),
            "win_rate": float(label[take].mean()), "mean_profit": float(p.mean()),
            "mean_profit_ci": ci(mean_boot), "total_R": float(p.sum()),
            "profit_factor": float(wins / losses) if losses > 0 else None,
            "diff_vs_take_all": float(p.mean() - profit.mean()),
            "diff_vs_take_all_ci": ci(mean_boot - all_boot),
            "p_diff_le_0": float((mean_boot - all_boot <= 0).mean())}


def subgroup_table(test: pd.DataFrame, score: np.ndarray, take: np.ndarray, profit: np.ndarray) -> pd.DataFrame:
    price = pd.cut(test["entry"], [0, 50, 200, np.inf], labels=["<$50", "$50-200", ">$200"])
    groups = {"asset_type": test["asset_type"],
              "direction": test["direction"].map({1: "long", -1: "short"}),
              "price": price.astype(str), "sector": test["sector"]}
    rows = []
    for kind, col in groups.items():
        for value in sorted(col.dropna().unique()):
            m = (col == value).to_numpy()
            y = test["label"].to_numpy()[m]
            rows.append({"group": kind, "value": value, "n": int(m.sum()), "win_rate": float(y.mean()),
                         "auc": float(roc_auc_score(y, score[m])) if 0 < y.sum() < len(y) else np.nan,
                         "take_all_R": float(profit[m].mean()), "n_taken": int(take[m].sum()),
                         "taken_R": float(profit[m & take].mean()) if take[m].any() else np.nan})
    return pd.DataFrame(rows)


def plot_equity(test: pd.DataFrame, profit: np.ndarray, takes: dict, path: Path) -> dict:
    """Cumulative R by day; one line per strategy. Returns max drawdown per strategy."""
    fig, ax = plt.subplots(figsize=(8, 4))
    drawdown = {}
    day = pd.to_datetime(test["session"])
    for name, take in takes.items():
        daily = pd.Series(profit * take, index=day).groupby(level=0).sum().cumsum()
        drawdown[name] = float((daily.cummax() - daily).max())
        ax.plot(daily.index, daily.values, linewidth=2, color=COLORS[name],
                label=f"{NAMES[name]} ({int(take.sum()):,} trades)")
    ax.axhline(0, color="#191919", linewidth=0.8)
    ax.set_ylabel("cumulative profit (R), 1 cent/share costs")
    ax.set_title("Locked test, 2026-01-05 to 2026-10-30")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return drawdown


def cmd_test(args) -> None:
    if RESULTS_PATH.exists() and not args.force:
        sys.exit(f"{RESULTS_PATH.relative_to(ROOT)} exists: the locked test was already scored. "
                 "Use --force only to regenerate it, and report that you did.")
    if not SELECTION_PATH.exists():
        sys.exit("run `python -u -m orb.evaluate select` first")
    sel = json.loads(SELECTION_PATH.read_text())
    if sha256(EVENT_PATH) != sel["data_sha256"]:
        sys.exit("events.parquet changed since select")
    for model, info in sel["models"].items():
        if sha256(ROOT / info["path"]) != info["sha256"]:
            sys.exit(f"{info['path']} changed since select")

    test = load_split("test")
    y = test["label"].to_numpy()
    profit = baseline.profit_after_costs(test).to_numpy()
    scores = {m: joblib.load(ROOT / sel["models"][m]["path"]).predict_proba(test[baseline.INPUTS])[:, 1]
              for m in MODELS}
    scores[RULE] = rule_score(test)
    takes = {name: scores[name] >= sel["cutoffs"][name] for name in scores}
    boot = day_counts(test["session"])
    codes, counts = boot
    chosen = sel["rule"]["chosen"]

    results = {"git_sha": git_sha(), "data_sha256": sel["data_sha256"], "chosen": chosen,
               "n_test": int(len(test)), "n_days": int(test["session"].nunique()),
               "rescored": bool(RESULTS_PATH.exists()), "models": {}}
    for name, s in scores.items():
        auc_boot = np.array([roc_auc_score(y, s, sample_weight=c[codes]) for c in counts[:500]])
        entry = {"auc": float(roc_auc_score(y, s)), "auc_ci": ci(auc_boot),
                 **trade_stats(profit, y, takes[name], boot)}
        if name in MODELS:
            entry.update(log_loss=float(log_loss(y, s)), brier=float(brier_score_loss(y, s)))
        entry["by_cost"] = {f"{c:.2f}": float(profit_at(test, c)[takes[name]].mean()) for c in COSTS}
        results["models"][name] = entry
    results["take_all"] = {"win_rate": float(y.mean()), "mean_profit": float(profit.mean()),
                           "mean_profit_ci": ci(boot_mean(boot, profit, np.ones(len(profit), bool))),
                           "brier_constant": float(brier_score_loss(y, np.full(len(y), y.mean()))),
                           "by_cost": {f"{c:.2f}": float(profit_at(test, c).mean()) for c in COSTS}}

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    plot_reliability(y, {m: scores[m] for m in MODELS}, "Locked test calibration (2026)",
                     FIGURE_DIR / "reliability_test.png")
    takes_plot = {**{n: takes[n] for n in [chosen, RULE]}, "take_all": np.ones(len(test), bool)}
    results["max_drawdown_R"] = plot_equity(test, profit, takes_plot, FIGURE_DIR / "equity_test.png")
    subgroups = subgroup_table(test, scores[chosen], takes[chosen], profit)
    subgroups.to_csv(REPORT_DIR / "test_subgroups.csv", index=False)
    results["subgroups"] = subgroups.round(4).to_dict(orient="records")
    RESULTS_PATH.write_text(json.dumps(results, indent=2, default=str))

    setup_mlflow()
    with mlflow.start_run(run_name="locked_test", tags={**git_tag(), "rescored": str(results["rescored"]).lower()}):
        mlflow.log_params({"chosen": chosen, "data_sha256": sel["data_sha256"],
                           **{f"cutoff_{k}": round(v, 6) for k, v in sel["cutoffs"].items()}})
        flat = {f"{n}_{k}": v for n, e in results["models"].items() for k, v in e.items()
                if isinstance(v, (int, float)) and v is not None}
        mlflow.log_metrics({**flat, "take_all_mean_profit": results["take_all"]["mean_profit"]})
        for f in [RESULTS_PATH, REPORT_DIR / "test_subgroups.csv",
                  FIGURE_DIR / "reliability_test.png", FIGURE_DIR / "equity_test.png"]:
            mlflow.log_artifact(str(f))

    table = pd.DataFrame({n: {k: e.get(k) for k in ["auc", "brier", "n_trades", "win_rate",
                                                   "mean_profit", "diff_vs_take_all", "p_diff_le_0"]}
                          for n, e in results["models"].items()}).T
    print(f"\n=== Locked test ({len(test):,} trades, {results['n_days']} days); selected: {chosen} ===",
          flush=True)
    print(table.to_string(), flush=True)
    print(f"take every trade: win rate {y.mean():.4f}, mean profit {profit.mean():+.4f} R", flush=True)
    for n, e in results["models"].items():
        print(f"{n}: mean profit CI {np.round(e['mean_profit_ci'], 4)}, "
              f"vs take-all CI {np.round(e['diff_vs_take_all_ci'], 4)}", flush=True)
    print("\n=== Subgroups (selected model) ===\n" + subgroups.round(4).to_string(index=False), flush=True)
    print(f"\nwrote {RESULTS_PATH.relative_to(ROOT)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("select", help="dev only: pick the model, freeze cutoffs, save final models")
    test = sub.add_parser("test", help="score the locked test split once")
    test.add_argument("--force", action="store_true", help="re-score (recorded as rescored=true)")
    args = parser.parse_args()
    cmd_select(args) if args.command == "select" else cmd_test(args)


if __name__ == "__main__":
    main()
