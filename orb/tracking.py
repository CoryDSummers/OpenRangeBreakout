"""MLflow setup shared by the baseline and the advanced model.

Written by Claude (Dec 9), noted in AI Usage.

Every run goes to one SQLite file in the project folder (mlflow.db, gitignored) under
one experiment, so the baseline and LightGBM runs sit side by side in the UI. Each run
is tagged with the git commit it ran from, which the report cites.

Use it like this in a model script:

    import mlflow
    from orb.tracking import git_tag, setup_mlflow

    setup_mlflow()
    with mlflow.start_run(run_name="logreg_C=1.0", tags=git_tag()):
        mlflow.log_params({"model": "logreg", "C": 1.0})
        for k, fold_scores in enumerate(per_fold):
            mlflow.log_metrics(fold_scores, step=k)     # one step per fold
        mlflow.log_metrics({"mean_auc": ..., "mean_top_r": ...})

Look at the runs:
    mlflow ui --backend-store-uri sqlite:///mlflow.db     # from the project folder
"""
import os
import subprocess
from pathlib import Path

import mlflow

ROOT = Path(__file__).resolve().parents[1]
# The MLFLOW_TRACKING_URI environment variable wins (e.g. a file on Google Drive in Colab)
TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI") or f"sqlite:///{ROOT / 'mlflow.db'}"
EXPERIMENT = "orb-trade-filter"

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")   # quiet console


def git_sha() -> str:
    """Current commit, with '-dirty' if there are uncommitted changes; 'unknown' outside git."""
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                             capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT,
                               capture_output=True, text=True, check=True).stdout.strip()
        return f"{sha}-dirty" if dirty else sha
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def setup_mlflow(experiment: str = EXPERIMENT, tracking_uri: str = TRACKING_URI) -> None:
    """Point MLflow at the project store and experiment."""
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment)
    mlflow.set_experiment_tag("project", "ORB trade filter (PML)")
    print(f"mlflow: {tracking_uri}, experiment '{experiment}', git {git_sha()}", flush=True)


def git_tag() -> dict:
    """Tags to pass to mlflow.start_run(tags=...) so the run records its commit."""
    return {"git_sha": git_sha()}
