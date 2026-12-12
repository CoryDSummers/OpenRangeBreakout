# Opening Range Breakout trade filter

**Question:** at the first breakout of a stock's 9:30–9:45 opening range, can a classifier tell which trades will reach their 1.5R target before their stop? And does taking only the high-probability ones beat taking every breakout, after costs?

CS 4771 (Python for Machine Learning) final project, University of Idaho, Fall 2026.

## Data
Massive (formerly Polygon.io) 1-minute bars for 150 US tickers, Nov 2021 – Oct 2026, split-adjusted. The data is not in this repo; `orb/get_data.py` downloads it from GitHub release assets:
- `CoryDSummers/orb-data` @ `events-v1`: `events.parquet` (28 MB), the built events table. Used by default.
- `CoryDSummers/ivol-data` @ `v1`: the 150 raw minute-bar files (2.5 GB). Tick `REBUILD_FROM_RAW` in the notebook to rebuild the events table from them with `orb/build_events.py`.

No token is needed. If the data repos are private, set a GitHub token as the Colab secret (or environment variable) `GITHUB_TOKEN`.

## Replicate the results in Google Colab
1. Open `orb_colab.ipynb` in Colab (File → Open notebook → GitHub → `CoryDSummers/OpenRangeBreakout`).
2. Runtime → **Run all**. About 30 minutes on the free CPU runtime with the default 20 Optuna trials per model.

The notebook clones this repo, installs `requirements-colab.txt`, downloads the data, checks the dev split (137,488 rows), then runs the tests, the EDA, the walk-forward folds, both tuned models (logged to MLflow, shown as a table), model selection on dev, and the locked test.

## Run locally
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -u -m orb.get_data --repo CoryDSummers/orb-data --tag events-v1 --out data/events
python -m pytest
```
Then run `orb_colab.ipynb` with `PULL_GITHUB` off, or run each module on its own: `python -u -m orb.baseline --trials 20`, `python -u -m orb.lgbm --trials 20`, `python -u -m orb.evaluate select`, `python -u -m orb.evaluate test`.

## Layout
| Path | What it is |
|---|---|
| `orb_colab.ipynb` | Runs everything, start to finish |
| `orb/get_data.py` | Downloads the data from the GitHub releases |
| `orb/market_data.py` | Raw-bar loading, cleaning, NYSE calendar |
| `orb/build_events.py` | Trade rules, labels and features: one event per ticker-day |
| `orb/eda/` | EDA on the dev split |
| `orb/folds.py` | Walk-forward folds by trading date, 1-session gap |
| `orb/baseline.py` | Logistic-regression baseline, Optuna tuning, MLflow logging |
| `orb/lgbm.py` | LightGBM on the same folds, metrics and trial budget |
| `orb/evaluate.py` | Model selection on dev, then the locked test |
| `orb/tracking.py` | MLflow setup (`mlflow.db`) |
| `tests/` | Label cases on hand-built bars, leakage tests, fold and pipeline checks |
| `data/ticker_universe_150.csv` | Tickers, sector, asset type |
