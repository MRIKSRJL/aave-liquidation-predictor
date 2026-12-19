# Aave DeFi Liquidation Predictor

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Model](https://img.shields.io/badge/Model-XGBoost-orange)
![Domain](https://img.shields.io/badge/Domain-DeFi%20Risk-purple)
![License](https://img.shields.io/badge/License-MIT-green)
![Security](https://img.shields.io/badge/Security-Secrets%20Hygiene-success)

End-to-end machine learning pipeline for liquidation-risk detection on Aave V3 (Polygon). The project extracts time-aligned account snapshots from The Graph, engineers Health Factor and USD risk features, and trains a calibrated XGBoost classifier.

## TL;DR

- Extraction talks to The Graph with a Bearer API key, retries with backoff and jitter, and persists a pagination cursor so jobs can resume.
- Liquidated accounts are snapshotted at `blockNumber - 1` so features describe pre-liquidation state.
- Feature engineering uses subgraph USD prices from the snapshot block, computes a true Health Factor, and applies the same inclusion rules to healthy and liquidated accounts.
- Training uses a temporal split when timestamps exist, selects hyperparameters and the decision threshold on validation data, calibrates probabilities, and evaluates once on the test set.
- A Windows desktop app opens in its own window: double-click the shortcut or `.exe`, then click **Modéliser**.
- A Streamlit UI (`streamlit run app.py`) remains available for browser-based runs.
- Published metrics from earlier snapshot-biased runs are historical only. Re-extract pre-liquidation data and retrain before treating any score as a benchmark.

## Quickstart: desktop application

Windows users can run the app without a terminal.

### Option A — download the standalone `.exe`

1. Open the latest **Windows desktop executable** workflow run on GitHub Actions.
2. Download the `AaveLiquidationPredictor-windows` artifact.
3. Place `AaveLiquidationPredictor.exe` on the Desktop and double-click it.
4. Click **Modéliser**. The built-in demo dataset is used automatically, and progress is shown live in the window. By default each click draws a new random seed, which is shown in the live log so an interesting run can be reproduced later.

### Option B — create a Desktop shortcut from a clone

1. Install Python 3.10+ and `pip install -r requirements.txt`.
2. Double-click `Creer_raccourci_Bureau.bat`.
3. Double-click the new **Aave Liquidation Predictor** icon on the Desktop.
4. Click **Modéliser**.

Advanced options (CSV upload, The Graph, costs, calibration, search preset, and the demo random-draw toggle) stay inside **Paramètres avancés**. Uncheck **Nouveau tirage aléatoire à chaque lancement** to reuse the fixed seed. After training, use **Scorer** to evaluate one account.

To rebuild the `.exe` locally on Windows:

```powershell
pip install -r requirements.txt pyinstaller pillow
powershell -ExecutionPolicy Bypass -File installer/build_windows.ps1
```

## Quickstart: web interface

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL shown in the terminal. Keep **Demo dataset** selected and click **Run modeling**. That path uses a built-in synthetic Aave-style table, so you can train, inspect results, and score accounts without a `GRAPH_API_KEY`. By default each run draws a new demo seed; uncheck **New random draw on each run** to keep a fixed seed.

The UI also accepts an uploaded or local features CSV, optional live extraction from The Graph, and saved artifacts in `artifacts/`.

## Why This Project

Liquidations in DeFi are rare and high-impact. The modeling problem combines:

- Severe class imbalance
- Time-sensitive on-chain state
- An operational trade-off between missed liquidations and false alarms

## Pipeline Overview

### 1) Data extraction

- `extract.py` pages through `accounts` and writes healthy snapshots.
- `extract_liquidated.py` pages through `liquidates` using the **event** `id` as the cursor, then time-travels each `liquidatee` to the block before the liquidation.
- Shared GraphQL client: `graph_client.py`.
- Both extractors support `--resume`, `--overwrite`, `--max-pages`, and `--page-size`.

Live workflow against The Graph:

1. Copy `.env.example` to `.env` and set `GRAPH_API_KEY`.
2. Run `python extract.py` to snapshot accounts at the latest indexed block. Pass `--snapshot-block <n>` for a historical healthy cohort.
3. Run `python extract_liquidated.py` to collect liquidation events and pre-liquidation account state.
4. Each written record stores `snapshot_block` and `snapshot_timestamp`.

The Graph gateway URL does **not** include the API key. Requests send `Authorization: Bearer <key>`.

### 2) Feature engineering

`feature_engineering.py` builds one row per borrower snapshot:

- USD collateral and debt from open positions (`balance > 0`)
- True Health Factor from collateral value weighted by each market `liquidationThreshold`
- LTV, with insolvency (`collateral = 0` and `debt > 0`) recorded as missing LTV plus `is_insolvent = 1`
- Composition and concentration features
- Identical inclusion rules for both cohorts: keep accounts with open debt

Default pricing uses `inputTokenPriceUSD` / `lastPriceUSD` captured at the snapshot block. `--price-source historical` uses CoinGecko daily prices for the snapshot date. `--price-source live` uses today's spot prices and is intended only for live scoring.

### 3) Training and inference

`train_model.py`:

- Splits chronologically when `snapshot_timestamp` is present, otherwise uses a stratified train/validation/test fallback
- Tunes a small hyperparameter grid and the decision threshold on validation predictions
- Fits sigmoid (Platt) calibration on validation scores
- Evaluates once on the untouched test set and reports trivial always-negative / always-positive business costs
- Saves `artifacts/model.ubj`, `artifacts/model.json`, `artifacts/metadata.json`, and `artifacts/calibration.json`

`predict.py` loads those artifacts and writes calibrated probabilities.

### 4) Web interface

`app.py` is a Streamlit front end over the same Python functions used by the CLI:

- **Model**: 1-click demo training, CSV upload, or a local feature file, with optional split, cost, calibration, search, and seed controls
- **Results**: PR-AUC, ROC-AUC, validation-selected threshold, business cost versus trivial baselines, diagnostic charts, and artifact / prediction export
- **Predict**: single-account form or batch CSV scoring from the in-session model or saved artifacts
- **Live pipeline**: optional extraction and feature engineering from The Graph, with page limits, resume, and progress feedback

## Project Structure

```text
.
|- app.py
|- desktop_app.py
|- desktop_ui.py
|- desktop_worker.py
|- desktop_launcher.py
|- demo_dataset.py
|- pipeline.py
|- ui_helpers.py
|- installer/
|- Creer_raccourci_Bureau.bat
|- extract.py
|- extract_liquidated.py
|- feature_engineering.py
|- train_model.py
|- predict.py
|- graph_client.py
|- queries.py
|- prices.py
|- checkpoint.py
|- config.py
|- tests/
|- requirements.txt
|- requirements-dev.txt
|- pyproject.toml
|- .env.example
|- .github/workflows/ci.yml
|- LICENSE
|- README.md
```

## Setup

### Prerequisites

- Python 3.10+

### Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
```

`requirements.txt` is enough to launch the UI. Use `requirements-dev.txt` to run lint and tests.

## Environment Variables

```bash
cp .env.example .env
```

Set:

```env
GRAPH_API_KEY=your_graph_api_key_here
```

The placeholder `your_graph_api_key_here` is rejected by the extraction preflight check.

## Run the Pipeline

CLI workflow:

```bash
python extract.py --max-pages 5
python extract_liquidated.py --max-pages 5
python feature_engineering.py
python train_model.py
python predict.py --input aave_dataset_advanced.csv --output predictions.csv
```

The same steps are available in the Streamlit UI.

Useful extraction flags:

```bash
python extract.py --snapshot-block latest --resume --page-size 100
python extract.py --overwrite --snapshot-block 55000000
python extract_liquidated.py --overwrite --max-pages 20
```

Generated local artifacts (gitignored):

- `aave_raw_users.jsonl`
- `aave_liquidated_users.jsonl`
- `aave_dataset_advanced.csv`
- `.checkpoints/`
- `artifacts/`

## Metrics

Earlier README numbers (for example holdout PR-AUC `0.0886`) came from a pipeline that mixed post-liquidation snapshots, live spot prices, and threshold tuning on the test set. Those figures are **not** regenerated here.

After pulling this revision:

1. Re-extract healthy and liquidated cohorts with the commands above.
2. Rebuild `aave_dataset_advanced.csv`.
3. Retrain and read metrics from `artifacts/metadata.json`.

Until that fresh run exists, treat model quality as unmeasured on the corrected dataset.

## Tests and Lint

```bash
ruff check .
ruff format --check .
pytest
```

Tests mock The Graph and do not require a live API key. Streamlit coverage uses `AppTest` and the built-in demo dataset.

## Security Notes

- `.env` is excluded by `.gitignore`
- `.env.example` contains a placeholder only
- The API key is sent as a Bearer header so it is less likely to leak through URL or request logs
- Data artifacts, checkpoints, and model binaries are ignored
- If a key is exposed, rotate it immediately in The Graph dashboard

## Limitations

- Nested position pages are capped at 1,000 rows per request; the extractor paginates further when a page is saturated
- Historical CoinGecko lookups are rate-limited; subgraph snapshot prices are the default
- This is a research pipeline, not production trading infrastructure and not financial advice

## License

MIT. See [LICENSE](LICENSE).
