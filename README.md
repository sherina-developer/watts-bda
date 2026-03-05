# WATTS Smart Energy Analytics (End-to-End)

This project builds an end-to-end electricity load forecasting application using PJM hourly datasets.

## What this project includes

- Data ingestion from all zone-level `*_hourly.csv` files in `data/`
- Feature engineering from datetime (hour, day-of-week, month, year, weekend flag)
- ML training with a global multi-zone model (Random Forest)
- Evaluation metrics (MAE, RMSE, R2, MAPE)
- Auto-generated visualizations:
  - overall trend
  - hourly profile
  - day-hour heatmap
  - monthly seasonality (top zones)
  - actual vs predicted scatter
  - residual distribution
  - feature importance
- Project insights:
  - top zones by average load
  - top 3 peak hours
- Confidence-aware forecasting:
  - prediction + 95% range
  - in-range/out-of-range indicator for datetime
- Batch prediction support (`zone`, `datetime` input CSV)
- Saved artifacts for reuse:
  - `artifacts/watts_model.joblib`
  - `artifacts/metrics.json`
  - `artifacts/predictions.csv`
  - `artifacts/all_zones_clean.csv`
  - `artifacts/insights.json`
  - `artifacts/zone_stats.csv`
  - `artifacts/feature_importance.csv`
  - `artifacts/metadata.json`
  - `artifacts/plots/*.png`
- Streamlit interface for:
  - Metrics dashboard
  - Actual vs predicted chart
  - Interactive load prediction with confidence range
  - Demand-level classification (Low/Normal/High/Extreme)
  - Daily optimizer (best low-load hours)
  - Batch prediction upload/download
  - Extra analytics tab

## Project structure

```text
watts.bda/
  data/
  script/
    wattsmain.py      # training pipeline
    interface.py      # streamlit app
  artifacts/          # generated after training
  requirements.txt
  README.md
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run training

```bash
python script/wattsmain.py
```

By default, if artifacts already exist, the script uses cache and skips retraining for faster startup.

## Force retrain

```bash
python script/wattsmain.py --retrain
```

## Single prediction from CLI

```bash
python script/wattsmain.py --predict-only --no-interactive --predict-zone PJM_Load --predict-datetime "2018-01-15 13:00"
```

## Daily optimizer from CLI

```bash
python script/wattsmain.py --predict-only --predict-zone NI --optimize-date "2020-01-15" --no-interactive
```

## Batch prediction from CLI

Input CSV format:

```csv
zone,datetime
NI,2020-01-15 18:00
PJM_Load,2021-07-04 14:00
```

Run:

```bash
python script/wattsmain.py --no-interactive --batch-input your_input.csv --batch-output artifacts/batch_predictions.csv
```

## Interactive prediction from CLI

```bash
python script/wattsmain.py
```

Then enter `zone` and `datetime` values in terminal.

## Run interface

```bash
streamlit run script/interface.py
```

## HTML/CSS Website Interface

This repo also includes a Flask website with plain HTML/CSS/JS:

- Backend: [app.py](C:/Users/sheri/OneDrive/Desktop/watts.bda/app.py)
- Frontend HTML: [index.html](C:/Users/sheri/OneDrive/Desktop/watts.bda/web/templates/index.html)
- Frontend CSS: [style.css](C:/Users/sheri/OneDrive/Desktop/watts.bda/web/static/style.css)
- Frontend JS: [app.js](C:/Users/sheri/OneDrive/Desktop/watts.bda/web/static/app.js)

### Run website locally

```bash
pip install -r requirements.txt
python app.py
```

Open: `http://127.0.0.1:8000`

### API endpoints (website uses these)

- `GET /api/meta`
- `POST /api/predict`
- `POST /api/optimize`
- `GET /plots/<filename>`

## Deploy/Host Guide (Render)

1. Push this project to GitHub.
2. Go to Render and create a new **Web Service** from your repo.
3. Set:
   - Build Command: `pip install -r requirements.txt`
   - Start Command: `gunicorn app:app`
4. Deploy.
5. Ensure `artifacts/` is present in repo (or run training during build).

### If artifacts are missing on server

Run once before deploy:

```bash
python script/wattsmain.py --retrain --no-interactive
```

Then commit `artifacts/` files so deployed app can load cached model.

## Notes

- `pjm_hourly_est.csv` is excluded from training because zone-specific files are already used.
- The UI predicts load for available historical datetime range in the dataset.
