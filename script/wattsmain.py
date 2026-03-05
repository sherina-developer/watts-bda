import argparse
import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
PLOTS_DIR = ARTIFACTS_DIR / "plots"
MODEL_PATH = ARTIFACTS_DIR / "watts_model.joblib"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"
METADATA_PATH = ARTIFACTS_DIR / "metadata.json"
BASELINES_PATH = ARTIFACTS_DIR / "zone_baselines.json"

ZONE_LABELS = {
    "AEP": "American Electric Power",
    "COMED": "Commonwealth Edison",
    "DAYTON": "Dayton Power and Light",
    "DEOK": "Duke Energy Ohio and Kentucky",
    "DOM": "Dominion",
    "DUQ": "Duquesne Light",
    "EKPC": "East Kentucky Power Cooperative",
    "FE": "FirstEnergy",
    "NI": "Northern Illinois",
    "PJME": "PJM East",
    "PJMW": "PJM West",
    "PJM_Load": "PJM Total Load",
}


def _load_zone_csv(csv_path: Path) -> pd.DataFrame:
    zone_name = csv_path.name.replace("_hourly.csv", "")
    df = pd.read_csv(csv_path)
    load_cols = [c for c in df.columns if c.endswith("_MW")]
    if "Datetime" not in df.columns or not load_cols:
        raise ValueError(f"Unexpected schema in {csv_path}")

    zone_df = df[["Datetime", load_cols[0]]].copy()
    zone_df.columns = ["datetime", "load_mw"]
    zone_df["zone"] = zone_name
    return zone_df


def load_dataset() -> pd.DataFrame:
    csv_files = sorted(DATA_DIR.glob("*_hourly.csv"))
    csv_files = [p for p in csv_files if p.name != "pjm_hourly_est.csv"]
    if not csv_files:
        raise FileNotFoundError("No hourly csv files found in data/")

    frames = [_load_zone_csv(path) for path in csv_files]
    full_df = pd.concat(frames, ignore_index=True)
    full_df["datetime"] = pd.to_datetime(full_df["datetime"], errors="coerce")
    full_df["load_mw"] = pd.to_numeric(full_df["load_mw"], errors="coerce")
    full_df = full_df.dropna(subset=["datetime", "load_mw", "zone"]).sort_values("datetime")
    return full_df


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    feat_df = df.copy()
    feat_df["hour"] = feat_df["datetime"].dt.hour
    feat_df["dayofweek"] = feat_df["datetime"].dt.dayofweek
    feat_df["month"] = feat_df["datetime"].dt.month
    feat_df["year"] = feat_df["datetime"].dt.year
    feat_df["is_weekend"] = feat_df["dayofweek"].isin([5, 6]).astype(int)
    return feat_df


def display_zone(zone_code: str) -> str:
    return f"{zone_code} - {ZONE_LABELS.get(zone_code, zone_code)}"


def build_zone_lookup(zones: list[str]) -> dict[str, str]:
    lookup: dict[str, str] = {}
    for zone in zones:
        label = ZONE_LABELS.get(zone, zone)
        lookup[zone.lower()] = zone
        lookup[label.lower()] = zone
        lookup[f"{zone} - {label}".lower()] = zone
    return lookup


def normalize_zone_input(zone_input: str, zones: list[str]) -> str | None:
    token = zone_input.strip()
    if token.isdigit():
        idx = int(token) - 1
        if 0 <= idx < len(zones):
            return zones[idx]
    return build_zone_lookup(zones).get(token.lower())


def train_and_evaluate(df: pd.DataFrame) -> tuple[Pipeline, dict, pd.DataFrame, pd.DataFrame]:
    feat_df = add_time_features(df).sort_values("datetime").reset_index(drop=True)

    split_idx = int(len(feat_df) * 0.8)
    train_df = feat_df.iloc[:split_idx]
    test_df = feat_df.iloc[split_idx:]

    feature_cols = ["zone", "hour", "dayofweek", "month", "year", "is_weekend"]
    target_col = "load_mw"

    preprocessor = ColumnTransformer(
        transformers=[
            ("zone", OneHotEncoder(handle_unknown="ignore"), ["zone"]),
            ("num", "passthrough", ["hour", "dayofweek", "month", "year", "is_weekend"]),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=40,
                    max_depth=12,
                    min_samples_leaf=20,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    model.fit(train_df[feature_cols], train_df[target_col])
    preds = model.predict(test_df[feature_cols])

    mae = mean_absolute_error(test_df[target_col], preds)
    rmse = np.sqrt(mean_squared_error(test_df[target_col], preds))
    r2 = r2_score(test_df[target_col], preds)
    mape = (
        np.abs((test_df[target_col] - preds) / test_df[target_col])
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
        .mean()
        * 100
    )

    metrics = {
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "mae": float(mae),
        "rmse": float(rmse),
        "r2": float(r2),
        "mape_pct": float(mape),
    }

    predictions = test_df[["datetime", "zone", "hour", "dayofweek", "month", "year", "is_weekend", "load_mw"]].copy()
    predictions["predicted_load_mw"] = preds
    predictions["residual_mw"] = predictions["load_mw"] - predictions["predicted_load_mw"]
    return model, metrics, predictions, feat_df


def get_feature_importance(model: Pipeline) -> pd.DataFrame:
    preprocessor = model.named_steps["preprocessor"]
    regressor = model.named_steps["regressor"]
    feature_names = preprocessor.get_feature_names_out()
    importance = regressor.feature_importances_
    importance_df = pd.DataFrame({"feature": feature_names, "importance": importance}).sort_values(
        "importance", ascending=False
    )
    return importance_df


def build_zone_baselines(raw_df: pd.DataFrame) -> dict:
    baselines: dict[str, dict[str, float]] = {}
    for zone, grp in raw_df.groupby("zone"):
        q = grp["load_mw"].quantile([0.25, 0.5, 0.75, 0.9]).to_dict()
        baselines[zone] = {
            "p25": float(q.get(0.25, np.nan)),
            "p50": float(q.get(0.5, np.nan)),
            "p75": float(q.get(0.75, np.nan)),
            "p90": float(q.get(0.9, np.nan)),
        }
    return baselines


def classify_demand(pred_mw: float, zone: str, baselines: dict) -> str:
    b = baselines.get(zone)
    if not b:
        return "Unknown"
    if pred_mw >= b["p90"]:
        return "Extreme"
    if pred_mw >= b["p75"]:
        return "High"
    if pred_mw <= b["p25"]:
        return "Low"
    return "Normal"


def save_artifacts(
    model: Pipeline,
    metrics: dict,
    predictions: pd.DataFrame,
    raw_df: pd.DataFrame,
    importance_df: pd.DataFrame,
    baselines: dict,
) -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH, compress=3)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    predictions.to_csv(ARTIFACTS_DIR / "predictions.csv", index=False)
    raw_df.to_csv(ARTIFACTS_DIR / "all_zones_clean.csv", index=False)
    importance_df.to_csv(ARTIFACTS_DIR / "feature_importance.csv", index=False)
    metadata = {
        "datetime_min": str(raw_df["datetime"].min()),
        "datetime_max": str(raw_df["datetime"].max()),
        "zones": sorted(raw_df["zone"].unique().tolist()),
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    BASELINES_PATH.write_text(json.dumps(baselines, indent=2), encoding="utf-8")


def cache_available() -> bool:
    required_files = [
        MODEL_PATH,
        METRICS_PATH,
        METADATA_PATH,
    ]
    return all(path.exists() for path in required_files)


def load_cache() -> tuple[Pipeline, dict, list[str], pd.Timestamp, pd.Timestamp, dict]:
    model = joblib.load(MODEL_PATH)
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    if BASELINES_PATH.exists():
        baselines = json.loads(BASELINES_PATH.read_text(encoding="utf-8"))
    else:
        fallback_path = ARTIFACTS_DIR / "all_zones_clean.csv"
        if fallback_path.exists():
            cached_df = pd.read_csv(fallback_path)
            baselines = build_zone_baselines(cached_df)
        else:
            baselines = {}
    zones = sorted(metadata["zones"])
    min_dt = pd.Timestamp(metadata["datetime_min"])
    max_dt = pd.Timestamp(metadata["datetime_max"])
    return model, metrics, zones, min_dt, max_dt, baselines


def create_visualizations(raw_df: pd.DataFrame, predictions: pd.DataFrame, importance_df: pd.DataFrame) -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    hourly = raw_df.groupby("datetime", as_index=False)["load_mw"].mean()
    plt.figure(figsize=(12, 5))
    plt.plot(hourly["datetime"], hourly["load_mw"], linewidth=1)
    plt.title("Average Load Over Time")
    plt.xlabel("Datetime")
    plt.ylabel("Load (MW)")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "overall_trend.png", dpi=150)
    plt.close()

    hour_profile = raw_df.groupby("hour", as_index=False)["load_mw"].mean()
    plt.figure(figsize=(10, 5))
    plt.plot(hour_profile["hour"], hour_profile["load_mw"], marker="o")
    plt.title("Average Load by Hour")
    plt.xlabel("Hour")
    plt.ylabel("Load (MW)")
    plt.xticks(range(0, 24, 1))
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "hourly_profile.png", dpi=150)
    plt.close()

    heatmap_df = raw_df.groupby(["dayofweek", "hour"], as_index=False)["load_mw"].mean()
    heat = heatmap_df.pivot(index="dayofweek", columns="hour", values="load_mw").sort_index()
    plt.figure(figsize=(12, 5))
    plt.imshow(heat.values, aspect="auto", cmap="viridis")
    plt.colorbar(label="Load (MW)")
    plt.title("Heatmap: Average Load by Day of Week and Hour")
    plt.xlabel("Hour")
    plt.ylabel("Day of Week (0=Mon)")
    plt.xticks(np.arange(0, 24, 2))
    plt.yticks(np.arange(0, 7, 1))
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "day_hour_heatmap.png", dpi=150)
    plt.close()

    month_zone = raw_df.groupby(["zone", "month"], as_index=False)["load_mw"].mean()
    top_zones = month_zone.groupby("zone")["load_mw"].mean().sort_values(ascending=False).head(5).index.tolist()
    plt.figure(figsize=(11, 6))
    for zone in top_zones:
        zone_data = month_zone[month_zone["zone"] == zone]
        plt.plot(zone_data["month"], zone_data["load_mw"], marker="o", label=zone)
    plt.title("Monthly Seasonality (Top 5 Zones)")
    plt.xlabel("Month")
    plt.ylabel("Load (MW)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "monthly_seasonality_top5.png", dpi=150)
    plt.close()

    sample_pred = predictions.sample(min(20000, len(predictions)), random_state=42)
    plt.figure(figsize=(6, 6))
    plt.scatter(sample_pred["load_mw"], sample_pred["predicted_load_mw"], s=5, alpha=0.4)
    lims = [
        min(sample_pred["load_mw"].min(), sample_pred["predicted_load_mw"].min()),
        max(sample_pred["load_mw"].max(), sample_pred["predicted_load_mw"].max()),
    ]
    plt.plot(lims, lims, "r--", linewidth=1)
    plt.title("Actual vs Predicted (Sample)")
    plt.xlabel("Actual Load (MW)")
    plt.ylabel("Predicted Load (MW)")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "actual_vs_predicted.png", dpi=150)
    plt.close()

    plt.figure(figsize=(10, 5))
    plt.hist(predictions["residual_mw"], bins=60, alpha=0.8)
    plt.title("Residual Distribution")
    plt.xlabel("Residual (Actual - Predicted) MW")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "residual_distribution.png", dpi=150)
    plt.close()

    top_imp = importance_df.head(15).iloc[::-1]
    plt.figure(figsize=(10, 6))
    plt.barh(top_imp["feature"], top_imp["importance"])
    plt.title("Top Feature Importances")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "feature_importance.png", dpi=150)
    plt.close()


def create_project_insights(raw_df: pd.DataFrame) -> dict:
    zone_stats = (
        raw_df.groupby("zone")["load_mw"]
        .agg(["mean", "max", "min"])
        .rename(columns={"mean": "avg_mw", "max": "peak_mw", "min": "min_mw"})
        .round(2)
        .sort_values("avg_mw", ascending=False)
    )
    peak_hours = raw_df.groupby("hour")["load_mw"].mean().sort_values(ascending=False).head(3).round(2).to_dict()
    insights = {
        "top_zones_by_average_load_mw": zone_stats.head(5).to_dict(orient="index"),
        "top_3_peak_hours_global": peak_hours,
        "global_datetime_range": {
            "start": str(raw_df["datetime"].min()),
            "end": str(raw_df["datetime"].max()),
        },
    }
    (ARTIFACTS_DIR / "insights.json").write_text(json.dumps(insights, indent=2), encoding="utf-8")
    zone_stats.to_csv(ARTIFACTS_DIR / "zone_stats.csv")
    return insights


def predict_with_uncertainty(model: Pipeline, features_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    preprocessor = model.named_steps["preprocessor"]
    regressor = model.named_steps["regressor"]
    transformed = preprocessor.transform(features_df)
    tree_preds = np.array([est.predict(transformed) for est in regressor.estimators_])
    mean_pred = tree_preds.mean(axis=0)
    std_pred = tree_preds.std(axis=0)
    low_pred = mean_pred - 1.96 * std_pred
    high_pred = mean_pred + 1.96 * std_pred
    return mean_pred, low_pred, high_pred


def check_datetime_range(dt: pd.Timestamp, min_dt: pd.Timestamp, max_dt: pd.Timestamp) -> str:
    if min_dt <= dt <= max_dt:
        return "in_range"
    return "out_of_range"


def build_feature_rows(zones: list[str], input_df: pd.DataFrame) -> pd.DataFrame:
    if "zone" not in input_df.columns or "datetime" not in input_df.columns:
        raise ValueError("Batch file must have columns: zone, datetime")

    work = input_df.copy()
    work["zone"] = work["zone"].apply(lambda z: normalize_zone_input(str(z), zones))
    work["datetime"] = pd.to_datetime(work["datetime"], errors="coerce")
    work = work.dropna(subset=["zone", "datetime"]).reset_index(drop=True)
    if work.empty:
        raise ValueError("No valid rows after parsing zone/datetime in batch file.")

    work = add_time_features(work)
    return work


def run_single_prediction(
    model: Pipeline,
    zones: list[str],
    zone_input: str,
    dt_input: str,
    min_dt: pd.Timestamp,
    max_dt: pd.Timestamp,
    baselines: dict,
) -> None:
    zone = normalize_zone_input(zone_input, zones)
    if zone is None:
        raise ValueError(f"Invalid --predict-zone: {zone_input}")
    dt = pd.to_datetime(dt_input)
    features = pd.DataFrame(
        [
            {
                "zone": zone,
                "hour": dt.hour,
                "dayofweek": dt.dayofweek,
                "month": dt.month,
                "year": dt.year,
                "is_weekend": int(dt.dayofweek in [5, 6]),
            }
        ]
    )
    pred, low, high = predict_with_uncertainty(model, features)
    range_status = check_datetime_range(dt, min_dt, max_dt)
    level = classify_demand(float(pred[0]), zone, baselines)
    print(
        f"\nSingle prediction -> Zone: {display_zone(zone)}, Datetime: {dt}, "
        f"Load: {pred[0]:,.2f} MW (95% range: {low[0]:,.2f} to {high[0]:,.2f} MW), "
        f"status: {range_status}, demand_level: {level}"
    )


def run_batch_prediction(
    model: Pipeline,
    zones: list[str],
    batch_input: Path,
    batch_output: Path,
    min_dt: pd.Timestamp,
    max_dt: pd.Timestamp,
    baselines: dict,
) -> None:
    batch_df = pd.read_csv(batch_input)
    feat_df = build_feature_rows(zones, batch_df)
    features = feat_df[["zone", "hour", "dayofweek", "month", "year", "is_weekend"]]
    pred, low, high = predict_with_uncertainty(model, features)

    out_df = feat_df[["zone", "datetime"]].copy()
    out_df["predicted_load_mw"] = pred
    out_df["lower_95_mw"] = low
    out_df["upper_95_mw"] = high
    out_df["range_status"] = out_df["datetime"].apply(lambda x: check_datetime_range(pd.Timestamp(x), min_dt, max_dt))
    out_df["demand_level"] = out_df.apply(
        lambda r: classify_demand(float(r["predicted_load_mw"]), str(r["zone"]), baselines), axis=1
    )
    out_df.to_csv(batch_output, index=False)
    print(f"Batch prediction saved to: {batch_output}")


def run_daily_optimizer(model: Pipeline, zones: list[str], zone_input: str, date_input: str) -> None:
    zone = normalize_zone_input(zone_input, zones)
    if zone is None:
        raise ValueError(f"Invalid --predict-zone for optimizer: {zone_input}")
    day = pd.to_datetime(date_input).normalize()
    rows = []
    for hour in range(24):
        dt = day + pd.Timedelta(hours=hour)
        rows.append(
            {
                "zone": zone,
                "hour": dt.hour,
                "dayofweek": dt.dayofweek,
                "month": dt.month,
                "year": dt.year,
                "is_weekend": int(dt.dayofweek in [5, 6]),
                "datetime": dt,
            }
        )
    daily = pd.DataFrame(rows)
    pred, _, _ = predict_with_uncertainty(model, daily[["zone", "hour", "dayofweek", "month", "year", "is_weekend"]])
    daily["predicted_load_mw"] = pred
    best = daily.sort_values("predicted_load_mw").head(3)
    print(f"\nBest low-load hours for {display_zone(zone)} on {day.date()}:")
    for _, row in best.iterrows():
        print(f"- {row['datetime']}: {row['predicted_load_mw']:,.2f} MW")


def interactive_prediction(
    model: Pipeline,
    zones: list[str],
    min_dt: pd.Timestamp,
    max_dt: pd.Timestamp,
    baselines: dict,
) -> None:
    if not sys.stdin.isatty():
        return

    print("\nInteractive Prediction")
    print("Enter details for custom prediction. Type 'q' at zone prompt to quit.")
    print("You can enter zone code (example: NI), zone name, or index number.")
    print("Datetime format: YYYY-MM-DD HH:MM")
    print(f"Training date range: {min_dt} to {max_dt}")
    print("\nAvailable zones:")
    for i, zone in enumerate(zones, start=1):
        print(f"{i}. {display_zone(zone)}")

    while True:
        try:
            zone_raw = input("\nZone: ").strip()
        except KeyboardInterrupt:
            print("\nExited interactive mode.")
            break

        if zone_raw.lower() == "q":
            break
        zone = normalize_zone_input(zone_raw, zones)
        if zone is None:
            print("Invalid zone. Please choose from the list.")
            continue

        dt_text = input("Datetime: ").strip()
        try:
            dt = pd.to_datetime(dt_text)
        except Exception:
            print("Invalid datetime format.")
            continue

        features = pd.DataFrame(
            [
                {
                    "zone": zone,
                    "hour": dt.hour,
                    "dayofweek": dt.dayofweek,
                    "month": dt.month,
                    "year": dt.year,
                    "is_weekend": int(dt.dayofweek in [5, 6]),
                }
            ]
        )
        pred, low, high = predict_with_uncertainty(model, features)
        status = check_datetime_range(dt, min_dt, max_dt)
        level = classify_demand(float(pred[0]), zone, baselines)
        print(
            f"Predicted load for {display_zone(zone)} at {dt}: {pred[0]:,.2f} MW "
            f"(95% range: {low[0]:,.2f} to {high[0]:,.2f} MW) | {status} | {level}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="WATTS end-to-end training and forecasting")
    parser.add_argument("--predict-zone", type=str, default=None, help="Zone code/name for single prediction")
    parser.add_argument("--predict-datetime", type=str, default=None, help="Datetime for single prediction")
    parser.add_argument("--batch-input", type=str, default=None, help="Path to CSV with columns: zone,datetime")
    parser.add_argument("--batch-output", type=str, default=str(ARTIFACTS_DIR / "batch_predictions.csv"))
    parser.add_argument("--no-interactive", action="store_true", help="Skip interactive prompt")
    parser.add_argument("--retrain", action="store_true", help="Force retraining and regenerate all artifacts")
    parser.add_argument("--predict-only", action="store_true", help="Use cache only. Do not load data or retrain.")
    parser.add_argument("--optimize-date", type=str, default=None, help="Find 3 lowest predicted-load hours for date")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.predict_only:
        if not cache_available():
            raise FileNotFoundError("No cache found. Run once with --retrain to build artifacts.")
        print("Predict-only mode: using cached artifacts only.")
        model, metrics, zones, min_dt, max_dt, baselines = load_cache()
    elif not args.retrain and cache_available():
        print("Using cached model and artifacts. Skipping retraining.")
        model, metrics, zones, min_dt, max_dt, baselines = load_cache()
    else:
        if args.retrain:
            print("Retrain requested. Building model from source data...")
        else:
            print("Cache not found. Building model from source data...")

        print("Loading datasets...")
        raw_df = load_dataset()
        zones = sorted(raw_df["zone"].unique().tolist())
        min_dt = pd.Timestamp(raw_df["datetime"].min())
        max_dt = pd.Timestamp(raw_df["datetime"].max())
        print(f"Rows loaded: {len(raw_df):,}")
        print("Zones:")
        for zone in zones:
            print(f"- {display_zone(zone)}")

        print("Training model...")
        model, metrics, predictions, feat_df = train_and_evaluate(raw_df)
        importance_df = get_feature_importance(model)
        baselines = build_zone_baselines(feat_df)
        save_artifacts(model, metrics, predictions, feat_df, importance_df, baselines)
        create_visualizations(feat_df, predictions, importance_df)
        insights = create_project_insights(feat_df)

        print("Training complete. Metrics:")
        for key, value in metrics.items():
            print(f"- {key}: {value}")
        print(f"Artifacts saved to: {ARTIFACTS_DIR}")
        print(f"Plots saved to: {PLOTS_DIR}")
        print("Top peak hours:", insights["top_3_peak_hours_global"])

    print("Loaded metrics:")
    for key, value in metrics.items():
        print(f"- {key}: {value}")
    print("Available zones:")
    for zone in zones:
        print(f"- {display_zone(zone)}")
    print(f"Training date range: {min_dt} to {max_dt}")

    if args.predict_zone and args.predict_datetime:
        run_single_prediction(model, zones, args.predict_zone, args.predict_datetime, min_dt, max_dt, baselines)
    if args.batch_input:
        run_batch_prediction(model, zones, Path(args.batch_input), Path(args.batch_output), min_dt, max_dt, baselines)
    if args.predict_zone and args.optimize_date:
        run_daily_optimizer(model, zones, args.predict_zone, args.optimize_date)
    if not args.no_interactive and not args.predict_zone and not args.batch_input:
        interactive_prediction(model, zones, min_dt, max_dt, baselines)


if __name__ == "__main__":
    main()
