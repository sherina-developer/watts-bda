import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st


ROOT_DIR = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
PLOTS_DIR = ARTIFACTS_DIR / "plots"
MODEL_PATH = ARTIFACTS_DIR / "watts_model.joblib"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"
PREDICTIONS_PATH = ARTIFACTS_DIR / "predictions.csv"
RAW_PATH = ARTIFACTS_DIR / "all_zones_clean.csv"
METADATA_PATH = ARTIFACTS_DIR / "metadata.json"
FEATURE_IMPORTANCE_PATH = ARTIFACTS_DIR / "feature_importance.csv"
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


def display_zone(zone_code: str) -> str:
    return f"{zone_code} - {ZONE_LABELS.get(zone_code, zone_code)}"


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metrics():
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


@st.cache_data
def load_predictions():
    df = pd.read_csv(PREDICTIONS_PATH)
    df["datetime"] = pd.to_datetime(df["datetime"])
    return df


@st.cache_data
def load_raw():
    df = pd.read_csv(RAW_PATH)
    df["datetime"] = pd.to_datetime(df["datetime"])
    return df


@st.cache_data
def load_metadata():
    return json.loads(METADATA_PATH.read_text(encoding="utf-8"))


@st.cache_data
def load_feature_importance():
    return pd.read_csv(FEATURE_IMPORTANCE_PATH)


@st.cache_data
def load_baselines(raw_df: pd.DataFrame):
    if BASELINES_PATH.exists():
        return json.loads(BASELINES_PATH.read_text(encoding="utf-8"))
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


def make_features(zone: str, dt: pd.Timestamp) -> pd.DataFrame:
    return pd.DataFrame(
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


def predict_with_uncertainty(model, features_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    preprocessor = model.named_steps["preprocessor"]
    regressor = model.named_steps["regressor"]
    transformed = preprocessor.transform(features_df)
    tree_preds = np.array([est.predict(transformed) for est in regressor.estimators_])
    mean_pred = tree_preds.mean(axis=0)
    std_pred = tree_preds.std(axis=0)
    low_pred = mean_pred - 1.96 * std_pred
    high_pred = mean_pred + 1.96 * std_pred
    return mean_pred, low_pred, high_pred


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


def optimize_daily_hours(model, zone: str, date_value) -> pd.DataFrame:
    day = pd.Timestamp(date_value).normalize()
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
    daily_df = pd.DataFrame(rows)
    features = daily_df[["zone", "hour", "dayofweek", "month", "year", "is_weekend"]]
    pred, low, high = predict_with_uncertainty(model, features)
    daily_df["predicted_load_mw"] = pred
    daily_df["lower_95_mw"] = low
    daily_df["upper_95_mw"] = high
    return daily_df.sort_values("predicted_load_mw")


def run_batch_ui_prediction(model, zone_map: dict[str, str], data: pd.DataFrame, min_dt: pd.Timestamp, max_dt: pd.Timestamp) -> pd.DataFrame:
    if "zone" not in data.columns or "datetime" not in data.columns:
        raise ValueError("Uploaded CSV must include columns: zone, datetime")

    work = data.copy()
    work["zone"] = work["zone"].astype(str).str.strip().str.lower().map(zone_map)
    work["datetime"] = pd.to_datetime(work["datetime"], errors="coerce")
    work = work.dropna(subset=["zone", "datetime"])
    if work.empty:
        raise ValueError("No valid rows after parsing zone and datetime.")

    feat = pd.DataFrame(
        {
            "zone": work["zone"],
            "hour": work["datetime"].dt.hour,
            "dayofweek": work["datetime"].dt.dayofweek,
            "month": work["datetime"].dt.month,
            "year": work["datetime"].dt.year,
            "is_weekend": work["datetime"].dt.dayofweek.isin([5, 6]).astype(int),
        }
    )
    pred, low, high = predict_with_uncertainty(model, feat)
    out = work[["zone", "datetime"]].copy()
    out["predicted_load_mw"] = pred
    out["lower_95_mw"] = low
    out["upper_95_mw"] = high
    out["range_status"] = np.where((out["datetime"] >= min_dt) & (out["datetime"] <= max_dt), "in_range", "out_of_range")
    return out


def main():
    st.set_page_config(page_title="WATTS Energy Forecast", layout="wide")
    st.title("WATTS Smart Energy Forecasting")
    st.caption("End-to-end analytics, confidence-aware forecasting, and batch prediction")

    required = [MODEL_PATH, METRICS_PATH, PREDICTIONS_PATH, RAW_PATH, METADATA_PATH, FEATURE_IMPORTANCE_PATH]
    missing = [p for p in required if not p.exists()]
    if missing:
        st.error("Artifacts are missing. Run: `python script/wattsmain.py` first.")
        st.stop()

    model = load_model()
    metrics = load_metrics()
    pred_df = load_predictions()
    raw_df = load_raw()
    metadata = load_metadata()
    importance_df = load_feature_importance()
    baselines = load_baselines(raw_df)

    min_dt = pd.Timestamp(metadata["datetime_min"])
    max_dt = pd.Timestamp(metadata["datetime_max"])

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("MAE", f"{metrics['mae']:.2f}")
    col2.metric("RMSE", f"{metrics['rmse']:.2f}")
    col3.metric("R2", f"{metrics['r2']:.4f}")
    col4.metric("MAPE", f"{metrics['mape_pct']:.2f}%")

    st.info(f"Training date range: {min_dt} to {max_dt}")

    tabs = st.tabs(["Forecast", "Optimizer", "Analytics", "Batch Predict"])

    with tabs[0]:
        zones = sorted(pred_df["zone"].unique().tolist())
        zone_labels = [display_zone(z) for z in zones]
        zone_label = st.selectbox("Select Zone", zone_labels, index=0)
        zone = zone_label.split(" - ", 1)[0]

        zone_pred = pred_df[pred_df["zone"] == zone].sort_values("datetime").tail(24 * 30)
        fig = px.line(
            zone_pred.melt(
                id_vars=["datetime"],
                value_vars=["load_mw", "predicted_load_mw"],
                var_name="series",
                value_name="mw",
            ),
            x="datetime",
            y="mw",
            color="series",
            title=f"Actual vs Predicted (Last 30 days) - {zone}",
        )
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Interactive Forecast")
        user_dt = st.datetime_input("Datetime", value=max_dt.to_pydatetime())
        ts = pd.Timestamp(user_dt)
        feature_df = make_features(zone=zone, dt=ts)

        if st.button("Predict Load"):
            pred_value, low, high = predict_with_uncertainty(model, feature_df)
            status = "in_range" if (min_dt <= ts <= max_dt) else "out_of_range"
            level = classify_demand(float(pred_value[0]), zone, baselines)
            if status == "out_of_range":
                st.warning("Selected datetime is outside training range. Forecast confidence may be lower.")
            st.success(
                f"Predicted load: {pred_value[0]:,.2f} MW "
                f"(95% range: {low[0]:,.2f} to {high[0]:,.2f} MW) | {status} | demand: {level}"
            )

    with tabs[1]:
        st.subheader("Daily Load Optimizer")
        st.write("Find the best low-load hours to schedule heavy usage.")
        zones = sorted(pred_df["zone"].unique().tolist())
        zone_labels = [display_zone(z) for z in zones]
        opt_label = st.selectbox("Optimizer Zone", zone_labels, index=0)
        opt_zone = opt_label.split(" - ", 1)[0]
        opt_date = st.date_input("Optimizer Date", value=max_dt.date())
        if st.button("Suggest Best Hours"):
            opt_df = optimize_daily_hours(model, opt_zone, opt_date)
            opt_df["demand_level"] = opt_df["predicted_load_mw"].apply(lambda v: classify_demand(float(v), opt_zone, baselines))
            best = opt_df.head(3).copy()
            st.success("Top 3 low-load hours:")
            st.dataframe(
                best[["datetime", "predicted_load_mw", "lower_95_mw", "upper_95_mw", "demand_level"]],
                use_container_width=True,
            )
            fig_opt = px.line(
                opt_df,
                x="datetime",
                y="predicted_load_mw",
                title=f"24-hour forecast profile - {opt_zone}",
            )
            st.plotly_chart(fig_opt, use_container_width=True)

    with tabs[2]:
        st.subheader("Feature Importance")
        top_imp = importance_df.head(15).copy()
        fig_imp = px.bar(top_imp[::-1], x="importance", y="feature", orientation="h", title="Top 15 Features")
        st.plotly_chart(fig_imp, use_container_width=True)

        st.subheader("Residual Distribution")
        fig_res = px.histogram(pred_df, x="residual_mw", nbins=60, title="Residuals: Actual - Predicted")
        st.plotly_chart(fig_res, use_container_width=True)

        st.subheader("Generated Project Plots")
        plot_files = [
            "overall_trend.png",
            "hourly_profile.png",
            "day_hour_heatmap.png",
            "monthly_seasonality_top5.png",
            "actual_vs_predicted.png",
            "residual_distribution.png",
            "feature_importance.png",
        ]
        for name in plot_files:
            path = PLOTS_DIR / name
            if path.exists():
                st.image(str(path), caption=name, use_container_width=True)

    with tabs[3]:
        st.subheader("Batch Prediction")
        st.write("Upload CSV with columns: `zone`, `datetime`")
        st.write("`zone` can be code (NI), full name (Northern Illinois), or label form (NI - Northern Illinois).")
        file = st.file_uploader("Upload CSV", type=["csv"])
        if file is not None:
            uploaded = pd.read_csv(file)
            zones = sorted(metadata["zones"])
            zone_map: dict[str, str] = {}
            for z in zones:
                label = ZONE_LABELS.get(z, z)
                zone_map[z.lower()] = z
                zone_map[label.lower()] = z
                zone_map[f"{z} - {label}".lower()] = z
            try:
                batch_out = run_batch_ui_prediction(model, zone_map, uploaded, min_dt, max_dt)
                batch_out["demand_level"] = batch_out.apply(
                    lambda r: classify_demand(float(r["predicted_load_mw"]), str(r["zone"]), baselines), axis=1
                )
                st.dataframe(batch_out.head(50), use_container_width=True)
                st.download_button(
                    label="Download Predictions CSV",
                    data=batch_out.to_csv(index=False).encode("utf-8"),
                    file_name="batch_predictions.csv",
                    mime="text/csv",
                )
            except Exception as exc:
                st.error(f"Batch prediction error: {exc}")


if __name__ == "__main__":
    main()
