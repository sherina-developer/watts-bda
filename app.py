from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request, send_from_directory


ROOT_DIR = Path(__file__).resolve().parent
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
    token = str(zone_input).strip()
    if token.isdigit():
        idx = int(token) - 1
        if 0 <= idx < len(zones):
            return zones[idx]
    return build_zone_lookup(zones).get(token.lower())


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


def build_features(zone: str, dt: pd.Timestamp) -> pd.DataFrame:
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


def ensure_artifacts() -> None:
    required = [MODEL_PATH, METRICS_PATH, METADATA_PATH]
    missing = [p for p in required if not p.exists()]
    if missing:
        names = ", ".join(str(x.name) for x in missing)
        raise FileNotFoundError(
            f"Missing artifacts: {names}. Run `python script/wattsmain.py --retrain --no-interactive` first."
        )


def load_context() -> dict:
    ensure_artifacts()
    model = joblib.load(MODEL_PATH)
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))

    baselines = {}
    if BASELINES_PATH.exists():
        baselines = json.loads(BASELINES_PATH.read_text(encoding="utf-8"))
    else:
        fallback_path = ARTIFACTS_DIR / "all_zones_clean.csv"
        if fallback_path.exists():
            fallback_df = pd.read_csv(fallback_path)
            for zone, grp in fallback_df.groupby("zone"):
                q = grp["load_mw"].quantile([0.25, 0.5, 0.75, 0.9]).to_dict()
                baselines[zone] = {
                    "p25": float(q.get(0.25, np.nan)),
                    "p50": float(q.get(0.5, np.nan)),
                    "p75": float(q.get(0.75, np.nan)),
                    "p90": float(q.get(0.9, np.nan)),
                }

    zones = sorted(metadata["zones"])
    min_dt = pd.Timestamp(metadata["datetime_min"])
    max_dt = pd.Timestamp(metadata["datetime_max"])
    return {
        "model": model,
        "metrics": metrics,
        "zones": zones,
        "baselines": baselines,
        "min_dt": min_dt,
        "max_dt": max_dt,
    }


app = Flask(__name__, template_folder="web/templates", static_folder="web/static")
CTX = load_context()


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/meta")
def meta():
    return jsonify(
        {
            "metrics": CTX["metrics"],
            "zones": [{"code": z, "label": display_zone(z)} for z in CTX["zones"]],
            "datetime_min": str(CTX["min_dt"]),
            "datetime_max": str(CTX["max_dt"]),
        }
    )


@app.post("/api/predict")
def predict():
    payload = request.get_json(silent=True) or {}
    zone = normalize_zone_input(payload.get("zone", ""), CTX["zones"])
    if zone is None:
        return jsonify({"error": "Invalid zone"}), 400

    try:
        dt = pd.to_datetime(payload.get("datetime"))
    except Exception:
        return jsonify({"error": "Invalid datetime format"}), 400

    features = build_features(zone, dt)
    pred, low, high = predict_with_uncertainty(CTX["model"], features)
    status = "in_range" if (CTX["min_dt"] <= dt <= CTX["max_dt"]) else "out_of_range"
    level = classify_demand(float(pred[0]), zone, CTX["baselines"])

    return jsonify(
        {
            "zone": zone,
            "zone_label": display_zone(zone),
            "datetime": str(dt),
            "predicted_load_mw": float(pred[0]),
            "lower_95_mw": float(low[0]),
            "upper_95_mw": float(high[0]),
            "range_status": status,
            "demand_level": level,
        }
    )


@app.post("/api/optimize")
def optimize():
    payload = request.get_json(silent=True) or {}
    zone = normalize_zone_input(payload.get("zone", ""), CTX["zones"])
    if zone is None:
        return jsonify({"error": "Invalid zone"}), 400
    try:
        day = pd.to_datetime(payload.get("date")).normalize()
    except Exception:
        return jsonify({"error": "Invalid date format"}), 400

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
    pred, low, high = predict_with_uncertainty(
        CTX["model"], daily_df[["zone", "hour", "dayofweek", "month", "year", "is_weekend"]]
    )
    daily_df["predicted_load_mw"] = pred
    daily_df["lower_95_mw"] = low
    daily_df["upper_95_mw"] = high
    daily_df["demand_level"] = daily_df["predicted_load_mw"].apply(
        lambda x: classify_demand(float(x), zone, CTX["baselines"])
    )
    best = daily_df.sort_values("predicted_load_mw").head(3)

    return jsonify(
        {
            "zone": zone,
            "zone_label": display_zone(zone),
            "date": str(day.date()),
            "best_hours": [
                {
                    "datetime": str(r.datetime),
                    "predicted_load_mw": float(r.predicted_load_mw),
                    "lower_95_mw": float(r.lower_95_mw),
                    "upper_95_mw": float(r.upper_95_mw),
                    "demand_level": r.demand_level,
                }
                for r in best.itertuples()
            ],
        }
    )


@app.get("/plots/<path:filename>")
def plots(filename: str):
    return send_from_directory(PLOTS_DIR, filename)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=True)
