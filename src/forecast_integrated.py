from pathlib import Path
from datetime import datetime
import argparse
import json

import joblib
import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed" / "integrated_v2_live"

MODEL_DIR = (
    ROOT / "output" / "integrated_model_training" / "models"
)

OUTPUT_DIR = ROOT / "output" / "production_forecasts"

MARKET_FILE = DATA_DIR / "integrated_market_daily.parquet"
DISTRICT_FILE = DATA_DIR / "integrated_district_daily.parquet"

MARKET_MODEL_FILE = MODEL_DIR / "market_linear_models.joblib"
DISTRICT_MODEL_FILE = MODEL_DIR / "district_linear_models.joblib"

HORIZON = 5
MAX_LAG = 30
MIN_OBSERVATIONS = 30
FRESHNESS_DAYS = 30

FEATURE_NAMES = [
    "lag_1", "lag_2", "lag_3",
    "lag_7", "lag_14", "lag_30",
    "mean_7", "mean_14", "mean_30",
]

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# FEATURE ENGINEERING
# Must match train_integrated_models.py exactly
# ============================================================

def make_features(history):
    x = np.asarray(history, dtype=float)

    if len(x) < MAX_LAG:
        raise ValueError("At least 30 observations are required.")

    return np.array([
        x[-1],
        x[-2],
        x[-3],
        x[-7],
        x[-14],
        x[-30],
        np.mean(x[-7:]),
        np.mean(x[-14:]),
        np.mean(x[-30:]),
    ], dtype=float)


def rolling_mean_features(values, indices, window):
    cumulative = np.concatenate([
        [0.0],
        np.cumsum(values, dtype=float)
    ])

    totals = (
        cumulative[indices]
        - cumulative[indices - window]
    )

    return totals / window


def make_training_matrix(values):
    values = np.asarray(values, dtype=float)

    if len(values) <= MAX_LAG:
        return None, None

    indices = np.arange(MAX_LAG, len(values))

    X = np.column_stack([
        values[indices - 1],
        values[indices - 2],
        values[indices - 3],
        values[indices - 7],
        values[indices - 14],
        values[indices - 30],
        rolling_mean_features(values, indices, 7),
        rolling_mean_features(values, indices, 14),
        rolling_mean_features(values, indices, 30),
    ])

    y = values[indices]

    valid = np.isfinite(X).all(axis=1) & np.isfinite(y)

    return X[valid], y[valid]


# ============================================================
# FORECASTING
# ============================================================

def forecast_linear(model, history):
    history = list(np.asarray(history, dtype=float))
    predictions = []

    for _ in range(HORIZON):
        features = make_features(history).reshape(1, -1)

        prediction = float(model.predict(features)[0])
        prediction = max(prediction, 0.01)

        predictions.append(prediction)
        history.append(prediction)

    return predictions


def forecast_naive(history):
    last_value = float(history[-1])
    return [last_value] * HORIZON


# ============================================================
# DATA LOADING
# ============================================================

def load_data(level):
    if level == "MARKET":
        path = MARKET_FILE
        target = "mandi_modal_price"
        keys = ["district", "market", "commodity"]
        required = ["arrival_date"] + keys + [target]

    else:
        path = DISTRICT_FILE
        target = "district_modal_price"
        keys = ["district", "commodity"]
        required = ["arrival_date"] + keys + [target]

    if not path.exists():
        raise FileNotFoundError(f"Missing data file: {path}")

    df = pd.read_parquet(path)

    missing = sorted(set(required) - set(df.columns))

    if missing:
        raise ValueError(f"{level}: missing columns {missing}")

    df = df[required].copy()

    df["arrival_date"] = pd.to_datetime(
        df["arrival_date"], errors="coerce"
    )

    df[target] = pd.to_numeric(
        df[target], errors="coerce"
    )

    df = df.dropna(subset=required)
    df = df[df[target] > 0].copy()

    if df.duplicated(keys + ["arrival_date"]).any():
        raise ValueError(
            f"{level}: duplicate series/date keys detected."
        )

    df = df.sort_values(keys + ["arrival_date"])

    for col in keys:
        df[col] = df[col].astype(str).str.strip()

    return df, target, keys


# ============================================================
# MODEL LOADING
# ============================================================

def load_model_artifact(level):
    path = (
        MARKET_MODEL_FILE
        if level == "MARKET"
        else DISTRICT_MODEL_FILE
    )

    if not path.exists():
        raise FileNotFoundError(f"Missing model artifact: {path}")

    artifact = joblib.load(path)

    if artifact.get("level") != level:
        raise ValueError(f"Incorrect model artifact for {level}.")

    if artifact.get("feature_names") != FEATURE_NAMES:
        raise ValueError(
            f"{level}: model feature definitions do not match."
        )

    if artifact.get("max_lag") != MAX_LAG:
        raise ValueError(f"{level}: unexpected maximum lag.")

    return artifact


# ============================================================
# FORECAST ONE SERIES
# ============================================================

def forecast_one_series(
    level,
    series_id,
    group,
    target,
    model_registry,
    latest_dataset_date,
):
    group = group.sort_values("arrival_date")

    values = group[target].to_numpy(dtype=float)
    dates = group["arrival_date"]

    if len(values) < MIN_OBSERVATIONS:
        return None

    if not np.isfinite(values).all() or (values <= 0).any():
        return None

    series_key = tuple(str(x) for x in series_id)

    if len(series_key) == 1:
        series_key = (series_key[0],)

    stored = model_registry.get(series_key)

    model_type = "NAIVE_FALLBACK"
    model = None
    model_refreshed = False

    if stored is not None:
        model = stored["model"]

        stored_date = pd.to_datetime(
            stored["last_observation_date"]
        ).date()

        current_date = pd.Timestamp(dates.iloc[-1]).date()

        stored_n = int(stored["n_observations"])

        # Refresh the model if integrated data has changed.
        if (
            stored_date != current_date
            or stored_n != len(values)
        ):
            from sklearn.linear_model import LinearRegression

            X, y = make_training_matrix(values)

            if X is not None and len(y) >= 100:
                refreshed_model = LinearRegression()
                refreshed_model.fit(X, y)

                model = refreshed_model
                model_refreshed = True

        if model is not None:
            model_type = "LINEAR_REGRESSION"

    if model_type == "LINEAR_REGRESSION":
        predictions = forecast_linear(model, values)
    else:
        predictions = forecast_naive(values)

    last_date = pd.Timestamp(dates.iloc[-1])
    age_days = (latest_dataset_date - last_date).days

    freshness = (
        "CURRENT"
        if age_days <= FRESHNESS_DAYS
        else "STALE"
    )

    records = []

    for step, prediction in enumerate(predictions, start=1):
        record = {
            "level": level,
            "forecast_step": step,
            "forecast_label": f"Next reporting observation +{step}",
            "commodity": series_key[-1],
            "last_observation_date": last_date.date().isoformat(),
            "last_actual_price": float(values[-1]),
            "forecast_price_inr_per_quintal": float(prediction),
            "model_used": model_type,
            "model_refreshed": model_refreshed,
            "observations_available": int(len(values)),
            "days_since_last_observation": int(age_days),
            "freshness_status": freshness,
        }

        if level == "MARKET":
            record["district"] = series_key[0]
            record["market"] = series_key[1]
        else:
            record["district"] = series_key[0]
            record["market"] = None

        records.append(record)

    return records


# ============================================================
# RUN ONE LEVEL
# ============================================================

def run_level(level, commodity=None, district=None, market=None):
    print("\n" + "=" * 70)
    print(f"PRODUCTION FORECAST: {level}")
    print("=" * 70)

    df, target, keys = load_data(level)
    artifact = load_model_artifact(level)

    model_registry = artifact["models"]

    latest_dataset_date = df["arrival_date"].max()

    if commodity:
        df = df[
            df["commodity"].str.upper() == commodity.upper()
        ]

    if district:
        df = df[
            df["district"].str.casefold() == district.casefold()
        ]

    if market and level == "MARKET":
        df = df[
            df["market"].str.casefold() == market.casefold()
        ]

    if df.empty:
        print("No matching series found.")
        return []

    print("Latest dataset date:", latest_dataset_date.date())
    print("Matching observations:", len(df))
    print("Model registry entries:", len(model_registry))

    results = []

    for series_id, group in df.groupby(keys, sort=False):
        rows = forecast_one_series(
            level,
            series_id,
            group,
            target,
            model_registry,
            latest_dataset_date,
        )

        if rows:
            results.extend(rows)

    print("Series forecasted:", len(results) // HORIZON)
    print(
        "LR forecasts:",
        sum(
            1 for r in results
            if r["model_used"] == "LINEAR_REGRESSION"
        ) // HORIZON
    )
    print(
        "Naive fallback series:",
        sum(
            1 for r in results
            if r["model_used"] == "NAIVE_FALLBACK"
        ) // HORIZON
    )

    return results


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Integrated Maharashtra mandi price forecasts."
    )

    parser.add_argument(
        "--level",
        choices=["MARKET", "DISTRICT", "ALL"],
        default="ALL",
    )

    parser.add_argument("--commodity")
    parser.add_argument("--district")
    parser.add_argument("--market")

    args = parser.parse_args()

    if args.market and args.level == "DISTRICT":
        parser.error("--market cannot be used with DISTRICT level.")

    run_timestamp = datetime.now().isoformat(timespec="seconds")

    all_results = []

    levels = (
        ["MARKET", "DISTRICT"]
        if args.level == "ALL"
        else [args.level]
    )

    for level in levels:
        results = run_level(
            level,
            commodity=args.commodity,
            district=args.district,
            market=args.market,
        )

        all_results.extend(results)

    if not all_results:
        print("\nNo forecasts generated.")
        return

    forecast_df = pd.DataFrame(all_results)

    forecast_path = OUTPUT_DIR / "integrated_forecasts.csv"

    forecast_df.to_csv(forecast_path, index=False)

    summary = {
        "run_timestamp": run_timestamp,
        "source": "integrated_v2_live",
        "latest_data_date": str(
            max(
                pd.to_datetime(
                    forecast_df["last_observation_date"]
                )
            ).date()
        ),
        "horizon_reporting_observations": HORIZON,
        "feature_names": FEATURE_NAMES,
        "forecast_rows": len(forecast_df),
        "series_forecasted": len(forecast_df) // HORIZON,
        "linear_regression_rows": int(
            (forecast_df["model_used"] == "LINEAR_REGRESSION").sum()
        ),
        "naive_fallback_rows": int(
            (forecast_df["model_used"] == "NAIVE_FALLBACK").sum()
        ),
        "stale_rows": int(
            (forecast_df["freshness_status"] == "STALE").sum()
        ),
        "output_file": str(forecast_path),
    }

    summary_path = OUTPUT_DIR / "forecast_run_metadata.json"

    with open(summary_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("\n" + "=" * 70)
    print("PRODUCTION FORECAST COMPLETE")
    print("=" * 70)

    print(forecast_df.head(15).to_string(index=False))

    print("\nForecast file:", forecast_path)
    print("Metadata file:", summary_path)


if __name__ == "__main__":
    main()
