from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

warnings.filterwarnings("ignore")

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed" / "integrated_v2_live"
OUTPUT_DIR = ROOT / "output" / "integrated_model_training"
MODEL_DIR = OUTPUT_DIR / "models"
METRIC_DIR = OUTPUT_DIR / "metrics"

MARKET_FILE = DATA_DIR / "integrated_market_daily.parquet"
DISTRICT_FILE = DATA_DIR / "integrated_district_daily.parquet"

MIN_OBSERVATIONS = 365
HORIZON = 5
MAX_BACKTEST_ORIGINS = 12
TEST_FRACTION = 0.20
MAX_LAG = 30

RANDOM_SEED = 42

MODEL_DIR.mkdir(parents=True, exist_ok=True)
METRIC_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# FEATURE ENGINEERING
# ============================================================

def make_features(history):
    """
    Features for the next reporting observation.
    All lags are reporting observations, not calendar days.
    """
    x = np.asarray(history, dtype=float)

    if len(x) < MAX_LAG:
        raise ValueError("Insufficient history for lag features.")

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


FEATURE_NAMES = [
    "lag_1",
    "lag_2",
    "lag_3",
    "lag_7",
    "lag_14",
    "lag_30",
    "mean_7",
    "mean_14",
    "mean_30",
]


def make_training_matrix(values):
    """
    Build supervised training rows.
    Target at position t uses only observations before t.
    """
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


# ============================================================
# FORECASTING
# ============================================================

def recursive_linear_forecast(model, history, horizon=HORIZON):
    history = list(np.asarray(history, dtype=float))
    predictions = []

    for _ in range(horizon):
        features = make_features(history).reshape(1, -1)
        prediction = float(model.predict(features)[0])

        # Prices must remain positive.
        prediction = max(prediction, 0.01)

        predictions.append(prediction)
        history.append(prediction)

    return np.asarray(predictions, dtype=float)


def naive_forecast(history, horizon=HORIZON):
    last_value = float(history[-1])
    return np.repeat(last_value, horizon)


def seasonal_naive_forecast(history, horizon=HORIZON):
    """
    Seasonal naive with lag 7 reporting observations.
    Forecast recursively using the corresponding previous
    observation from seven reporting observations earlier.
    """
    history = list(np.asarray(history, dtype=float))
    predictions = []

    for _ in range(horizon):
        prediction = float(history[-7])
        predictions.append(prediction)
        history.append(prediction)

    return np.asarray(predictions, dtype=float)


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    valid = (
        np.isfinite(actual)
        & np.isfinite(predicted)
        & (actual > 0)
    )

    actual = actual[valid]
    predicted = predicted[valid]

    if len(actual) == 0:
        return {
            "n_predictions": 0,
            "mae": np.nan,
            "rmse": np.nan,
            "mape": np.nan,
        }

    errors = actual - predicted

    return {
        "n_predictions": int(len(actual)),
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(errors ** 2))),
        "mape": float(
            np.mean(np.abs(errors) / actual) * 100
        ),
    }


# ============================================================
# BACKTEST
# ============================================================

def select_origins(n):
    """
    Select up to 12 evenly spaced origins in the final 20%.
    Every origin has at least 365 prior observations and
    five subsequent actual observations.
    """
    first_origin = max(
        MIN_OBSERVATIONS,
        int(np.floor(n * (1 - TEST_FRACTION)))
    )

    last_origin = n - HORIZON

    if first_origin > last_origin:
        return np.array([], dtype=int)

    candidates = np.arange(first_origin, last_origin + 1)

    if len(candidates) <= MAX_BACKTEST_ORIGINS:
        return candidates

    selected = np.linspace(
        0,
        len(candidates) - 1,
        MAX_BACKTEST_ORIGINS
    ).round().astype(int)

    return candidates[np.unique(selected)]


def backtest_series(values):
    values = np.asarray(values, dtype=float)

    origins = select_origins(len(values))

    predictions = {
        "NAIVE": [],
        "SEASONAL_NAIVE_7": [],
        "LINEAR_REGRESSION": [],
    }

    actual_values = []

    for origin in origins:
        history = values[:origin]
        actual = values[origin:origin + HORIZON]

        X_train, y_train = make_training_matrix(history)

        if X_train is None or len(y_train) < 100:
            continue

        model = LinearRegression()
        model.fit(X_train, y_train)

        predictions["NAIVE"].append(
            naive_forecast(history)
        )

        predictions["SEASONAL_NAIVE_7"].append(
            seasonal_naive_forecast(history)
        )

        predictions["LINEAR_REGRESSION"].append(
            recursive_linear_forecast(model, history)
        )

        actual_values.append(actual)

    if not actual_values:
        return [], 0

    actual_values = np.vstack(actual_values)
    metric_rows = []

    for model_name, model_predictions in predictions.items():
        predicted_values = np.vstack(model_predictions)

        for step in range(HORIZON):
            metrics = calculate_metrics(
                actual_values[:, step],
                predicted_values[:, step]
            )

            metric_rows.append({
                "model": model_name,
                "forecast_step": step + 1,
                **metrics,
            })

    return metric_rows, len(actual_values)


# ============================================================
# DATA PREPARATION
# ============================================================

def load_and_validate(path, level):
    if not path.exists():
        raise FileNotFoundError(f"Missing input file: {path}")

    df = pd.read_parquet(path)

    if level == "MARKET":
        required = [
            "arrival_date",
            "district",
            "market",
            "commodity",
            "mandi_modal_price",
        ]
        target = "mandi_modal_price"
        keys = ["district", "market", "commodity"]

    else:
        required = [
            "arrival_date",
            "district",
            "commodity",
            "district_modal_price",
        ]
        target = "district_modal_price"
        keys = ["district", "commodity"]

    missing = sorted(set(required) - set(df.columns))

    if missing:
        raise ValueError(
            f"{level}: missing required columns: {missing}"
        )

    df = df[required].copy()

    df["arrival_date"] = pd.to_datetime(
        df["arrival_date"],
        errors="coerce"
    )

    df[target] = pd.to_numeric(
        df[target],
        errors="coerce"
    )

    df = df.dropna(
        subset=["arrival_date", target] + keys
    )

    df = df[df[target] > 0].copy()

    duplicate_keys = ["arrival_date"] + keys

    if df.duplicated(duplicate_keys).any():
        raise ValueError(
            f"{level}: duplicate series/date keys detected. "
            "Resolve duplicates before training."
        )

    df = df.sort_values(
        keys + ["arrival_date"]
    ).reset_index(drop=True)

    return df, target, keys


# ============================================================
# TRAIN + EVALUATE ONE LEVEL
# ============================================================

def train_level(level, path):
    print("\n" + "=" * 70)
    print(f"STARTING {level} MODELLING")
    print("=" * 70)

    df, target, series_keys = load_and_validate(path, level)

    print("Input rows:", len(df))
    print("Target:", target)
    print("Series:", df.groupby(series_keys).ngroups)

    model_registry = {}
    metric_records = []
    series_records = []

    grouped = df.groupby(
        series_keys,
        sort=False,
        dropna=False
    )

    for number, (series_id, group) in enumerate(grouped, start=1):

        group = group.sort_values("arrival_date")

        values = group[target].to_numpy(dtype=float)
        dates = group["arrival_date"].to_numpy()

        series_id = (
            series_id if isinstance(series_id, tuple)
            else (series_id,)
        )

        series_key = tuple(str(x) for x in series_id)

        n_obs = len(values)

        if n_obs < MIN_OBSERVATIONS:
            continue

        # Backtest on the final portion of observations.
        rows, n_origins = backtest_series(values)

        for row in rows:
            metric_records.append({
                "level": level,
                **dict(zip(series_keys, series_key)),
                "n_observations": n_obs,
                "backtest_origins": n_origins,
                **row,
            })

        # Final model fitted using all available observations.
        X_full, y_full = make_training_matrix(values)

        if X_full is None or len(y_full) < 100:
            continue

        final_model = LinearRegression()
        final_model.fit(X_full, y_full)

        model_registry[series_key] = {
            "model": final_model,
            "last_observations": values[-MAX_LAG:].tolist(),
            "last_observation_date": str(
                pd.Timestamp(dates[-1]).date()
            ),
            "n_observations": int(n_obs),
            "target": target,
            "feature_names": FEATURE_NAMES,
        }

        series_records.append({
            "level": level,
            **dict(zip(series_keys, series_key)),
            "n_observations": n_obs,
            "first_observation": str(
                pd.Timestamp(dates[0]).date()
            ),
            "last_observation": str(
                pd.Timestamp(dates[-1]).date()
            ),
            "backtest_origins": n_origins,
            "model_trained": True,
        })

        if number % 100 == 0:
            print(
                f"Processed {number} series | "
                f"trained models: {len(model_registry)}"
            )

    # Save model registry.
    model_path = MODEL_DIR / f"{level.lower()}_linear_models.joblib"

    joblib.dump({
        "level": level,
        "target": target,
        "horizon": HORIZON,
        "max_lag": MAX_LAG,
        "min_observations": MIN_OBSERVATIONS,
        "feature_names": FEATURE_NAMES,
        "models": model_registry,
    }, model_path)

    # Save detailed metrics.
    metrics_df = pd.DataFrame(metric_records)

    metrics_path = (
        METRIC_DIR / f"{level.lower()}_backtest_metrics.csv"
    )

    metrics_df.to_csv(metrics_path, index=False)

    # Save series-level training inventory.
    inventory_df = pd.DataFrame(series_records)

    inventory_path = (
        OUTPUT_DIR / f"{level.lower()}_model_inventory.csv"
    )

    inventory_df.to_csv(inventory_path, index=False)

    print("\nCompleted:", level)
    print("Models trained:", len(model_registry))
    print("Backtest metric rows:", len(metrics_df))
    print("Model file:", model_path)
    print("Metrics file:", metrics_path)
    print("Inventory file:", inventory_path)

    return metrics_df, model_registry


# ============================================================
# MAIN
# ============================================================

def main():
    all_metrics = []

    market_metrics, market_models = train_level(
        "MARKET",
        MARKET_FILE
    )

    district_metrics, district_models = train_level(
        "DISTRICT",
        DISTRICT_FILE
    )

    if not market_metrics.empty:
        all_metrics.append(market_metrics)

    if not district_metrics.empty:
        all_metrics.append(district_metrics)

    if all_metrics:
        combined = pd.concat(
            all_metrics,
            ignore_index=True
        )

        combined.to_csv(
            METRIC_DIR / "all_backtest_metrics.csv",
            index=False
        )

        summary = (
            combined.groupby(
                ["level", "model", "forecast_step"],
                as_index=False
            )
            .agg(
                series_count=("mae", "count"),
                total_predictions=("n_predictions", "sum"),
                mean_mae=("mae", "mean"),
                median_mae=("mae", "median"),
                mean_rmse=("rmse", "mean"),
                mean_mape=("mape", "mean"),
                median_mape=("mape", "median"),
            )
        )

        summary.to_csv(
            METRIC_DIR / "model_comparison_summary.csv",
            index=False
        )

        print("\n" + "=" * 70)
        print("MODEL COMPARISON SUMMARY")
        print("=" * 70)
        print(summary.to_string(index=False))

    run_metadata = {
        "data_source": "integrated_v2_live",
        "data_end_date": "2026-12-01",
        "forecast_horizon_reporting_observations": HORIZON,
        "minimum_series_observations": MIN_OBSERVATIONS,
        "backtest_origins_per_series_max": MAX_BACKTEST_ORIGINS,
        "backtest_test_fraction": TEST_FRACTION,
        "validation": "Expanding window with refitting at every origin",
        "models": [
            "NAIVE",
            "SEASONAL_NAIVE_7",
            "LINEAR_REGRESSION",
        ],
        "market_models_trained": len(market_models),
        "district_models_trained": len(district_models),
    }

    with open(
        OUTPUT_DIR / "training_metadata.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(run_metadata, file, indent=4)

    print("\nTRAINING PIPELINE COMPLETE.")
    print("Output folder:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
