
from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
)

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed" / "integrated_v2_live"
OUT_DIR = ROOT / "output" / "integrated_validation_ml"

MARKET_FILE = DATA_DIR / "integrated_market_daily.parquet"
DISTRICT_FILE = DATA_DIR / "integrated_district_daily.parquet"

MIN_OBSERVATIONS = 365
HORIZON = 5
MAX_LAG = 30
MAX_ORIGINS = 8

DEVELOPMENT_FRACTION = 0.80
VALIDATION_START_FRACTION = 0.60

OUT_DIR.mkdir(parents=True, exist_ok=True)


def rolling_mean(values, indices, window):
    cumulative = np.concatenate([[0.0], np.cumsum(values)])
    return (
        cumulative[indices] - cumulative[indices - window]
    ) / window


def make_features(history):
    x = np.asarray(history, dtype=float)

    return np.array([
        x[-1], x[-2], x[-3],
        x[-7], x[-14], x[-30],
        np.mean(x[-7:]),
        np.mean(x[-14:]),
        np.mean(x[-30:]),
    ], dtype=float)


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
        rolling_mean(values, indices, 7),
        rolling_mean(values, indices, 14),
        rolling_mean(values, indices, 30),
    ])

    y = values[indices]
    valid = np.isfinite(X).all(axis=1) & np.isfinite(y)

    return X[valid], y[valid]


def validation_origins(n):
    development_end = int(n * DEVELOPMENT_FRACTION)

    first = max(
        MIN_OBSERVATIONS,
        int(n * VALIDATION_START_FRACTION)
    )

    last = development_end - HORIZON

    if first > last:
        return []

    candidates = np.arange(first, last + 1)

    if len(candidates) <= MAX_ORIGINS:
        return candidates.tolist()

    selected = np.linspace(
        0, len(candidates) - 1, MAX_ORIGINS
    ).round().astype(int)

    return candidates[selected].tolist()


def forecast_recursive(model, history):
    history = list(np.asarray(history, dtype=float))
    predictions = []

    for _ in range(HORIZON):
        features = make_features(history).reshape(1, -1)
        prediction = max(float(model.predict(features)[0]), 0.01)
        predictions.append(prediction)
        history.append(prediction)

    return np.asarray(predictions)


def forecast_naive(history):
    return np.repeat(float(history[-1]), HORIZON)


def forecast_seasonal_naive(history):
    last_seven = np.asarray(history[-7:], dtype=float)
    return np.resize(last_seven, HORIZON)


def build_candidates():
    return {
        "LINEAR_REGRESSION": LinearRegression(),

        "RANDOM_FOREST": RandomForestRegressor(
            n_estimators=25,
            max_depth=8,
            min_samples_leaf=5,
            random_state=42,
            n_jobs=-1,
        ),

        "EXTRA_TREES": ExtraTreesRegressor(
            n_estimators=25,
            max_depth=8,
            min_samples_leaf=5,
            random_state=42,
            n_jobs=-1,
        ),

        "HIST_GRADIENT_BOOSTING": HistGradientBoostingRegressor(
            max_iter=80,
            max_leaf_nodes=15,
            l2_regularization=1.0,
            random_state=42,
        ),
    }


def load_data(path, level):
    df = pd.read_parquet(path)

    if level == "MARKET":
        target = "mandi_modal_price"
        keys = ["district", "market", "commodity"]
    else:
        target = "district_modal_price"
        keys = ["district", "commodity"]

    required = keys + ["arrival_date", target]
    missing = sorted(set(required) - set(df.columns))

    if missing:
        raise ValueError(f"{level}: missing columns {missing}")

    df = df[required].copy()

    df["arrival_date"] = pd.to_datetime(
        df["arrival_date"], errors="coerce"
    )
    df[target] = pd.to_numeric(df[target], errors="coerce")

    df = df.dropna(subset=required)
    df = df[df[target] > 0]

    if df.duplicated(keys + ["arrival_date"]).any():
        raise ValueError(f"{level}: duplicate series/date keys found")

    return df, target, keys


def run_level(level, path):
    print("\n" + "=" * 65)
    print("VALIDATION ML EVALUATION:", level)
    print("=" * 65)

    df, target, keys = load_data(path, level)

    prediction_records = []
    series_records = []

    grouped = df.groupby(keys, sort=False)
    total_series = len(grouped)

    for number, (series_id, group) in enumerate(grouped, start=1):
        group = group.sort_values("arrival_date")

        values = group[target].to_numpy(dtype=float)

        if len(values) < MIN_OBSERVATIONS:
            continue

        origins = validation_origins(len(values))

        if not origins:
            continue

        series_key = (
            series_id if isinstance(series_id, tuple)
            else (series_id,)
        )

        series_info = dict(zip(keys, series_key))
        series_name = " | ".join(str(x) for x in series_key)

        candidate_errors = {
            name: [] for name in [
                "NAIVE",
                "SEASONAL_NAIVE_7",
                "LINEAR_REGRESSION",
                "RANDOM_FOREST",
                "EXTRA_TREES",
                "HIST_GRADIENT_BOOSTING",
            ]
        }

        successful_origins = 0

        for origin_number, origin in enumerate(origins, start=1):
            history = values[:origin]
            actual = values[origin:origin + HORIZON]

            if len(actual) != HORIZON:
                continue

            X, y = make_training_matrix(history)

            if X is None or len(y) < 100:
                continue

            forecasts = {
                "NAIVE": forecast_naive(history),
                "SEASONAL_NAIVE_7": forecast_seasonal_naive(history),
            }

            candidates = build_candidates()

            for model_name, model in candidates.items():
                try:
                    model.fit(X, y)
                    forecasts[model_name] = forecast_recursive(
                        model, history
                    )
                except Exception as exc:
                    print(
                        f"Warning: {model_name} failed for "
                        f"{series_name}: {exc}"
                    )

            # Compare only models that produced all five predictions.
            valid_models = {
                name: pred
                for name, pred in forecasts.items()
                if len(pred) == HORIZON
                and np.isfinite(pred).all()
            }

            if "NAIVE" not in valid_models:
                continue

            successful_origins += 1

            for model_name, predictions in valid_models.items():
                errors = np.abs(actual - predictions)
                candidate_errors[model_name].extend(errors.tolist())

                for step in range(HORIZON):
                    prediction_records.append({
                        "level": level,
                        **series_info,
                        "series_id": series_name,
                        "origin_number": origin_number,
                        "origin_index": int(origin),
                        "forecast_step": step + 1,
                        "actual_price": float(actual[step]),
                        "predicted_price": float(predictions[step]),
                        "absolute_error": float(errors[step]),
                        "model": model_name,
                    })

        for model_name, errors in candidate_errors.items():
            if errors:
                series_records.append({
                    "level": level,
                    **series_info,
                    "series_id": series_name,
                    "successful_origins": successful_origins,
                    "model": model_name,
                    "n_predictions": len(errors),
                    "series_mae": float(np.mean(errors)),
                })

        if number % 50 == 0:
            print(
                f"Processed {number}/{total_series} series | "
                f"prediction rows: {len(prediction_records)}"
            )

    predictions_df = pd.DataFrame(prediction_records)
    series_df = pd.DataFrame(series_records)

    return predictions_df, series_df


def create_summary(predictions):
    if predictions.empty:
        return pd.DataFrame()

    rows = []

    for (level, commodity, model), group in predictions.groupby(
        ["level", "commodity", "model"]
    ):
        errors = group["actual_price"] - group["predicted_price"]
        absolute_errors = errors.abs()

        mape = (
            absolute_errors / group["actual_price"].abs()
        ).mean() * 100

        rows.append({
            "level": level,
            "commodity": commodity,
            "model": model,
            "n_predictions": len(group),
            "MAE": absolute_errors.mean(),
            "RMSE": np.sqrt(np.mean(errors ** 2)),
            "MAPE_pct": mape,
        })

    return pd.DataFrame(rows).sort_values(
        ["level", "commodity", "MAE"]
    )


def create_win_rates(series_metrics):
    if series_metrics.empty:
        return pd.DataFrame()

    pivot = series_metrics.pivot_table(
        index=["level", "series_id"],
        columns="model",
        values="series_mae",
        aggfunc="first",
    )

    if "NAIVE" not in pivot.columns:
        return pd.DataFrame()

    rows = []

    for model in pivot.columns:
        if model == "NAIVE":
            continue

        matched = pivot[[model, "NAIVE"]].dropna()

        if matched.empty:
            continue

        differences = matched[model] - matched["NAIVE"]

        rows.append({
            "model": model,
            "series_compared": len(matched),
            "wins_vs_naive": int((differences < 0).sum()),
            "ties_vs_naive": int(np.isclose(differences, 0).sum()),
            "losses_vs_naive": int((differences > 0).sum()),
            "win_rate_pct": float((differences < 0).mean() * 100),
        })

    return pd.DataFrame(rows)


def main():
    market_predictions, market_series = run_level(
        "MARKET", MARKET_FILE
    )

    district_predictions, district_series = run_level(
        "DISTRICT", DISTRICT_FILE
    )

    predictions = pd.concat(
        [market_predictions, district_predictions],
        ignore_index=True
    )

    series_metrics = pd.concat(
        [market_series, district_series],
        ignore_index=True
    )

    summary = create_summary(predictions)
    wins = create_win_rates(series_metrics)

    predictions.to_csv(
        OUT_DIR / "validation_ml_predictions.csv",
        index=False
    )

    series_metrics.to_csv(
        OUT_DIR / "validation_ml_series_metrics.csv",
        index=False
    )

    summary.to_csv(
        OUT_DIR / "validation_ml_summary.csv",
        index=False
    )

    wins.to_csv(
        OUT_DIR / "validation_ml_win_rates.csv",
        index=False
    )

    metadata = {
        "source": "integrated_v2_live",
        "latest_market_date": str(
            pd.read_parquet(MARKET_FILE)["arrival_date"].max()
        ),
        "latest_district_date": str(
            pd.read_parquet(DISTRICT_FILE)["arrival_date"].max()
        ),
        "development_fraction": DEVELOPMENT_FRACTION,
        "validation_window": "60%-80% of each series",
        "final_test_window": "last 20% reserved and not evaluated",
        "horizon": HORIZON,
        "max_validation_origins": MAX_ORIGINS,
        "features": [
            "lag_1", "lag_2", "lag_3",
            "lag_7", "lag_14", "lag_30",
            "rolling_mean_7", "rolling_mean_14",
            "rolling_mean_30",
        ],
        "tree_model_settings": {
            "random_forest": "25 trees, max depth 8, min leaf 5",
            "extra_trees": "25 trees, max depth 8, min leaf 5",
            "hist_gradient_boosting": "80 iterations, 15 max leaf nodes",
        },
        "production_files_modified": False,
    }

    with open(
        OUT_DIR / "validation_ml_metadata.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(metadata, file, indent=4, default=str)

    print("\n" + "=" * 65)
    print("VALIDATION EVALUATION COMPLETE")
    print("=" * 65)

    print("\nMODEL SUMMARY:")
    print(summary.round(3).to_string(index=False))

    print("\nSERIES WIN RATES VS NAIVE:")
    print(wins.round(2).to_string(index=False))

    print("\nOutput folder:", OUT_DIR)
    print("Prediction rows:", len(predictions))
    print("Series metric rows:", len(series_metrics))


if __name__ == "__main__":
    main()
