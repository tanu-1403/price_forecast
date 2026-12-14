
"""
MAHARASHTRA MARKET
Matched ML Candidate Evaluation

Models:
1. Linear Regression
2. Naive
3. Seasonal Naive 7
4. Random Forest
5. Extra Trees
6. HistGradientBoosting
7. Validation Selected Model

Forecast horizon: 5 reporting observations.

This is an experimental evaluator only.
It does not modify production models or forecasts.
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
)

warnings.filterwarnings("ignore")

# ---------------------------------------------------------
# PATHS AND CONFIGURATION
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed" / "integrated_v2_live"

SELECTION_DIR = ROOT / "output" / "integrated_model_selection"

OUTPUT_DIR = (
    ROOT / "output" / "integrated_final_test"
    / "ml_candidate_comparison"
)

HORIZON = 5
MAX_LAG = 30
MIN_OBSERVATIONS = 365

DEFAULT_MAX_ORIGINS = 2

FEATURE_NAMES = [
    "lag_1",
    "lag_2",
    "lag_3",
    "lag_7",
    "lag_14",
    "lag_30",
    "rolling_mean_7",
    "rolling_mean_14",
    "rolling_mean_30",
]


# ---------------------------------------------------------
# FEATURE ENGINEERING
# ---------------------------------------------------------

def make_training_matrix(values):
    """
    Build lag and rolling mean features.
    Every feature uses past observations only.
    """

    values = np.asarray(values, dtype=float)

    indices = np.arange(MAX_LAG, len(values))

    if len(indices) == 0:
        return None, None

    cumulative = np.concatenate([
        [0.0],
        np.cumsum(values)
    ])

    X = np.column_stack([
        values[indices - 1],
        values[indices - 2],
        values[indices - 3],
        values[indices - 7],
        values[indices - 14],
        values[indices - 30],

        (cumulative[indices] - cumulative[indices - 7]) / 7,

        (cumulative[indices] - cumulative[indices - 14]) / 14,

        (cumulative[indices] - cumulative[indices - 30]) / 30,
    ])

    y = values[indices]

    valid = (
        np.isfinite(X).all(axis=1)
        & np.isfinite(y)
    )

    return X[valid], y[valid]


def make_future_features(history):
    """
    Create features for the next observation.
    """

    x = np.asarray(history, dtype=float)

    if len(x) < MAX_LAG:
        raise ValueError(
            "At least 30 observations are required."
        )

    return np.array([[
        x[-1],
        x[-2],
        x[-3],
        x[-7],
        x[-14],
        x[-30],
        np.mean(x[-7:]),
        np.mean(x[-14:]),
        np.mean(x[-30:]),
    ]])


# ---------------------------------------------------------
# FORECASTING FUNCTIONS
# ---------------------------------------------------------

def forecast_recursive(model, history):
    """
    Generate five recursive future forecasts.
    """

    simulated = list(
        np.asarray(history, dtype=float)
    )

    predictions = []

    for _ in range(HORIZON):

        features = make_future_features(simulated)

        prediction = float(
            model.predict(features)[0]
        )

        prediction = max(prediction, 0.01)

        predictions.append(prediction)

        simulated.append(prediction)

    return np.asarray(predictions)


def forecast_naive(history):

    return np.repeat(
        float(history[-1]),
        HORIZON
    )


def forecast_seasonal_naive(history):
    """
    Repeat the latest seven-observation pattern.
    """

    history = np.asarray(history, dtype=float)

    if len(history) < 7:
        return None

    pattern = list(history[-7:])

    return np.asarray([
        pattern[i % 7]
        for i in range(HORIZON)
    ])


def build_ml_models():
    """
    Conservative model settings for CPU-friendly evaluation.
    """

    return {

        "RANDOM_FOREST": RandomForestRegressor(
            n_estimators=25,
            max_depth=8,
            min_samples_leaf=5,
            max_features=1.0,
            n_jobs=-1,
            random_state=42,
        ),

        "EXTRA_TREES": ExtraTreesRegressor(
            n_estimators=25,
            max_depth=8,
            min_samples_leaf=5,
            max_features=1.0,
            n_jobs=-1,
            random_state=42,
        ),

        "HIST_GRADIENT_BOOSTING":
            HistGradientBoostingRegressor(
                max_iter=80,
                max_leaf_nodes=15,
                l2_regularization=1.0,
                early_stopping=False,
                random_state=42,
            ),
    }


def forecast_model(model_name, history):
    """
    Fit one model using the available historical observations
    and recursively forecast five observations.
    """

    X, y = make_training_matrix(history)

    if X is None or len(y) < 100:
        return None

    if model_name == "LINEAR_REGRESSION":

        model = LinearRegression()

    else:

        models = build_ml_models()

        model = models[model_name]

    model.fit(X, y)

    return forecast_recursive(model, history)


# ---------------------------------------------------------
# DATA LOADING
# ---------------------------------------------------------

def load_selection(level, keys):

    path = (
        SELECTION_DIR
        / f"{level.lower()}_model_selection.csv"
    )

    if not path.exists():

        raise FileNotFoundError(
            f"Model selection file not found: {path}"
        )

    selection = pd.read_csv(path)

    required = keys + ["selected_model"]

    missing = [
        col for col in required
        if col not in selection.columns
    ]

    if missing:

        raise ValueError(
            f"Missing columns in selection file: {missing}"
        )

    result = {}

    for _, row in selection.iterrows():

        key = tuple(
            str(row[col]).strip()
            for col in keys
        )

        result[key] = (
            str(row["selected_model"])
            .upper()
            .strip()
        )

    return result


def load_data(level):

    if level == "MARKET":

        path = (
            DATA_DIR / "integrated_market_daily.parquet"
        )

        target = "mandi_modal_price"

        keys = [
            "district",
            "market",
            "commodity",
        ]

    else:

        path = (
            DATA_DIR / "integrated_district_daily.parquet"
        )

        target = "district_modal_price"

        keys = [
            "district",
            "commodity",
        ]

    if not path.exists():

        raise FileNotFoundError(
            f"Integrated dataset not found: {path}"
        )

    df = pd.read_parquet(path)

    required = keys + [
        "arrival_date",
        target,
    ]

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:

        raise ValueError(
            f"Missing dataset columns: {missing}"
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

    df = df.dropna(subset=required)

    df = df[df[target] > 0]

    if df.duplicated(
        keys + ["arrival_date"]
    ).any():

        raise ValueError(
            f"Duplicate series/date records in {level} data."
        )

    return df, target, keys


# ---------------------------------------------------------
# CHRONOLOGICAL TEST ORIGINS
# ---------------------------------------------------------

def choose_origins(values_length, max_origins):

    test_start = int(values_length * 0.80)

    if test_start < MIN_OBSERVATIONS:

        return np.array([], dtype=int)

    possible = np.arange(
        test_start,
        values_length - HORIZON + 1
    )

    if len(possible) == 0:

        return np.array([], dtype=int)

    if len(possible) > max_origins:

        positions = np.linspace(
            0,
            len(possible) - 1,
            max_origins
        ).round().astype(int)

        possible = possible[positions]

    return possible


# ---------------------------------------------------------
# MATCHED ML EVALUATION
# ---------------------------------------------------------

def evaluate_level(
    level,
    max_series=None,
    max_origins=DEFAULT_MAX_ORIGINS,
):

    print("\n" + "=" * 70)

    print(
        f"MATCHED ML CANDIDATE EVALUATION: {level}"
    )

    print("=" * 70)

    df, target, keys = load_data(level)

    selections = load_selection(level, keys)

    rows = []

    tested_series = 0
    skipped_series = 0
    tested_origins = 0
    skipped_origins = 0

    models_to_compare = [
        "LINEAR_REGRESSION",
        "NAIVE",
        "SEASONAL_NAIVE_7",
        "RANDOM_FOREST",
        "EXTRA_TREES",
        "HIST_GRADIENT_BOOSTING",
    ]

    groups = df.groupby(keys, sort=False)

    for number, (group_id, group) in enumerate(
        groups,
        start=1
    ):

        if (
            max_series is not None
            and tested_series >= max_series
        ):

            break

        group = group.sort_values("arrival_date")

        values = group[target].to_numpy(
            dtype=float
        )

        dates = group["arrival_date"].to_numpy()

        if len(values) < MIN_OBSERVATIONS:

            continue

        if not isinstance(group_id, tuple):

            group_id = (group_id,)

        key = tuple(
            str(value).strip()
            for value in group_id
        )

        selected_model = selections.get(key)

        if selected_model not in (
            "NAIVE",
            "LINEAR_REGRESSION",
        ):

            skipped_series += 1

            continue

        origins = choose_origins(
            len(values),
            max_origins
        )

        if len(origins) == 0:

            skipped_series += 1

            continue

        series_success = False

        for origin in origins:

            history = values[:origin]

            actual = values[
                origin:origin + HORIZON
            ]

            forecast_dates = dates[
                origin:origin + HORIZON
            ]

            if len(actual) != HORIZON:

                skipped_origins += 1

                continue

            try:

                predictions = {}

                # Linear Regression
                predictions["LINEAR_REGRESSION"] = (
                    forecast_model(
                        "LINEAR_REGRESSION",
                        history
                    )
                )

                # Naive baseline
                predictions["NAIVE"] = (
                    forecast_naive(history)
                )

                # Seasonal Naive baseline
                predictions["SEASONAL_NAIVE_7"] = (
                    forecast_seasonal_naive(history)
                )

                # Random Forest
                predictions["RANDOM_FOREST"] = (
                    forecast_model(
                        "RANDOM_FOREST",
                        history
                    )
                )

                # Extra Trees
                predictions["EXTRA_TREES"] = (
                    forecast_model(
                        "EXTRA_TREES",
                        history
                    )
                )

                # HistGradientBoosting
                predictions["HIST_GRADIENT_BOOSTING"] = (
                    forecast_model(
                        "HIST_GRADIENT_BOOSTING",
                        history
                    )
                )

                # Existing validation-selected model
                predictions["SELECTED_MODEL"] = (
                    predictions[selected_model]
                )

                # Strict matched-sample rule:
                # Every model must forecast the same origin.
                if any(
                    value is None
                    for value in predictions.values()
                ):

                    skipped_origins += 1

                    continue

                if any(
                    len(value) != HORIZON
                    or not np.isfinite(value).all()
                    for value in predictions.values()
                ):

                    skipped_origins += 1

                    continue

            except Exception as error:

                skipped_origins += 1

                if skipped_origins <= 3:

                    print(
                        "Skipped origin due to model error:",
                        error
                    )

                continue

            # Save predictions for every model
            for model_name, forecast in predictions.items():

                for step, (
                    actual_value,
                    predicted_value
                ) in enumerate(
                    zip(actual, forecast),
                    start=1
                ):

                    error = float(
                        actual_value - predicted_value
                    )

                    record = {
                        "level": level,

                        "selected_model": selected_model,

                        "test_origin_date": str(
                            pd.Timestamp(
                                dates[origin - 1]
                            ).date()
                        ),

                        "forecast_date": str(
                            pd.Timestamp(
                                forecast_dates[step - 1]
                            ).date()
                        ),

                        "forecast_step": step,

                        "model": model_name,

                        "actual": float(actual_value),

                        "predicted": float(predicted_value),

                        "absolute_error": abs(error),

                        "squared_error": error ** 2,

                        "absolute_percentage_error": (
                            abs(error)
                            / float(actual_value)
                            * 100
                        ),
                    }

                    record.update(
                        dict(zip(keys, key))
                    )

                    rows.append(record)

            tested_origins += 1

            series_success = True

        if series_success:

            tested_series += 1

        else:

            skipped_series += 1

        if number % 50 == 0:

            print(
                f"Scanned {number} series | "
                f"Matched series: {tested_series} | "
                f"Matched origins: {tested_origins}"
            )

    result = pd.DataFrame(rows)

    if result.empty:

        raise ValueError(
            f"No matched ML predictions generated for {level}. "
            "Check integrated data and model-selection files."
        )

    print("\nEvaluation completed:", level)

    print("Matched series:", tested_series)

    print("Skipped series:", skipped_series)

    print("Matched origins:", tested_origins)

    print("Skipped origins:", skipped_origins)

    print("Prediction rows:", len(result))

    return result


# ---------------------------------------------------------
# PERFORMANCE METRICS
# ---------------------------------------------------------

def calculate_metrics(df, group_columns):

    records = []

    for group_id, group in df.groupby(
        group_columns,
        dropna=False
    ):

        if not isinstance(group_id, tuple):

            group_id = (group_id,)

        actual = group["actual"].to_numpy(
            dtype=float
        )

        predicted = group["predicted"].to_numpy(
            dtype=float
        )

        errors = actual - predicted

        records.append({

            **dict(
                zip(group_columns, group_id)
            ),

            "n_predictions": len(group),

            "MAE": float(
                np.mean(np.abs(errors))
            ),

            "RMSE": float(
                np.sqrt(np.mean(errors ** 2))
            ),

            "MAPE_pct": float(
                np.mean(
                    np.abs(errors) / actual * 100
                )
            ),
        })

    return pd.DataFrame(records)


def calculate_win_rates(series_metrics):

    records = []

    series_keys = [
        "level",
        "district",
        "commodity",
        "market",
    ]

    for series_id, group in series_metrics.groupby(
        series_keys,
        dropna=False
    ):

        if not isinstance(series_id, tuple):

            series_id = (series_id,)

        level = series_id[0]

        values = dict(
            zip(
                group["model"],
                group["MAE"]
            )
        )

        if "NAIVE" not in values:

            continue

        naive_mae = values["NAIVE"]

        for model_name, model_mae in values.items():

            if model_name == "NAIVE":

                continue

            records.append({

                "level": level,

                "district": series_id[1],

                "commodity": series_id[2],

                "market": series_id[3],

                "model": model_name,

                "MAE": model_mae,

                "NAIVE_MAE": naive_mae,

                "win_vs_naive": (
                    model_mae < naive_mae
                ),

                "tie_vs_naive": (
                    model_mae == naive_mae
                ),
            })

    detail = pd.DataFrame(records)

    if detail.empty:

        return detail, pd.DataFrame()

    summary = (
        detail.groupby(
            ["level", "model"],
            dropna=False
        )
        .agg(
            series_compared=("win_vs_naive", "count"),
            wins=("win_vs_naive", "sum"),
            ties=("tie_vs_naive", "sum"),
            mean_series_mae=("MAE", "mean"),
            mean_naive_mae=("NAIVE_MAE", "mean"),
        )
        .reset_index()
    )

    summary["win_rate_vs_naive_pct"] = (
        summary["wins"]
        / summary["series_compared"]
        * 100
    )

    summary["tie_rate_pct"] = (
        summary["ties"]
        / summary["series_compared"]
        * 100
    )

    return detail, summary


# ---------------------------------------------------------
# SAVE REPORTS
# ---------------------------------------------------------

def save_outputs(
    predictions,
    max_series,
    max_origins,
):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # 1. Complete predictions
    predictions.to_csv(
        OUTPUT_DIR / "ml_candidate_predictions.csv",
        index=False
    )

    # 2. Overall model summary
    summary = calculate_metrics(
        predictions,
        [
            "level",
            "commodity",
            "model",
        ]
    )

    summary.to_csv(
        OUTPUT_DIR / "ml_candidate_summary.csv",
        index=False
    )

    # 3. Individual series performance
    series_metrics = calculate_metrics(
        predictions,
        [
            "level",
            "district",
            "commodity",
            "market",
            "model",
        ]
    )

    series_metrics.to_csv(
        OUTPUT_DIR / "ml_candidate_series_metrics.csv",
        index=False
    )

    # 4. Win-rate comparison against Naive
    win_details, win_summary = calculate_win_rates(
        series_metrics
    )

    win_summary.to_csv(
        OUTPUT_DIR / "ml_candidate_win_rates.csv",
        index=False
    )

    # 5. Performance at each forecast step
    step_summary = calculate_metrics(
        predictions,
        [
            "level",
            "commodity",
            "forecast_step",
            "model",
        ]
    )

    step_summary.to_csv(
        OUTPUT_DIR / "ml_candidate_step_summary.csv",
        index=False
    )

    # 6. Detailed win-rate records
    win_details.to_csv(
        OUTPUT_DIR / "ml_candidate_series_win_details.csv",
        index=False
    )

    # 7. Experiment metadata
    metadata = {

        "experiment": (
            "Matched chronological ML candidate comparison"
        ),

        "data_source": "integrated_v2_live",

        "test_period": (
            "Final 20 percent of each series"
        ),

        "origins_per_series": max_origins,

        "series_limit_per_level": max_series,

        "forecast_horizon": HORIZON,

        "features": FEATURE_NAMES,

        "models": [
            "LINEAR_REGRESSION",
            "NAIVE",
            "SEASONAL_NAIVE_7",
            "SELECTED_MODEL",
            "RANDOM_FOREST",
            "EXTRA_TREES",
            "HIST_GRADIENT_BOOSTING",
        ],

        "matched_sample": True,

        "matching_rule": (
            "Every model is evaluated on identical "
            "series, origins, dates and forecast steps. "
            "An origin is retained only when all models "
            "produce five finite predictions."
        ),

        "test_used_for_hyperparameter_tuning": False,

        "production_models_modified": False,

        "candidate_settings": {

            "random_forest": {
                "n_estimators": 25,
                "max_depth": 8,
                "min_samples_leaf": 5,
                "random_state": 42,
            },

            "extra_trees": {
                "n_estimators": 25,
                "max_depth": 8,
                "min_samples_leaf": 5,
                "random_state": 42,
            },

            "hist_gradient_boosting": {
                "max_iter": 80,
                "max_leaf_nodes": 15,
                "l2_regularization": 1.0,
                "early_stopping": False,
                "random_state": 42,
            },
        },

        "metric_definitions": {

            "MAE": (
                "Mean absolute error in INR per quintal. "
                "Lower is better."
            ),

            "RMSE": (
                "Root mean squared error in INR per quintal. "
                "Lower is better."
            ),

            "MAPE_pct": (
                "Mean absolute percentage error. "
                "Lower is better."
            ),
        },

        "interpretation": (
            "Experimental results only. "
            "Do not promote a candidate to production "
            "based solely on this final-test comparison."
        ),
    }

    with open(
        OUTPUT_DIR / "ml_candidate_metadata.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4
        )

    # Console report
    print("\n" + "=" * 70)

    print("ML CANDIDATE PERFORMANCE SUMMARY")

    print("=" * 70)

    print(
        summary.sort_values(
            ["level", "commodity", "MAE"]
        )
        .round(2)
        .to_string(index=False)
    )

    print("\n" + "=" * 70)

    print("SERIES WIN RATES VS NAIVE")

    print("=" * 70)

    print(
        win_summary.round(2).to_string(index=False)
    )

    print("\nAll ML reports saved to:")

    print(OUTPUT_DIR)


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Maharashtra Market ML candidate evaluation"
        )
    )

    parser.add_argument(
        "--skip-existing-final-test",
        action="store_true",
        help=(
            "Accepted for compatibility. "
            "This evaluator only runs the ML experiment."
        ),
    )

    parser.add_argument(
        "--ml-max-series",
        type=int,
        default=None,
        help=(
            "Maximum matched eligible series per level. "
            "Use 20 for a smoke test."
        ),
    )

    parser.add_argument(
        "--ml-max-origins",
        type=int,
        default=DEFAULT_MAX_ORIGINS,
        help=(
            "Number of chronological origins per series."
        ),
    )

    args = parser.parse_args()

    if (
        args.ml_max_series is not None
        and args.ml_max_series < 1
    ):

        parser.error(
            "--ml-max-series must be at least 1"
        )

    if args.ml_max_origins < 1:

        parser.error(
            "--ml-max-origins must be at least 1"
        )

    print("\nMAHARASHTRA MARKET ML EXPERIMENT")

    print("Forecast horizon:", HORIZON)

    print("Maximum origins:", args.ml_max_origins)

    print("Maximum series per level:", args.ml_max_series)

    print("\nProduction models will NOT be modified.")

    # Market experiment
    market_predictions = evaluate_level(
        level="MARKET",
        max_series=args.ml_max_series,
        max_origins=args.ml_max_origins,
    )

    # District experiment
    district_predictions = evaluate_level(
        level="DISTRICT",
        max_series=args.ml_max_series,
        max_origins=args.ml_max_origins,
    )

    # Combine results
    all_predictions = pd.concat(
        [
            market_predictions,
            district_predictions,
        ],
        ignore_index=True
    )

    # Save reports
    save_outputs(
        all_predictions,
        max_series=args.ml_max_series,
        max_origins=args.ml_max_origins,
    )

    print("\n" + "=" * 70)

    print("ML CANDIDATE EVALUATION COMPLETE")

    print("=" * 70)


if __name__ == "__main__":

    main()
