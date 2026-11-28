
"""Five-reporting-observation mandi-level baseline forecasting.

Input:
    data/processed/market_panel.parquet

Outputs:
    output/forecasts/market_backtest_predictions.csv
    output/forecasts/market_forecasts.csv
    output/metrics/market_series_metrics.csv
    output/metrics/market_evaluation_summary.csv

Evaluation:
    - Eligible mandi-commodity series only
    - First 80% of supervised observations used for training
    - Every possible rolling origin in the final 20% evaluated
    - Five future reporting observations per origin
    - Model coefficients are fitted once on the initial training window
      and held fixed during the backtest
    - Missing reporting days are never filled
"""

import argparse
import logging
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

from . import config

log = logging.getLogger(__name__)

KEYS = ["district", "market", "commodity"]
DATE_COL = "arrival_date"
PRICE_COL = "mandi_modal_price"

FEATURES = [
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_30",
    "rolling_mean_7",
    "rolling_mean_30",
]

MODELS = [
    "Naive",
    "Lag-7 Reporting Benchmark",
    "Linear Regression",
]

FORECAST_HORIZON = 5
TEST_SIZE = 0.20
MIN_OBSERVATIONS = 365


def load_eligible_series(path):
    """Load only observed prices from eligible mandi series."""

    if not path.exists():
        raise FileNotFoundError(
            f"Market panel not found: {path}. "
            "Run python -m src.build_market_panel first."
        )

    columns = [
        DATE_COL,
        *KEYS,
        PRICE_COL,
        "observed",
        "eligible_for_forecasting",
    ]

    df = pd.read_parquet(path, columns=columns)

    df[DATE_COL] = pd.to_datetime(df[DATE_COL], errors="coerce")

    df = df[
        (df["observed"] == 1)
        & (df["eligible_for_forecasting"] == 1)
    ].copy()

    df[PRICE_COL] = pd.to_numeric(df[PRICE_COL], errors="coerce")

    df = df.dropna(subset=[DATE_COL, *KEYS, PRICE_COL])
    df = df[df[PRICE_COL] > 0]

    df = df.sort_values([*KEYS, DATE_COL]).reset_index(drop=True)

    if df.duplicated([DATE_COL, *KEYS]).any():
        raise ValueError("Duplicate observed mandi-day records found.")

    return df


def make_training_frame(values):
    """Create lag features using previous reporting observations."""

    data = pd.DataFrame({"target": values})

    data["lag_1"] = data["target"].shift(1)
    data["lag_7"] = data["target"].shift(7)
    data["lag_14"] = data["target"].shift(14)
    data["lag_30"] = data["target"].shift(30)

    previous = data["target"].shift(1)

    data["rolling_mean_7"] = previous.rolling(7).mean()
    data["rolling_mean_30"] = previous.rolling(30).mean()

    return data.dropna()


def make_next_features(history):
    """Create one feature row from prices available before a forecast."""

    if len(history) < 30:
        raise ValueError("At least 30 historical observations are required.")

    return pd.DataFrame([{
        "lag_1": history[-1],
        "lag_7": history[-7],
        "lag_14": history[-14],
        "lag_30": history[-30],
        "rolling_mean_7": float(np.mean(history[-7:])),
        "rolling_mean_30": float(np.mean(history[-30:])),
    }], columns=FEATURES)


def recursive_forecasts(history, linear_model, horizon=FORECAST_HORIZON):
    """Forecast the next reporting observations recursively."""

    naive_history = list(history)
    seasonal_history = list(history)
    linear_history = list(history)

    predictions = {
        "Naive": [],
        "Lag-7 Reporting Benchmark": [],
        "Linear Regression": [],
    }

    for _ in range(horizon):

        # Naive: repeat the latest known price.
        naive_value = float(naive_history[-1])
        predictions["Naive"].append(naive_value)
        naive_history.append(naive_value)

        # Lag-7: use the seventh previous reporting observation.
        seasonal_value = float(seasonal_history[-7])
        predictions["Lag-7 Reporting Benchmark"].append(seasonal_value)
        seasonal_history.append(seasonal_value)

        # Linear regression: use recursively updated predicted history.
        features = make_next_features(linear_history)
        linear_value = float(linear_model.predict(features)[0])

        # Prices cannot be negative. Preserve the raw model result separately
        # only if a future reporting requirement calls for it.
        linear_value = max(0.0, linear_value)

        predictions["Linear Regression"].append(linear_value)
        linear_history.append(linear_value)

    return predictions


def calculate_error_sums(actual, predicted):
    """Return metric components for weighted summary calculations."""

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    errors = actual - predicted

    return {
        "n_predictions": len(actual),
        "sum_absolute_error": float(np.abs(errors).sum()),
        "sum_squared_error": float(np.square(errors).sum()),
        "sum_absolute_percentage_error": float(
            (np.abs(errors) / np.abs(actual)).sum() * 100
        ),
    }


def metrics_from_sums(sums):
    n = sums["n_predictions"]

    return {
        "n_predictions": n,
        "MAE": sums["sum_absolute_error"] / n,
        "RMSE": np.sqrt(sums["sum_squared_error"] / n),
        "MAPE": sums["sum_absolute_percentage_error"] / n,
    }


def evaluate_one_series(group, min_observations=MIN_OBSERVATIONS):
    """Backtest one mandi-commodity series at every possible origin."""

    group = group.sort_values(DATE_COL).reset_index(drop=True)

    values = group[PRICE_COL].to_numpy(dtype=float)
    dates = pd.to_datetime(group[DATE_COL]).to_numpy()

    if len(values) < min_observations:
        return None, None, None

    training_frame = make_training_frame(values)

    if len(training_frame) < 100:
        return None, None, None

    split_index = int(len(training_frame) * (1 - TEST_SIZE))

    if split_index < 1:
        return None, None, None

    # The first test target is the original observed-price position
    # represented by the first row in the test part of training_frame.
    first_test_position = int(training_frame.index[split_index])

    # Need five actual future reporting observations for each origin.
    if first_test_position + FORECAST_HORIZON > len(values):
        return None, None, None

    X_train = training_frame.iloc[:split_index][FEATURES]
    y_train = training_frame.iloc[:split_index]["target"]

    linear_model = LinearRegression()
    linear_model.fit(X_train, y_train)

    district = group["district"].iloc[0]
    market = group["market"].iloc[0]
    commodity = group["commodity"].iloc[0]

    prediction_rows = []

    # Step by one: evaluate every possible origin in the test period.
    for origin_position in range(
        first_test_position,
        len(values) - FORECAST_HORIZON + 1,
    ):

        history = values[:origin_position]

        forecasts = recursive_forecasts(
            history,
            linear_model,
            FORECAST_HORIZON,
        )

        origin_date = pd.Timestamp(dates[origin_position - 1])

        for model_name in MODELS:
            for step in range(1, FORECAST_HORIZON + 1):

                target_position = origin_position + step - 1
                actual = float(values[target_position])
                predicted = float(forecasts[model_name][step - 1])

                prediction_rows.append({
                    "district": district,
                    "market": market,
                    "commodity": commodity,
                    "model": model_name,
                    "forecast_step": step,
                    "origin_date": origin_date,
                    "target_date": pd.Timestamp(dates[target_position]),
                    "actual_price": actual,
                    "predicted_price": predicted,
                    "error": actual - predicted,
                    "absolute_error": abs(actual - predicted),
                    "absolute_percentage_error": (
                        abs(actual - predicted) / abs(actual) * 100
                    ),
                })

    if not prediction_rows:
        return None, None, None

    predictions = pd.DataFrame(prediction_rows)

    # Calculate metrics separately for each model and forecast step.
    series_metrics = []

    for (model_name, step), part in predictions.groupby(
        ["model", "forecast_step"]
    ):
        sums = calculate_error_sums(
            part["actual_price"],
            part["predicted_price"],
        )

        metric_values = metrics_from_sums(sums)

        series_metrics.append({
            "district": district,
            "market": market,
            "commodity": commodity,
            "model": model_name,
            "forecast_step": int(step),
            **metric_values,
            **sums,
        })

    # Final five-reporting-observation forecast.
    final_forecasts = recursive_forecasts(
        values,
        linear_model,
        FORECAST_HORIZON,
    )

    latest_date = pd.Timestamp(dates[-1])
    forecast_rows = []

    for model_name in MODELS:
        for step in range(1, FORECAST_HORIZON + 1):
            forecast_rows.append({
                "district": district,
                "market": market,
                "commodity": commodity,
                "model": model_name,
                "forecast_origin_date": latest_date,
                "forecast_step": step,
                "forecast_price": final_forecasts[model_name][step - 1],
                "price_unit": "INR_PER_QUINTAL",
                "target_date": pd.NaT,
            })

    return (
        predictions,
        pd.DataFrame(series_metrics),
        pd.DataFrame(forecast_rows),
    )


def build_summary(metrics):
    """Aggregate prediction-level errors, not unweighted series averages."""

    summary_rows = []

    for (commodity, model, step), part in metrics.groupby(
        ["commodity", "model", "forecast_step"]
    ):
        sums = {
            "n_predictions": int(part["n_predictions"].sum()),
            "sum_absolute_error": part["sum_absolute_error"].sum(),
            "sum_squared_error": part["sum_squared_error"].sum(),
            "sum_absolute_percentage_error": (
                part["sum_absolute_percentage_error"].sum()
            ),
        }

        summary_rows.append({
            "commodity": commodity,
            "model": model,
            "forecast_step": int(step),
            "n_series": int(
                part[["district", "market"]].drop_duplicates().shape[0]
            ),
            **metrics_from_sums(sums),
        })

    return pd.DataFrame(summary_rows).sort_values(
        ["commodity", "forecast_step", "RMSE"]
    )


def main(argv=None):

    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--min-obs",
        type=int,
        default=config.MIN_OBS_DAYS,
        help="Minimum observed price days required for eligibility.",
    )

    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s: %(message)s",
    )

    panel_path = config.PROC_DIR / "market_panel.parquet"

    forecast_dir = config.OUTPUT_DIR / "forecasts"
    metrics_dir = config.OUTPUT_DIR / "metrics"

    forecast_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    backtest_path = forecast_dir / "market_backtest_predictions.csv"
    forecasts_path = forecast_dir / "market_forecasts.csv"
    series_metrics_path = metrics_dir / "market_series_metrics.csv"
    summary_path = metrics_dir / "market_evaluation_summary.csv"

    log.info("Loading eligible mandi observations.")

    df = load_eligible_series(panel_path)

    groups = list(df.groupby(KEYS, sort=True, observed=True))

    log.info("Eligible mandi-commodity series loaded: %s", len(groups))
    log.info("Observed price rows: %s", f"{len(df):,}")

    # Remove outputs from a previous run before appending.
    for path in [
        backtest_path,
        forecasts_path,
        series_metrics_path,
        summary_path,
    ]:
        if path.exists():
            path.unlink()

    all_series_metrics = []
    processed = 0
    skipped = 0

    for (district, market, commodity), group in groups:

        log.info(
            "Processing %s | %s | %s",
            district,
            market,
            commodity,
        )

        predictions, metrics, forecasts = evaluate_one_series(
            group,
            min_observations=args.min_obs,
        )

        if predictions is None:
            skipped += 1
            continue

        # Append one series at a time to limit memory use.
        predictions.to_csv(
            backtest_path,
            mode="a",
            header=not backtest_path.exists(),
            index=False,
        )

        forecasts.to_csv(
            forecasts_path,
            mode="a",
            header=not forecasts_path.exists(),
            index=False,
        )

        all_series_metrics.append(metrics)
        processed += 1

    if not all_series_metrics:
        raise RuntimeError("No eligible series could be evaluated.")

    metrics_df = pd.concat(all_series_metrics, ignore_index=True)

    summary_df = build_summary(metrics_df)

    metrics_df.to_csv(series_metrics_path, index=False)
    summary_df.to_csv(summary_path, index=False)

    log.info("MARKET BASELINE MODELLING COMPLETE")
    log.info("Series processed: %s", processed)
    log.info("Series skipped: %s", skipped)
    log.info("Backtest predictions: %s", backtest_path)
    log.info("Final forecasts: %s", forecasts_path)
    log.info("Series metrics: %s", series_metrics_path)
    log.info("Evaluation summary: %s", summary_path)

    print("\nOVERALL EVALUATION SUMMARY")
    print(summary_df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
