"""
Multi-step district-level mandi price forecasting.

Forecast horizon:
    5 upcoming reporting observations.

Forecasts:
    1. Naive: repeats the latest reported price.
    2. Lag-7 benchmark: uses the price from 7 reporting observations earlier.
    3. Linear Regression: recursively predicts all 5 future observations.

Evaluation:
    Rolling-origin backtesting. At each origin, only prices available
    up to that origin are used to generate the next 5 predictions.

Run from the project root:
    python -m src.model_baseline
"""

from pathlib import Path
import logging

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression

from src import config


# ---------------------------------------------------------
# 1. SETTINGS
# ---------------------------------------------------------

FORECAST_HORIZON = 5
MAX_LAG = 30
LAG_7 = 7

TEST_SIZE = float(getattr(config, "TEST_SIZE", 0.20))
MIN_OBSERVATIONS = int(getattr(config, "MIN_OBS_DAYS", 365))

# Minimum history required before fitting the model.
# This is separate from MIN_OBSERVATIONS, which determines
# whether a district-commodity series is eligible.
MIN_MODEL_TRAIN_OBS = max(120, MAX_LAG + 1)

TARGET_COLUMN = getattr(
    config,
    "TARGET_COLUMN",
    "district_modal_price"
)

PANEL_PATH = Path(config.DISTRICT_PANEL)

OUTPUT_DIR = Path(getattr(config, "OUTPUT_DIR", "output"))

FORECAST_DIR = Path(
    getattr(config, "FORECAST_DIR", OUTPUT_DIR / "forecasts")
)

METRICS_DIR = Path(
    getattr(config, "METRICS_DIR", OUTPUT_DIR / "metrics")
)

PLOT_DIR = Path(
    getattr(config, "PLOT_DIR", OUTPUT_DIR / "plots")
)

FORECAST_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------
# 2. LOGGING
# ---------------------------------------------------------

logging.basicConfig(
    level=getattr(logging, getattr(config, "LOG_LEVEL", "INFO")),
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------
# 3. LOAD AND VALIDATE DATA
# ---------------------------------------------------------

def load_data():
    """Load the district-level daily panel and retain reported prices."""

    if not PANEL_PATH.exists():
        raise FileNotFoundError(
            f"District panel not found: {PANEL_PATH}\n"
            "Run the data pipeline first:\n"
            "python -m src.run_pipeline"
        )

    df = pd.read_csv(PANEL_PATH)

    required_columns = {
        "arrival_date",
        "district",
        "commodity",
        "observed",
        TARGET_COLUMN
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns in district panel: {sorted(missing)}"
        )

    df["arrival_date"] = pd.to_datetime(
        df["arrival_date"],
        errors="coerce"
    )

    df["district"] = (
        df["district"].astype("string").str.strip()
    )

    df["commodity"] = (
        df["commodity"].astype("string").str.strip().str.upper()
    )

    df["observed"] = pd.to_numeric(
        df["observed"],
        errors="coerce"
    ).fillna(0).astype(int)

    df[TARGET_COLUMN] = pd.to_numeric(
        df[TARGET_COLUMN],
        errors="coerce"
    )

    df = df.dropna(
        subset=["arrival_date", "district", "commodity"]
    )

    # Only actual reporting observations are used.
    df = df[
        (df["observed"] == 1)
        & (df[TARGET_COLUMN].notna())
        & (df[TARGET_COLUMN] > 0)
    ].copy()

    if df.empty:
        raise ValueError("No valid observed price records found.")

    duplicate_mask = df.duplicated(
        ["district", "commodity", "arrival_date"],
        keep=False
    )

    if duplicate_mask.any():
        raise ValueError(
            "Duplicate district-commodity-date records found. "
            "Check the district panel before modelling."
        )

    df = df.sort_values(
        ["commodity", "district", "arrival_date"]
    ).reset_index(drop=True)

    logger.info("Loaded %s observed district-day records.", len(df))

    return df


# ---------------------------------------------------------
# 4. FEATURE ENGINEERING
# ---------------------------------------------------------

FEATURE_NAMES = [
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_30",
    "rolling_mean_7",
    "rolling_mean_30"
]


def create_feature_vector(history):
    """
    Create features from previously reported prices only.

    history is an ordered list of observed prices and, during
    recursive forecasting, previously predicted prices.
    """

    if len(history) < MAX_LAG:
        raise ValueError(
            f"At least {MAX_LAG} previous observations are required."
        )

    values = np.asarray(history, dtype=float)

    features = [
        values[-1],
        values[-7],
        values[-14],
        values[-30],
        np.mean(values[-7:]),
        np.mean(values[-30:])
    ]

    return np.asarray(features, dtype=float)


def create_training_data(prices):
    """
    Convert a historical price series into supervised learning data.

    Each target price is predicted using only prices reported before it.
    """

    values = np.asarray(prices, dtype=float)

    X = []
    y = []

    for i in range(MAX_LAG, len(values)):
        history = values[:i]

        X.append(create_feature_vector(history))
        y.append(values[i])

    if not X:
        return np.empty((0, len(FEATURE_NAMES))), np.array([])

    return np.asarray(X), np.asarray(y)


# ---------------------------------------------------------
# 5. MODEL TRAINING
# ---------------------------------------------------------

def train_linear_model(prices):
    """Train Linear Regression using only the supplied history."""

    if len(prices) < MIN_MODEL_TRAIN_OBS:
        return None

    X, y = create_training_data(prices)

    if len(y) < 50:
        return None

    model = LinearRegression()
    model.fit(X, y)

    return model


# ---------------------------------------------------------
# 6. RECURSIVE FORECASTING
# ---------------------------------------------------------

def forecast_naive(history, horizon=FORECAST_HORIZON):
    """Repeat the latest known price for every future observation."""

    last_price = float(history[-1])

    return [last_price] * horizon


def forecast_lag7(history, horizon=FORECAST_HORIZON):
    """
    Lag-7 reporting-observation benchmark.

    This is NOT necessarily a weekly seasonal forecast.
    It refers to the seventh previous reporting observation.
    """

    future_history = list(history)
    predictions = []

    for _ in range(horizon):

        prediction = float(future_history[-LAG_7])

        prediction = max(0.0, prediction)

        predictions.append(prediction)
        future_history.append(prediction)

    return predictions


def forecast_linear(model, history, horizon=FORECAST_HORIZON):
    """
    Generate recursive multi-step Linear Regression forecasts.

    After predicting the first future observation, that prediction
    is added to history and used to predict the next observation.
    """

    future_history = list(history)
    predictions = []

    for _ in range(horizon):

        X_future = create_feature_vector(
            future_history
        ).reshape(1, -1)

        prediction = float(model.predict(X_future)[0])

        # Prices cannot be negative.
        prediction = max(0.0, prediction)

        predictions.append(prediction)

        # Use the prediction, not an unknown future actual price.
        future_history.append(prediction)

    return predictions


# ---------------------------------------------------------
# 7. BACKTESTING
# ---------------------------------------------------------

def evaluate_series(district, commodity, dates, prices):
    """
    Rolling-origin evaluation for one district-commodity series.

    At each origin:
        - Train using observations available up to the origin.
        - Predict the next 5 reporting observations.
        - Compare predictions with the actual next 5 observations.

    Origins are spaced 5 observations apart, avoiding overlapping
    evaluation windows.
    """

    n = len(prices)

    if n < MIN_OBSERVATIONS:
        return []

    split_index = max(
        int(n * (1 - TEST_SIZE)),
        MIN_MODEL_TRAIN_OBS
    )

    if split_index + FORECAST_HORIZON > n:
        logger.warning(
            "Insufficient test observations for %s - %s.",
            district,
            commodity
        )
        return []

    origins = range(
        split_index,
        n - FORECAST_HORIZON + 1,
        FORECAST_HORIZON
    )

    results = []

    for origin in origins:

        history = list(prices[:origin + 1])

        actual_values = prices[
            origin + 1: origin + FORECAST_HORIZON + 1
        ]

        actual_dates = dates.iloc[
            origin + 1: origin + FORECAST_HORIZON + 1
        ]

        if len(actual_values) != FORECAST_HORIZON:
            continue

        # Train only on information available at this origin.
        model = train_linear_model(history)

        predictions_by_model = {
            "Naive": forecast_naive(history),
            "Lag-7 Reporting Benchmark": forecast_lag7(history)
        }

        if model is not None:
            predictions_by_model["Linear Regression"] = (
                forecast_linear(model, history)
            )

        origin_date = dates.iloc[origin]

        for model_name, predictions in predictions_by_model.items():

            for step in range(FORECAST_HORIZON):

                results.append({
                    "district": district,
                    "commodity": commodity,
                    "model": model_name,
                    "forecast_origin_date": origin_date,
                    "actual_arrival_date": actual_dates.iloc[step],
                    "forecast_step": step + 1,
                    "actual_price": float(actual_values[step]),
                    "predicted_price": float(predictions[step])
                })

    return results


# ---------------------------------------------------------
# 8. METRICS
# ---------------------------------------------------------

def calculate_metrics(actual, predicted):
    """Calculate MAE, RMSE and MAPE."""

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    errors = actual - predicted

    mae = np.mean(np.abs(errors))
    rmse = np.sqrt(np.mean(errors ** 2))

    nonzero_mask = actual != 0

    if nonzero_mask.any():
        mape = np.mean(
            np.abs(
                errors[nonzero_mask] / actual[nonzero_mask]
            )
        ) * 100
    else:
        mape = np.nan

    return {
        "MAE": mae,
        "RMSE": rmse,
        "MAPE": mape,
        "n_predictions": len(actual)
    }


def build_metrics(backtest_df):
    """Calculate metrics separately for every forecast step."""

    if backtest_df.empty:
        return pd.DataFrame(), pd.DataFrame()

    metric_rows = []

    group_columns = [
        "district",
        "commodity",
        "model",
        "forecast_step"
    ]

    for keys, group in backtest_df.groupby(group_columns):

        district, commodity, model_name, step = keys

        metrics = calculate_metrics(
            group["actual_price"],
            group["predicted_price"]
        )

        metric_rows.append({
            "district": district,
            "commodity": commodity,
            "model": model_name,
            "forecast_step": step,
            **metrics
        })

    district_metrics = pd.DataFrame(metric_rows)

    # Pooled metrics across all districts for each commodity,
    # model and forecast step.
    summary_rows = []

    for keys, group in backtest_df.groupby(
        ["commodity", "model", "forecast_step"]
    ):

        commodity, model_name, step = keys

        metrics = calculate_metrics(
            group["actual_price"],
            group["predicted_price"]
        )

        summary_rows.append({
            "commodity": commodity,
            "model": model_name,
            "forecast_step": step,
            "n_districts": group["district"].nunique(),
            "n_origins": group[
                "forecast_origin_date"
            ].nunique(),
            **metrics
        })

    summary_metrics = pd.DataFrame(summary_rows)

    return district_metrics, summary_metrics


# ---------------------------------------------------------
# 9. FINAL FORECASTS
# ---------------------------------------------------------

def generate_final_forecasts(df):
    """
    Fit each eligible district-commodity series on all available
    observations and forecast its next five reporting observations.
    """

    forecast_rows = []

    for (district, commodity), group in df.groupby(
        ["district", "commodity"]
    ):

        group = group.sort_values("arrival_date")

        dates = group["arrival_date"].reset_index(drop=True)
        prices = group[TARGET_COLUMN].to_numpy(dtype=float)

        if len(prices) < MIN_OBSERVATIONS:
            continue

        if len(prices) < MIN_MODEL_TRAIN_OBS:
            continue

        model = train_linear_model(prices)

        if model is None:
            continue

        origin_date = dates.iloc[-1]

        forecasts = {
            "Naive": forecast_naive(prices),
            "Lag-7 Reporting Benchmark": forecast_lag7(prices),
            "Linear Regression": forecast_linear(model, prices)
        }

        for model_name, predictions in forecasts.items():

            for step, prediction in enumerate(predictions, start=1):

                forecast_rows.append({
                    "district": district,
                    "commodity": commodity,
                    "model": model_name,
                    "forecast_origin_date": origin_date,
                    "forecast_step": step,
                    "forecast_description": (
                        f"Next reporting observation {step}"
                    ),
                    "predicted_price": prediction,
                    "price_unit": getattr(
                        config,
                        "PRICE_UNIT",
                        "INR_PER_QUINTAL"
                    )
                })

    return pd.DataFrame(forecast_rows)


# ---------------------------------------------------------
# 10. PLOT
# ---------------------------------------------------------

def create_evaluation_plot(summary_metrics):
    """Plot pooled MAE by model and forecast step."""

    if summary_metrics.empty:
        logger.warning("No evaluation metrics available for plotting.")
        return

    for commodity in summary_metrics["commodity"].unique():

        data = summary_metrics[
            summary_metrics["commodity"] == commodity
        ]

        pivot = data.pivot(
            index="forecast_step",
            columns="model",
            values="MAE"
        )

        ax = pivot.plot(
            kind="line",
            marker="o",
            figsize=(10, 6)
        )

        ax.set_title(
            f"{commodity}: MAE by Forecast Step"
        )
        ax.set_xlabel("Upcoming Reporting Observation")
        ax.set_ylabel("MAE (₹ per quintal)")
        ax.set_xticks(range(1, FORECAST_HORIZON + 1))
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        plot_path = (
            PLOT_DIR /
            f"{commodity.lower()}_multi_step_mae.png"
        )

        plt.savefig(plot_path, dpi=150)
        plt.close()

        logger.info("Saved plot: %s", plot_path)


# ---------------------------------------------------------
# 11. MAIN PIPELINE
# ---------------------------------------------------------

def main():

    logger.info("=" * 60)
    logger.info("MULTI-STEP PRICE FORECASTING")
    logger.info("Forecast horizon: %s reporting observations",
                FORECAST_HORIZON)
    logger.info("=" * 60)

    df = load_data()

    backtest_rows = []

    eligible_series = 0

    for (district, commodity), group in df.groupby(
        ["district", "commodity"]
    ):

        group = group.sort_values("arrival_date")

        dates = group["arrival_date"].reset_index(drop=True)
        prices = group[TARGET_COLUMN].to_numpy(dtype=float)

        if len(prices) < MIN_OBSERVATIONS:
            continue

        eligible_series += 1

        logger.info(
            "Backtesting %s - %s (%s observations)",
            district,
            commodity,
            len(prices)
        )

        rows = evaluate_series(
            district,
            commodity,
            dates,
            prices
        )

        backtest_rows.extend(rows)

    logger.info(
        "Eligible district-commodity series: %s",
        eligible_series
    )

    # Save detailed backtest predictions.
    backtest_df = pd.DataFrame(backtest_rows)

    backtest_path = (
        FORECAST_DIR / "backtest_predictions.csv"
    )

    backtest_df.to_csv(backtest_path, index=False)

    logger.info("Saved backtest predictions: %s", backtest_path)

    # Calculate and save evaluation metrics.
    district_metrics, summary_metrics = build_metrics(
        backtest_df
    )

    district_metrics_path = (
        METRICS_DIR / "multi_step_district_metrics.csv"
    )

    summary_metrics_path = (
        METRICS_DIR / "multi_step_evaluation_summary.csv"
    )

    district_metrics.to_csv(
        district_metrics_path,
        index=False
    )

    summary_metrics.to_csv(
        summary_metrics_path,
        index=False
    )

    # Generate forecasts from the latest available observation.
    final_forecasts = generate_final_forecasts(df)

    forecast_path = (
        FORECAST_DIR / "multi_step_forecasts.csv"
    )

    final_forecasts.to_csv(
        forecast_path,
        index=False
    )

    # Plot evaluation results.
    create_evaluation_plot(summary_metrics)

    logger.info("=" * 60)
    logger.info("FORECASTING COMPLETED")
    logger.info("Backtest predictions: %s", len(backtest_df))
    logger.info("Final forecast rows: %s", len(final_forecasts))
    logger.info("=" * 60)

    print("\nForecasting completed.")
    print(f"Eligible series: {eligible_series}")
    print(f"Backtest predictions: {len(backtest_df)}")
    print(f"Final forecast rows: {len(final_forecasts)}")

    print("\nFiles created:")
    print(f"1. {backtest_path}")
    print(f"2. {district_metrics_path}")
    print(f"3. {summary_metrics_path}")
    print(f"4. {forecast_path}")


if __name__ == "__main__":
    main()