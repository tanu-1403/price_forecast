
"""Historical backtesting for emerging mandi price series.

Uses series classified as EMERGING_CANDIDATE in market_panel.parquet.
Evaluates Naive, Moving Average and Simple Exponential Smoothing.

This module produces historical backtest results only.
It does not issue current operational forecasts.
"""

import logging

import numpy as np
import pandas as pd

from . import config


log = logging.getLogger(__name__)

KEYS = ["district", "market", "commodity"]
DATE_COL = "arrival_date"
PRICE_COL = "mandi_modal_price"

HORIZON = 5
MIN_OBSERVATIONS = 30
TRAIN_FRACTION = 0.70
MOVING_AVERAGE_WINDOW = 7
SES_ALPHA = 0.30

MODELS = [
    "Naive",
    "Moving Average",
    "Simple Exponential Smoothing",
]


def load_emerging_series(path):
    """Load recent emerging series from the market panel."""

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
        "history_status",
        "reporting_status",
        "series_status",
    ]

    df = pd.read_parquet(path, columns=columns)

    df[DATE_COL] = pd.to_datetime(
        df[DATE_COL], errors="coerce"
    )

    df[PRICE_COL] = pd.to_numeric(
        df[PRICE_COL], errors="coerce"
    )

    df = df[
        (df["observed"] == 1)
        & (df["series_status"] == "EMERGING_CANDIDATE")
    ].copy()

    df = df.dropna(
        subset=[DATE_COL, *KEYS, PRICE_COL]
    )

    df = df[df[PRICE_COL] > 0]

    df = df.sort_values(
        [*KEYS, DATE_COL]
    ).reset_index(drop=True)

    if df.duplicated([DATE_COL, *KEYS]).any():
        raise ValueError(
            "Duplicate observed mandi-day records found."
        )

    return df


def forecast_naive(history, horizon):
    """Repeat the latest observed price."""

    return [float(history[-1])] * horizon


def forecast_moving_average(history, horizon):
    """Recursively forecast using the latest seven observations."""

    values = list(history)
    forecasts = []

    for _ in range(horizon):
        prediction = float(
            np.mean(values[-MOVING_AVERAGE_WINDOW:])
        )

        forecasts.append(prediction)
        values.append(prediction)

    return forecasts


def forecast_ses(history, horizon):
    """Simple exponential smoothing with fixed alpha."""

    level = float(history[0])

    for value in history[1:]:
        level = (
            SES_ALPHA * float(value)
            + (1 - SES_ALPHA) * level
        )

    return [level] * horizon


def generate_forecasts(history):
    """Generate forecasts from all three methods."""

    return {
        "Naive": forecast_naive(history, HORIZON),
        "Moving Average": forecast_moving_average(
            history, HORIZON
        ),
        "Simple Exponential Smoothing": forecast_ses(
            history, HORIZON
        ),
    }


def evaluate_series(group):
    """Evaluate one emerging series at every possible origin."""

    group = group.sort_values(
        DATE_COL
    ).reset_index(drop=True)

    values = group[PRICE_COL].to_numpy(dtype=float)
    dates = pd.to_datetime(group[DATE_COL]).to_numpy()

    n = len(values)

    if n < MIN_OBSERVATIONS:
        return None

    first_origin = max(
        MOVING_AVERAGE_WINDOW,
        int(np.floor(n * TRAIN_FRACTION)),
    )

    last_origin = n - HORIZON

    if first_origin > last_origin:
        return None

    district = group["district"].iloc[0]
    market = group["market"].iloc[0]
    commodity = group["commodity"].iloc[0]

    rows = []

    for origin_position in range(
        first_origin, last_origin + 1
    ):

        history = values[:origin_position]

        forecasts = generate_forecasts(history)

        origin_date = pd.Timestamp(
            dates[origin_position - 1]
        )

        for model_name, predictions in forecasts.items():

            for step in range(1, HORIZON + 1):

                target_position = (
                    origin_position + step - 1
                )

                actual = float(values[target_position])
                predicted = float(predictions[step - 1])

                rows.append({
                    "district": district,
                    "market": market,
                    "commodity": commodity,
                    "model": model_name,
                    "origin_date": origin_date,
                    "forecast_step": step,
                    "target_date": pd.Timestamp(
                        dates[target_position]
                    ),
                    "actual_price": actual,
                    "predicted_price": predicted,
                    "error": actual - predicted,
                    "absolute_error": abs(
                        actual - predicted
                    ),
                    "absolute_percentage_error": (
                        abs(actual - predicted)
                        / abs(actual) * 100
                    ),
                })

    return pd.DataFrame(rows)


def build_summary(predictions):
    """Calculate pooled prediction-level evaluation metrics."""

    summary = []

    for (commodity, model, step), part in predictions.groupby(
        ["commodity", "model", "forecast_step"]
    ):

        errors = (
            part["actual_price"].to_numpy()
            - part["predicted_price"].to_numpy()
        )

        actual = part["actual_price"].to_numpy()

        summary.append({
            "commodity": commodity,
            "model": model,
            "forecast_step": int(step),
            "n_series": int(
                part[KEYS].drop_duplicates().shape[0]
            ),
            "n_predictions": len(part),
            "MAE": float(np.mean(np.abs(errors))),
            "RMSE": float(np.sqrt(np.mean(errors ** 2))),
            "MAPE": float(
                np.mean(np.abs(errors) / np.abs(actual)) * 100
            ),
        })

    return pd.DataFrame(summary).sort_values(
        ["commodity", "forecast_step", "MAE"]
    )


def main():

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s: %(message)s",
    )

    panel_path = (
        config.PROC_DIR / "market_panel.parquet"
    )

    output_dir = config.OUTPUT_DIR / "metrics"
    forecast_dir = config.OUTPUT_DIR / "forecasts"

    output_dir.mkdir(parents=True, exist_ok=True)
    forecast_dir.mkdir(parents=True, exist_ok=True)

    log.info("Loading emerging mandi series.")

    df = load_emerging_series(panel_path)

    groups = list(
        df.groupby(KEYS, sort=True, observed=True)
    )

    log.info(
        "Emerging candidate series loaded: %s",
        len(groups),
    )

    log.info(
        "Observed price rows: %s",
        f"{len(df):,}",
    )

    all_predictions = []
    skipped = 0

    for key, group in groups:

        log.info(
            "Evaluating %s | %s | %s",
            key[0], key[1], key[2],
        )

        result = evaluate_series(group)

        if result is None or result.empty:
            skipped += 1
            continue

        all_predictions.append(result)

    if not all_predictions:
        raise RuntimeError(
            "No emerging series could be evaluated."
        )

    predictions = pd.concat(
        all_predictions, ignore_index=True
    )

    summary = build_summary(predictions)

    predictions_path = (
        forecast_dir / "emerging_backtest_predictions.csv"
    )

    summary_path = (
        output_dir / "emerging_evaluation_summary.csv"
    )

    predictions.to_csv(
        predictions_path, index=False
    )

    summary.to_csv(
        summary_path, index=False
    )

    log.info("EMERGING SERIES EVALUATION COMPLETE")
    log.info("Series evaluated: %s", len(all_predictions))
    log.info("Series skipped: %s", skipped)
    log.info("Backtest predictions: %s", predictions_path)
    log.info("Evaluation summary: %s", summary_path)

    print("\nEMERGING SERIES EVALUATION SUMMARY")
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
