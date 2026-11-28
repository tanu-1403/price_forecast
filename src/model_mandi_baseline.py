
"""
Mandi-level baseline forecasting
--------------------------------
Forecasts Wheat and Maize mandi prices for:
    1. Next calendar day
    2. Next 7 calendar days

Targets:
    - mandi_min_price
    - mandi_max_price
    - mandi_modal_price

Models:
    - Naive
    - Seasonal Naive (7-day)
    - Linear Regression

Forecasts are generated using information available
up to the forecast origin date only.
"""

from pathlib import Path

import numpy as np
import pandas as pd


# --------------------------------------------------
# 1. PATHS AND SETTINGS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = PROJECT_ROOT / "data" / "processed" / "market_daily.csv"

OUTPUT_DIR = PROJECT_ROOT / "reports" / "models"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

COMMODITIES = ["WHEAT", "MAIZE"]

TARGETS = {
    "minimum": "mandi_min_price",
    "maximum": "mandi_max_price",
    "modal": "mandi_modal_price",
}

HORIZONS = [1, 7]

MIN_TRAINING_OBSERVATIONS = 30


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

def load_data():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    required_columns = [
        "arrival_date",
        "district",
        "market",
        "commodity",
        *TARGETS.values(),
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            "The input file is missing these columns: "
            f"{missing}\n"
            "Please check data/processed/market_daily.csv. "
            "Minimum and maximum prices must be available "
            "in the source data before they can be forecast."
        )

    df["arrival_date"] = pd.to_datetime(
        df["arrival_date"], errors="coerce"
    )

    df["commodity"] = (
        df["commodity"].astype(str).str.upper().str.strip()
    )

    df["market"] = (
        df["market"].astype(str).str.strip()
    )

    df["district"] = (
        df["district"].astype(str).str.strip()
    )

    for col in TARGETS.values():
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(
        subset=["arrival_date", "market", "commodity"]
    )

    df = df[df["commodity"].isin(COMMODITIES)]

    return df


# --------------------------------------------------
# 3. FEATURE GENERATION
# --------------------------------------------------


def get_features(series, origin_date):

    available = series.loc[
        series.index <= origin_date
    ].dropna()

    if len(available) == 0:
        return None

    values = available.values

    latest = values[-1]

    last_7 = values[-7:]
    last_30 = values[-30:]

    features = [
        latest,
        np.mean(last_7),
        np.std(last_7),
        np.mean(last_30),
        np.std(last_30),
        len(available),
        (origin_date - available.index[-1]).days,
        origin_date.day,
        origin_date.month,
        origin_date.day_of_week,  # Updated line
    ]

    return np.array(features, dtype=float)



FEATURE_NAMES = [
    "last_price",
    "mean_7",
    "std_7",
    "mean_30",
    "std_30",
    "observations",
    "days_since_last_report",
    "day",
    "month",
    "day_of_week",
]


# --------------------------------------------------
# 4. BASELINE MODELS
# --------------------------------------------------

def naive_prediction(series, origin_date):

    available = series.loc[
        series.index <= origin_date
    ].dropna()

    if available.empty:
        return np.nan

    return float(available.iloc[-1])


def seasonal_naive_prediction(series, target_date):

    reference_date = target_date - pd.Timedelta(days=7)

    available = series.loc[
        series.index <= reference_date
    ].dropna()

    if available.empty:
        return np.nan

    return float(available.iloc[-1])


def fit_linear_regression(X, y):

    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)

    X_with_intercept = np.column_stack(
        [np.ones(len(X)), X]
    )

    coefficients, *_ = np.linalg.lstsq(
        X_with_intercept, y, rcond=None
    )

    return coefficients


def predict_linear_regression(coefficients, features):

    if features is None:
        return np.nan

    X = np.concatenate([[1.0], features])

    return float(np.dot(X, coefficients))


# --------------------------------------------------
# 5. CREATE SUPERVISED DATA
# --------------------------------------------------

def create_supervised_data(series, horizon):

    rows = []

    for target_date, actual in series.dropna().items():

        origin_date = (
            target_date - pd.Timedelta(days=horizon)
        )

        features = get_features(series, origin_date)

        if features is None:
            continue

        rows.append({
            "target_date": target_date,
            "origin_date": origin_date,
            "actual": float(actual),
            "features": features,
        })

    return rows


# --------------------------------------------------
# 6. EVALUATION METRICS
# --------------------------------------------------

def calculate_metrics(actual, predicted):

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    valid = (
        np.isfinite(actual)
        & np.isfinite(predicted)
    )

    actual = actual[valid]
    predicted = predicted[valid]

    if len(actual) == 0:
        return {
            "MAE": np.nan,
            "RMSE": np.nan,
            "MAPE": np.nan,
            "observations": 0,
        }

    errors = actual - predicted

    mae = np.mean(np.abs(errors))
    rmse = np.sqrt(np.mean(errors ** 2))

    nonzero = actual != 0

    if nonzero.any():
        mape = np.mean(
            np.abs(errors[nonzero] / actual[nonzero])
        ) * 100
    else:
        mape = np.nan

    return {
        "MAE": mae,
        "RMSE": rmse,
        "MAPE": mape,
        "observations": len(actual),
    }


# --------------------------------------------------
# 7. BACKTESTING
# --------------------------------------------------

def backtest_series(series, horizon):

    rows = create_supervised_data(series, horizon)

    if len(rows) <= MIN_TRAINING_OBSERVATIONS:
        return [], []

    split = int(len(rows) * 0.80)

    train_rows = rows[:split]
    test_rows = rows[split:]

    if len(train_rows) < MIN_TRAINING_OBSERVATIONS:
        return [], []

    X_train = np.array([
        row["features"] for row in train_rows
    ])

    y_train = np.array([
        row["actual"] for row in train_rows
    ])

    coefficients = fit_linear_regression(
        X_train, y_train
    )

    predictions = []
    actual_values = []

    for row in test_rows:

        target_date = row["target_date"]
        origin_date = row["origin_date"]

        actual = row["actual"]

        naive = naive_prediction(
            series, origin_date
        )

        seasonal = seasonal_naive_prediction(
            series, target_date
        )

        features = get_features(
            series, origin_date
        )

        linear = predict_linear_regression(
            coefficients, features
        )

        model_predictions = {
            "Naive": naive,
            "Seasonal_Naive": seasonal,
            "Linear_Regression": linear,
        }

        actual_values.append(actual)

        for model_name, prediction in model_predictions.items():

            predictions.append({
                "target_date": target_date,
                "origin_date": origin_date,
                "horizon_days": horizon,
                "model": model_name,
                "actual": actual,
                "predicted": prediction,
                "error": actual - prediction
                if np.isfinite(prediction)
                else np.nan,
            })

    metrics = []

    prediction_df = pd.DataFrame(predictions)

    for model_name, group in prediction_df.groupby("model"):

        result = calculate_metrics(
            group["actual"],
            group["predicted"],
        )

        metrics.append({
            "horizon_days": horizon,
            "model": model_name,
            **result,
        })

    return predictions, metrics


# --------------------------------------------------
# 8. FUTURE FORECASTS
# --------------------------------------------------

def forecast_future(series, horizon):

    series = series.dropna().sort_index()

    if len(series) < MIN_TRAINING_OBSERVATIONS:
        return []

    last_date = series.index.max()

    target_date = (
        last_date + pd.Timedelta(days=horizon)
    )

    features = get_features(series, last_date)

    rows = create_supervised_data(series, horizon)

    if len(rows) < MIN_TRAINING_OBSERVATIONS:
        return []

    X = np.array([
        row["features"] for row in rows
    ])

    y = np.array([
        row["actual"] for row in rows
    ])

    coefficients = fit_linear_regression(X, y)

    predictions = {
        "Naive": naive_prediction(series, last_date),
        "Seasonal_Naive": seasonal_naive_prediction(
            series, target_date
        ),
        "Linear_Regression": predict_linear_regression(
            coefficients, features
        ),
    }

    output = []

    for model_name, prediction in predictions.items():

        output.append({
            "forecast_origin": last_date,
            "target_date": target_date,
            "horizon_days": horizon,
            "model": model_name,
            "forecast": prediction,
        })

    return output


# --------------------------------------------------
# 9. MAIN MODELLING PROCESS
# --------------------------------------------------

def main():

    df = load_data()

    all_metrics = []
    all_backtests = []
    all_forecasts = []

    grouping_columns = [
        "district",
        "market",
        "commodity",
    ]

    for keys, group in df.groupby(grouping_columns):

        district, market, commodity = keys

        for target_name, target_column in TARGETS.items():

            series = (
                group.groupby("arrival_date")[target_column]
                .mean()
                .sort_index()
            )

            series = series[
                np.isfinite(series)
            ]

            if len(series) < MIN_TRAINING_OBSERVATIONS:
                continue

            for horizon in HORIZONS:

                predictions, metrics = backtest_series(
                    series, horizon
                )

                for row in predictions:
                    all_backtests.append({
                        "district": district,
                        "market": market,
                        "commodity": commodity,
                        "target": target_name,
                        **row,
                    })

                for row in metrics:
                    all_metrics.append({
                        "district": district,
                        "market": market,
                        "commodity": commodity,
                        "target": target_name,
                        **row,
                    })

                forecasts = forecast_future(
                    series, horizon
                )

                for row in forecasts:
                    all_forecasts.append({
                        "district": district,
                        "market": market,
                        "commodity": commodity,
                        "target": target_name,
                        **row,
                    })

    # Save outputs

    pd.DataFrame(all_metrics).to_csv(
        OUTPUT_DIR / "mandi_baseline_metrics.csv",
        index=False,
    )

    pd.DataFrame(all_backtests).to_csv(
        OUTPUT_DIR / "mandi_baseline_backtest.csv",
        index=False,
    )

    pd.DataFrame(all_forecasts).to_csv(
        OUTPUT_DIR / "mandi_baseline_forecasts.csv",
        index=False,
    )

    print("\nMandi-level baseline modelling completed.")

    print(f"Metrics: {OUTPUT_DIR / 'mandi_baseline_metrics.csv'}")
    print(f"Backtest: {OUTPUT_DIR / 'mandi_baseline_backtest.csv'}")
    print(f"Forecasts: {OUTPUT_DIR / 'mandi_baseline_forecasts.csv'}")


if __name__ == "__main__":
    main()
