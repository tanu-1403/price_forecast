
"""
Baseline forecasting models for Maharashtra Wheat and Maize prices.

Models:
1. Naive
2. Seasonal Naive (7-day lag)
3. Linear Regression

Evaluation:
- Chronological 80:20 train-test split
- MAE, RMSE and MAPE
- One-day-ahead predictions
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src import config


# --------------------------------------------------
# 1. SETTINGS
# --------------------------------------------------

COMMODITY = "WHEAT"       # Change to "MAIZE" when required
TEST_SIZE = 0.20          # Last 20% observations used for testing
MIN_OBSERVATIONS = 365    # Minimum observations required

OUTPUT_DIR = config.OUTPUT_DIR
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

def load_data():

    file_path = config.DISTRICT_PANEL

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}\n"
            "Run the data pipeline first."
        )

    df = pd.read_csv(
        file_path,
        parse_dates=["arrival_date"]
    )

    df = df[df["commodity"] == COMMODITY].copy()

    df = df.sort_values(
        ["district", "arrival_date"]
    )

    print("\nDataset loaded successfully.")
    print("Commodity:", COMMODITY)
    print("Number of districts:", df["district"].nunique())

    return df


# --------------------------------------------------
# 3. CREATE TIME-SERIES FEATURES
# --------------------------------------------------

def create_features(series):

    data = pd.DataFrame(index=series.index)

    # Previous prices
    data["lag_1"] = series.shift(1)
    data["lag_7"] = series.shift(7)
    data["lag_14"] = series.shift(14)
    data["lag_30"] = series.shift(30)

    # Rolling averages using only past observations
    data["rolling_mean_7"] = (
        series.shift(1).rolling(window=7).mean()
    )

    data["rolling_mean_30"] = (
        series.shift(1).rolling(window=30).mean()
    )

    # Target: price on the current date
    data["target"] = series

    # Remove rows where features or target are unavailable
    data = data.dropna()

    return data


# --------------------------------------------------
# 4. EVALUATION METRICS
# --------------------------------------------------

def calculate_metrics(actual, predicted):

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    # Avoid division by zero
    non_zero = actual != 0

    if non_zero.sum() > 0:
        mape = np.mean(
            np.abs(
                (actual[non_zero] - predicted[non_zero])
                / actual[non_zero]
            )
        ) * 100
    else:
        mape = np.nan

    return {
        "MAE": mae,
        "RMSE": rmse,
        "MAPE": mape
    }


# --------------------------------------------------
# 5. MODEL TRAINING AND TESTING
# --------------------------------------------------

def model_district(district_df, district_name):

    # Keep only actual observed prices.
    # Missing calendar days are NOT filled.
    observed = district_df[
        district_df["observed"] == 1
    ].copy()

    series = (
        observed
        .set_index("arrival_date")["district_modal_price"]
        .sort_index()
        .astype(float)
    )

    series = series[~series.index.duplicated(keep="last")]

    if len(series) < MIN_OBSERVATIONS:
        print(f"Skipping {district_name}: insufficient data.")
        return None, None

    # Create lagged features
    data = create_features(series)

    if len(data) < MIN_OBSERVATIONS:
        print(f"Skipping {district_name}: insufficient feature data.")
        return None, None

    # Chronological split: no random shuffling
    split_index = int(len(data) * (1 - TEST_SIZE))

    train = data.iloc[:split_index]
    test = data.iloc[split_index:]

    if len(train) == 0 or len(test) == 0:
        return None, None

    X_train = train.drop(columns=["target"])
    y_train = train["target"]

    X_test = test.drop(columns=["target"])
    y_test = test["target"]

    # ----------------------------------------------
    # Model 1: Naive
    # ----------------------------------------------

    naive_predictions = test["lag_1"]

    # ----------------------------------------------
    # Model 2: Seasonal Naive
    # ----------------------------------------------

    seasonal_predictions = test["lag_7"]

    # ----------------------------------------------
    # Model 3: Linear Regression
    # ----------------------------------------------

    linear_model = LinearRegression()

    linear_model.fit(X_train, y_train)

    linear_predictions = linear_model.predict(X_test)

    # ----------------------------------------------
    # Calculate metrics
    # ----------------------------------------------

    model_predictions = {
        "Naive": naive_predictions,
        "Seasonal Naive": seasonal_predictions,
        "Linear Regression": pd.Series(
            linear_predictions,
            index=y_test.index
        )
    }

    results = []

    for model_name, predictions in model_predictions.items():

        metrics = calculate_metrics(
            y_test,
            predictions
        )

        results.append({
            "District": district_name,
            "Commodity": COMMODITY,
            "Model": model_name,
            "MAE": metrics["MAE"],
            "RMSE": metrics["RMSE"],
            "MAPE": metrics["MAPE"]
        })

    # ----------------------------------------------
    # Store test predictions
    # ----------------------------------------------

    predictions_df = pd.DataFrame({
        "date": y_test.index,
        "district": district_name,
        "commodity": COMMODITY,
        "actual_price": y_test.values,
        "naive_prediction": naive_predictions.values,
        "seasonal_naive_prediction": seasonal_predictions.values,
        "linear_regression_prediction": linear_predictions
    })

    return results, predictions_df


# --------------------------------------------------
# 6. RUN MODELS FOR ALL DISTRICTS
# --------------------------------------------------

def main():

    df = load_data()

    all_results = []
    all_predictions = []

    districts = sorted(df["district"].dropna().unique())

    for district in districts:

        district_df = df[
            df["district"] == district
        ].copy()

        print(f"\nProcessing district: {district}")

        results, predictions = model_district(
            district_df,
            district
        )

        if results is not None:

            all_results.extend(results)
            all_predictions.append(predictions)

    if not all_results:
        print("\nNo districts had sufficient data for modelling.")
        return

    # ----------------------------------------------
    # Save model comparison results
    # ----------------------------------------------

    results_df = pd.DataFrame(all_results)

    results_path = OUTPUT_DIR / f"{COMMODITY.lower()}_baseline_metrics.csv"

    results_df.to_csv(results_path, index=False)

    # ----------------------------------------------
    # Save predictions
    # ----------------------------------------------

    predictions_df = pd.concat(
        all_predictions,
        ignore_index=True
    )

    predictions_path = OUTPUT_DIR / f"{COMMODITY.lower()}_baseline_predictions.csv"

    predictions_df.to_csv(
        predictions_path,
        index=False
    )

    # ----------------------------------------------
    # Overall model comparison
    # ----------------------------------------------

    summary = (
        results_df
        .groupby("Model")[["MAE", "RMSE", "MAPE"]]
        .mean()
        .sort_values("RMSE")
    )

    print("\n------------------------------------")
    print("OVERALL BASELINE MODEL COMPARISON")
    print("------------------------------------")

    print(summary.round(3))

    # ----------------------------------------------
    # Plot model comparison
    # ----------------------------------------------

    summary["RMSE"].plot(
        kind="bar",
        figsize=(9, 5)
    )

    plt.title(f"{COMMODITY} - Baseline Model Comparison")
    plt.xlabel("Forecasting Model")
    plt.ylabel("Average RMSE")
    plt.xticks(rotation=0)
    plt.tight_layout()

    plot_path = OUTPUT_DIR / f"{COMMODITY.lower()}_baseline_comparison.png"

    plt.savefig(plot_path, dpi=300)
    plt.show()

    print("\nFiles saved successfully:")
    print(results_path)
    print(predictions_path)
    print(plot_path)


# --------------------------------------------------
# 7. EXECUTION
# --------------------------------------------------

if __name__ == "__main__":
    main()
