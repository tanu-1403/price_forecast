
"""
Baseline Model Evaluation and Diagnostic Analysis

Uses:
1. wheat_baseline_metrics.csv
2. wheat_baseline_predictions.csv

Analyses:
- District-wise model performance
- Best and worst performing districts
- Actual vs predicted prices
- Residual analysis
- Monthly forecasting performance
- Overall model comparison

All outputs are saved in the output folder.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src import config


# --------------------------------------------------
# 1. SETTINGS
# --------------------------------------------------

COMMODITY = "wheat"

OUTPUT_DIR = config.OUTPUT_DIR
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

METRICS_FILE = OUTPUT_DIR / f"{COMMODITY}_baseline_metrics.csv"
PREDICTIONS_FILE = OUTPUT_DIR / f"{COMMODITY}_baseline_predictions.csv"


# --------------------------------------------------
# 2. LOAD FILES
# --------------------------------------------------

def load_files():

    if not METRICS_FILE.exists():
        raise FileNotFoundError(METRICS_FILE)

    if not PREDICTIONS_FILE.exists():
        raise FileNotFoundError(PREDICTIONS_FILE)

    metrics = pd.read_csv(METRICS_FILE)

    predictions = pd.read_csv(
        PREDICTIONS_FILE,
        parse_dates=["date"]
    )

    print("\nFiles loaded successfully.")

    print("Metrics shape:", metrics.shape)
    print("Predictions shape:", predictions.shape)

    print("\nAvailable prediction columns:")
    print(predictions.columns.tolist())

    return metrics, predictions


# --------------------------------------------------
# 3. DISTRICT-WISE MODEL COMPARISON
# --------------------------------------------------

def district_comparison(metrics):

    district_summary = (
        metrics
        .pivot_table(
            index="District",
            columns="Model",
            values="RMSE"
        )
    )

    district_summary = district_summary.sort_values(
        "Linear Regression",
        ascending=True
    )

    district_summary.to_csv(
        OUTPUT_DIR / f"{COMMODITY}_district_rmse_comparison.csv"
    )

    print("\nTOP 10 DISTRICTS - LINEAR REGRESSION")
    print(district_summary.head(10).round(2))

    print("\nBOTTOM 10 DISTRICTS - LINEAR REGRESSION")
    print(district_summary.tail(10).round(2))

    # Plot district-wise RMSE
    district_summary.plot(
        kind="bar",
        figsize=(14, 6)
    )

    plt.title("District-wise RMSE Comparison")
    plt.xlabel("District")
    plt.ylabel("RMSE")
    plt.xticks(rotation=60, ha="right")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / f"{COMMODITY}_district_rmse.png",
        dpi=300
    )

    plt.close()

    return district_summary


# --------------------------------------------------
# 4. OVERALL PREDICTION PERFORMANCE
# --------------------------------------------------

def overall_prediction_metrics(predictions):

    model_columns = {
        "Naive": "naive_prediction",
        "Seasonal Naive": "seasonal_naive_prediction",
        "Linear Regression": "linear_regression_prediction"
    }

    actual = predictions["actual_price"]

    results = []

    for model_name, column in model_columns.items():

        predicted = predictions[column]

        errors = actual - predicted

        mae = np.mean(np.abs(errors))

        rmse = np.sqrt(np.mean(errors ** 2))

        non_zero = actual != 0

        mape = (
            np.mean(
                np.abs(
                    errors[non_zero] / actual[non_zero]
                )
            ) * 100
            if non_zero.any()
            else np.nan
        )

        results.append({
            "Model": model_name,
            "MAE": mae,
            "RMSE": rmse,
            "MAPE": mape
        })

    overall = pd.DataFrame(results)

    overall.to_csv(
        OUTPUT_DIR / f"{COMMODITY}_overall_row_metrics.csv",
        index=False
    )

    print("\nOVERALL ROW-WEIGHTED PERFORMANCE")
    print(overall.round(3).to_string(index=False))

    return overall


# --------------------------------------------------
# 5. SELECT A DISTRICT FOR VISUAL ANALYSIS
# --------------------------------------------------

def select_district(predictions):

    counts = (
        predictions["district"]
        .value_counts()
    )

    selected = counts.index[0]

    print("\nSelected district for detailed analysis:", selected)

    return selected


# --------------------------------------------------
# 6. ACTUAL VS PREDICTED PRICES
# --------------------------------------------------

def plot_actual_vs_predicted(predictions, district):

    data = predictions[
        predictions["district"] == district
    ].sort_values("date")

    plt.figure(figsize=(14, 6))

    plt.plot(
        data["date"],
        data["actual_price"],
        label="Actual Price",
        linewidth=2
    )

    plt.plot(
        data["date"],
        data["linear_regression_prediction"],
        label="Linear Regression",
        alpha=0.8
    )

    plt.plot(
        data["date"],
        data["naive_prediction"],
        label="Naive",
        alpha=0.6
    )

    plt.title(f"{COMMODITY.upper()} - Actual vs Predicted: {district}")

    plt.xlabel("Date")
    plt.ylabel("Price")

    plt.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / f"{COMMODITY}_actual_vs_predicted.png",
        dpi=300
    )

    plt.close()


# --------------------------------------------------
# 7. RESIDUAL ANALYSIS
# --------------------------------------------------

def residual_analysis(predictions, district):

    data = predictions[
        predictions["district"] == district
    ].copy()

    data["residual"] = (
        data["actual_price"]
        - data["linear_regression_prediction"]
    )

    # Residual distribution
    plt.figure(figsize=(9, 5))

    plt.hist(
        data["residual"],
        bins=30,
        edgecolor="black"
    )

    plt.axvline(
        0,
        linestyle="--",
        label="Zero Error"
    )

    plt.title(f"Residual Distribution - {district}")
    plt.xlabel("Residual (Actual - Predicted)")
    plt.ylabel("Frequency")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / f"{COMMODITY}_residual_distribution.png",
        dpi=300
    )

    plt.close()

    # Residuals over time
    plt.figure(figsize=(14, 5))

    plt.plot(
        data["date"],
        data["residual"]
    )

    plt.axhline(0, linestyle="--")

    plt.title(f"Residuals Over Time - {district}")
    plt.xlabel("Date")
    plt.ylabel("Residual")

    plt.xticks(rotation=45)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / f"{COMMODITY}_residuals_over_time.png",
        dpi=300
    )

    plt.close()

    # Residuals against predicted prices
    plt.figure(figsize=(9, 5))

    plt.scatter(
        data["linear_regression_prediction"],
        data["residual"],
        alpha=0.5
    )

    plt.axhline(0, linestyle="--")

    plt.title(f"Residuals vs Predicted Price - {district}")
    plt.xlabel("Predicted Price")
    plt.ylabel("Residual")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / f"{COMMODITY}_residuals_vs_predicted.png",
        dpi=300
    )

    plt.close()

    print("\nRESIDUAL STATISTICS:", district)

    print(data["residual"].describe().round(3))


# --------------------------------------------------
# 8. MONTHLY MODEL PERFORMANCE
# --------------------------------------------------

def monthly_performance(predictions):

    data = predictions.copy()

    data["month"] = data["date"].dt.to_period("M").astype(str)

    model_columns = {
        "Naive": "naive_prediction",
        "Seasonal Naive": "seasonal_naive_prediction",
        "Linear Regression": "linear_regression_prediction"
    }

    monthly_results = []

    for model_name, column in model_columns.items():

        data["absolute_error"] = np.abs(
            data["actual_price"] - data[column]
        )

        data["squared_error"] = (
            data["actual_price"] - data[column]
        ) ** 2

        grouped = data.groupby("month").agg(
            MAE=("absolute_error", "mean"),
            MSE=("squared_error", "mean")
        )

        grouped["RMSE"] = np.sqrt(grouped["MSE"])

        for month, row in grouped.iterrows():

            monthly_results.append({
                "Month": month,
                "Model": model_name,
                "MAE": row["MAE"],
                "RMSE": row["RMSE"]
            })

    monthly_df = pd.DataFrame(monthly_results)

    monthly_df.to_csv(
        OUTPUT_DIR / f"{COMMODITY}_monthly_performance.csv",
        index=False
    )

    monthly_pivot = monthly_df.pivot(
        index="Month",
        columns="Model",
        values="RMSE"
    )

    monthly_pivot.plot(
        figsize=(14, 6)
    )

    plt.title("Monthly RMSE Comparison")
    plt.xlabel("Month")
    plt.ylabel("RMSE")
    plt.xticks(rotation=60)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / f"{COMMODITY}_monthly_rmse.png",
        dpi=300
    )

    plt.close()

    print("\nMonthly performance saved.")

    return monthly_df


# --------------------------------------------------
# 9. MAIN EXECUTION
# --------------------------------------------------

def main():

    metrics, predictions = load_files()

    # Check for missing values
    print("\nMissing prediction values:")
    print(predictions.isna().sum())

    # District comparison
    district_comparison(metrics)

    # Overall performance across all prediction rows
    overall_prediction_metrics(predictions)

    # Select a district for detailed analysis
    district = select_district(predictions)

    # Actual vs predicted
    plot_actual_vs_predicted(
        predictions,
        district
    )

    # Residual analysis
    residual_analysis(
        predictions,
        district
    )

    # Monthly performance
    monthly_performance(predictions)

    print("\n" + "=" * 55)
    print("BASELINE EVALUATION COMPLETED")
    print("=" * 55)

    print("\nOutputs saved in:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
