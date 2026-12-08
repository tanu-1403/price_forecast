# Maharashtra Mandi Price Forecasting

A forecasting pipeline for daily **Wheat and Maize mandi prices in Maharashtra**, with forecasts at both market (mandi) and district levels. Prices are measured in **₹ per quintal**.

## Current project status

- Integrated data covers **1 January 2015 to 1 December 2026**.
- Market dataset: **360,352 observations across 1,246 series**.
- District dataset: **134,490 observations across 65 series**.
- Forecast horizon: **5 upcoming reporting observations** (not calendar days).
- Latest integrated data includes historical records, official data.gov.in gap data and mapped AGMARKNET live observations.

## Data sources

1. **Historical data:** AGMARKNET daily price data, using a third-party Hugging Face copy.
2. **Gap data:** Official data.gov.in variety-wise daily market prices.
3. **Recent data:** AGMARKNET live market-price API.

Variety-level modal prices are averaged to create a mandi-day price. District-day prices are then calculated as the equal-weight mean of reporting mandi-day prices. Missing reporting days are not filled with artificial prices.

## Forecasting approach

- **Linear Regression** uses lagged prices (1, 2, 3, 7, 14 and 30 observations) and rolling means (7, 14 and 30 observations).
- **Naive forecasting** is used as a fallback when a trained Linear Regression model is unavailable.
- **Seasonal Naive (7)** is retained as a benchmark.
- Models are evaluated using expanding-window backtesting. The final 20% of each eligible series is held out for final testing.
- A series needs at least **365 observations** to qualify for Linear Regression training. Production forecasts require at least 30 observations.

## Final test performance

Linear Regression results on the held-out test data:

| Forecast level | Commodity | MAE (₹/quintal) | RMSE (₹/quintal) | MAPE |
|---|---:|---:|---:|---:|
| Market | Maize | 141.18 | 258.61 | 6.70% |
| Market | Wheat | 135.47 | 214.42 | 5.17% |
| District | Maize | 113.17 | 185.58 | 5.29% |
| District | Wheat | 141.21 | 249.35 | 4.98% |

Linear Regression achieved a lower aggregate MAE than the Naive benchmark in all four level/commodity groups. These are historical test results, not a guarantee of future accuracy.

## Setup

Run commands from the project root:

```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Main workflow

Run the stages in order when rebuilding the pipeline:

```powershell
# Build the historical + official gap dataset
python -m src.integrate_gap

# Add approved, mapped AGMARKNET live observations
python -m src.integrate_live

# Train forecasting models and generate backtest metrics
python -m src.train_integrated_models

# Select models using the validation period
python -m src.select_integrated_models

# Evaluate models on the untouched final test period
python -m src.evaluate_integrated_final_test

# Generate production forecasts using the saved model artifacts
python -m src.forecast_integrated
```

The live collection and aggregation scripts are separate:

```powershell
python -m src.run_live_collection
python -m src.aggregate_live
```

Live collection requires the market inventory and a working AGMARKNET connection. Do not rerun data collection or model training unless the underlying data or model needs updating.

## Key outputs

| Location | Contents |
|---|---|
| `data/processed/integrated_v2_live/` | Final integrated market and district datasets |
| `output/integrated_model_training/models/` | Saved Linear Regression model files |
| `output/integrated_model_training/metrics/` | Backtest metrics and model comparisons |
| `output/integrated_model_selection/` | Validation-based model selections |
| `output/integrated_final_test/` | Final test predictions and evaluation metrics |
| `output/production_forecasts/` | Production forecasts and run metadata |

Main production file: `output/production_forecasts/integrated_forecasts.csv`.

## Important notes

- Forecast steps represent the next **reporting observations**, not the next five calendar days.
- A forecast can be generated using a fallback model when a trained Linear Regression model is unavailable.
- Check each series' last observation date before using its forecast. Old or sparse series may not reflect current market conditions.
- MAE and RMSE are price errors; MAPE is a percentage error. None should be described as a guaranteed “accuracy” percentage.
