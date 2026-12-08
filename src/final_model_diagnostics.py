from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "integrated_final_test"

series = pd.read_csv(OUT / "series_test_metrics.csv")
pred = pd.read_csv(OUT / "final_test_predictions.csv")

series["market"] = series["market"].fillna("__DISTRICT__")

wide = series.pivot_table(
    index=["level", "district", "commodity", "market"],
    columns="model",
    values="MAE"
).reset_index()

print("\n" + "=" * 75)
print("COMMODITY-SPECIFIC SERIES WIN RATES: LR VS NAIVE")
print("=" * 75)

records = []

for (level, commodity), group in wide.groupby(["level", "commodity"]):
    valid = group[["LINEAR_REGRESSION", "NAIVE"]].dropna()

    records.append({
        "level": level,
        "commodity": commodity,
        "series_compared": len(valid),
        "LR_wins_pct": (
            (valid["LINEAR_REGRESSION"] < valid["NAIVE"]).mean() * 100
        ),
        "LR_ties_pct": (
            (valid["LINEAR_REGRESSION"] == valid["NAIVE"]).mean() * 100
        ),
        "LR_mean_series_MAE": valid["LINEAR_REGRESSION"].mean(),
        "Naive_mean_series_MAE": valid["NAIVE"].mean(),
    })

win = pd.DataFrame(records)
print(win.round(2).to_string(index=False))
win.to_csv(OUT / "commodity_series_win_rates.csv", index=False)

print("\n" + "=" * 75)
print("MAE BY FORECAST STEP")
print("=" * 75)

step = (
    pred[pred["model"].isin([
        "LINEAR_REGRESSION",
        "NAIVE",
        "SEASONAL_NAIVE_7"
    ])]
    .groupby(["level", "commodity", "forecast_step", "model"])
    .agg(
        n_predictions=("absolute_error", "size"),
        MAE=("absolute_error", "mean"),
        RMSE=("squared_error", lambda x: (x.mean()) ** 0.5),
    )
    .reset_index()
)

print(step.round(2).to_string(index=False))
step.to_csv(OUT / "forecast_step_metrics.csv", index=False)

print("\nSaved both reports in:", OUT)
