from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "integrated_final_test"

df = pd.read_csv(OUT / "series_test_metrics.csv")

# Preserve district rows when pivoting.
df["market"] = df["market"].fillna("__DISTRICT__")

comparison = df.pivot_table(
    index=["level", "district", "commodity", "market"],
    columns="model",
    values="MAE"
).reset_index()

records = []

for level in ["MARKET", "DISTRICT"]:
    subset = comparison[comparison["level"] == level]

    for model in [
        "LINEAR_REGRESSION",
        "SEASONAL_NAIVE_7",
        "SELECTED_MODEL",
    ]:
        for benchmark in ["NAIVE", "LINEAR_REGRESSION"]:
            if model == benchmark:
                continue

            if model not in subset.columns or benchmark not in subset.columns:
                continue

            valid = subset[[model, benchmark]].dropna()

            records.append({
                "level": level,
                "model": model,
                "benchmark": benchmark,
                "series_compared": len(valid),
                "win_rate_pct": (
                    (valid[model] < valid[benchmark]).mean() * 100
                    if len(valid) else float("nan")
                ),
                "tie_rate_pct": (
                    (valid[model] == valid[benchmark]).mean() * 100
                    if len(valid) else float("nan")
                ),
            })

result = pd.DataFrame(records)
result.to_csv(OUT / "corrected_series_win_rates.csv", index=False)

print("\nCORRECTED SERIES-LEVEL WIN RATES")
print(result.round(2).to_string(index=False))
print("\nSaved:", OUT / "corrected_series_win_rates.csv")
