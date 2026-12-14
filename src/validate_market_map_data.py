
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FILE = ROOT / "output/market_map/market_map_forecasts_long.csv"

df = pd.read_csv(FILE)

# One record per market-commodity series
series = df.drop_duplicates(
    ["district", "market", "commodity"]
).copy()

print("\n1. SERIES COUNTS")
print("Total:", len(series))
print("\nFreshness:")
print(series["freshness_status"].value_counts(dropna=False))

print("\n2. COORDINATE COVERAGE BY COMMODITY")
print(pd.crosstab(
    series["commodity"],
    series["coordinate_available"],
    margins=True
))

print("\n3. ACTUAL DATE MISMATCHES")
mismatch = series[
    series["actual_date_matches_forecast"].astype(str).str.lower() == "false"
]

print("Mismatch series:", len(mismatch))
print(
    mismatch[
        [
            "district", "market", "commodity",
            "actual_date", "last_observation_date",
            "actual_price", "last_actual_price",
            "freshness_status", "model_used"
        ]
    ].head(30).to_string(index=False)
)

print("\n4. COORDINATE COVERAGE BY REVIEW STATUS")
print(series["review_status"].value_counts(dropna=False))

print("\n5. FORECAST STEP VALIDATION")
print(df.groupby(["district", "market", "commodity"])["forecast_step"]
      .nunique().value_counts().sort_index())

print("\n6. DUPLICATE FORECAST KEYS")
keys = ["district", "market", "commodity", "forecast_step"]
print("Duplicate rows:", df.duplicated(keys).sum())

print("\nVALIDATION COMPLETED")
