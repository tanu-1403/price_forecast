
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

forecast_file = ROOT / "output/production_forecasts/integrated_forecasts.csv"
market_file = ROOT / "data/processed/integrated_v2_live/integrated_market_daily.parquet"
map_file = ROOT / "output/market_map/market_map_forecasts_long.csv"

forecast = pd.read_csv(forecast_file)
actual = pd.read_parquet(market_file)
map_df = pd.read_csv(map_file)

keys = ["district", "market", "commodity"]

for df in [forecast, actual, map_df]:
    for col in keys:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()

forecast = forecast[forecast["level"] == "MARKET"].copy()

# Compare series counts using both definitions.
print("\n1. SERIES COUNTS")
print("Forecast: district + market + commodity:",
      forecast[keys].drop_duplicates().shape[0])
print("Forecast: market + commodity:",
      forecast[["market", "commodity"]].drop_duplicates().shape[0])
print("Map: district + market + commodity:",
      map_df[keys].drop_duplicates().shape[0])
print("Map: market + commodity:",
      map_df[["market", "commodity"]].drop_duplicates().shape[0])

# One forecast record per series.
f = forecast.sort_values("forecast_step").drop_duplicates(keys)

# Latest positive actual observation per exact series.
actual["arrival_date"] = pd.to_datetime(actual["arrival_date"])
actual["mandi_modal_price"] = pd.to_numeric(
    actual["mandi_modal_price"], errors="coerce"
)
actual = actual.dropna(subset=keys + ["arrival_date", "mandi_modal_price"])
actual = actual[actual["mandi_modal_price"] > 0]

latest = (
    actual.sort_values("arrival_date")
    .groupby(keys, as_index=False)
    .tail(1)
)

comparison = f.merge(
    latest[keys + ["arrival_date", "mandi_modal_price"]],
    on=keys,
    how="left"
)

comparison["forecast_last_date"] = pd.to_datetime(
    comparison["last_observation_date"]
)

comparison["actual_is_newer"] = (
    comparison["arrival_date"] > comparison["forecast_last_date"]
)

mismatches = comparison[comparison["actual_is_newer"]].copy()

print("\n2. EXACT-KEY DATE MISMATCHES")
print("Count:", len(mismatches))

if not mismatches.empty:
    print(
        mismatches[
            keys + [
                "forecast_last_date",
                "arrival_date",
                "last_actual_price",
                "mandi_modal_price",
                "model_used"
            ]
        ].to_string(index=False)
    )

# Check whether forecast series are absent from map data.
forecast_keys = set(map(tuple, f[keys].values))
map_keys = set(map(tuple, map_df[keys].drop_duplicates().values))

print("\n3. FORECAST SERIES MISSING FROM MAP")
missing = forecast_keys - map_keys
print("Count:", len(missing))
for item in sorted(missing):
    print(item)

print("\nDIAGNOSTIC COMPLETE")
