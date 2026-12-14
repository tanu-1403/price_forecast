
from pathlib import Path
import pandas as pd
import re

ROOT = Path(__file__).resolve().parents[1]

MARKET_FILE = ROOT / "data/processed/integrated_v2_live/integrated_market_daily.parquet"
FORECAST_FILE = ROOT / "output/production_forecasts/integrated_forecasts.csv"
COORD_FILE = ROOT / "data/intermediate/market_locations/maharashtra_market_coordinates_reviewed.csv"

OUT = ROOT / "output/market_map"
OUT.mkdir(parents=True, exist_ok=True)


def clean_key(value):
    if pd.isna(value):
        return ""
    value = str(value).strip().lower()
    value = re.sub(r"[^a-z0-9]", "", value)
    return value


def district_key(value):
    key = clean_key(value)
    # Historical and current district naming
    if key in {"ahmednagar", "ahilyanagar"}:
        return "ahilyanagar"
    return key


print("Loading input files...")

market = pd.read_parquet(MARKET_FILE)
forecast = pd.read_csv(FORECAST_FILE)
coords = pd.read_csv(COORD_FILE)

# ---------------------------------------------------------
# 1. Latest actual observation for each market/commodity
# ---------------------------------------------------------

market["arrival_date"] = pd.to_datetime(market["arrival_date"], errors="coerce")
market["district_key"] = market["district"].apply(district_key)
market["market_key"] = market["market"].apply(clean_key)

market = market.dropna(subset=["arrival_date", "mandi_modal_price"])

latest_actual = (
    market.sort_values("arrival_date")
    .groupby(["district_key", "market_key", "commodity"], as_index=False)
    .tail(1)
)

latest_actual = latest_actual[
    [
        "district", "market", "commodity", "arrival_date",
        "mandi_modal_price", "district_key", "market_key"
    ]
].rename(columns={
    "arrival_date": "actual_date",
    "mandi_modal_price": "actual_price"
})

# ---------------------------------------------------------
# 2. Keep market-level production forecasts
# ---------------------------------------------------------

forecast = forecast[
    forecast["level"].astype(str).str.upper().eq("MARKET")
].copy()

forecast["district_key"] = forecast["district"].apply(district_key)
forecast["market_key"] = forecast["market"].apply(clean_key)

forecast["last_observation_date"] = pd.to_datetime(
    forecast["last_observation_date"], errors="coerce"
)

forecast["forecast_price_inr_per_quintal"] = pd.to_numeric(
    forecast["forecast_price_inr_per_quintal"], errors="coerce"
)

# ---------------------------------------------------------
# 3. Prepare reviewed coordinates
# ---------------------------------------------------------

coords["district_key"] = coords["district"].apply(district_key)
coords["market_key"] = coords["market"].apply(clean_key)

coords["latitude"] = pd.to_numeric(coords["latitude"], errors="coerce")
coords["longitude"] = pd.to_numeric(coords["longitude"], errors="coerce")

accepted_status = [
    "VERIFIED_GEOCODER_MATCH",
    "RECOVERED_EXACT_NAME_VARIANT"
]

coords = coords[
    coords["review_status"].isin(accepted_status)
].copy()

# Exclude known incorrect geocoding result:
# APMC Ahilyanagar was geocoded to Aalephata, Pune.
bad_match = (
    coords["district_key"].eq("ahilyanagar")
    & coords["market_key"].eq("apmcahilyanagar")
)
coords = coords.loc[~bad_match].copy()

coords = coords.dropna(subset=["latitude", "longitude"])

# Keep one coordinate record per normalized market key.
coords = coords.drop_duplicates(
    ["district_key", "market_key"],
    keep="first"
)

# Maharashtra geographic sanity bounds.
coords = coords[
    coords["latitude"].between(15.5, 22.5)
    & coords["longitude"].between(72.5, 81.0)
].copy()

coords = coords[
    [
        "district", "market", "latitude", "longitude",
        "review_status", "geocoded_name",
        "district_key", "market_key"
    ]
]

# ---------------------------------------------------------
# 4. Join forecasts with actuals and coordinates
# ---------------------------------------------------------

data = forecast.merge(
    latest_actual[
        [
            "district_key", "market_key", "commodity",
            "actual_date", "actual_price"
        ]
    ],
    on=["district_key", "market_key", "commodity"],
    how="left"
)

data = data.merge(
    coords[
        [
            "district_key", "market_key", "latitude",
            "longitude", "review_status", "geocoded_name"
        ]
    ],
    on=["district_key", "market_key"],
    how="left"
)

data["coordinate_available"] = data["latitude"].notna()

# Compare forecast's stored last actual with integrated history.
data["actual_date_matches_forecast"] = (
    data["actual_date"].dt.normalize()
    == data["last_observation_date"].dt.normalize()
)

# ---------------------------------------------------------
# 5. Save long format: one row per forecast step
# ---------------------------------------------------------

long_file = OUT / "market_map_forecasts_long.csv"

data.to_csv(long_file, index=False)

# ---------------------------------------------------------
# 6. Save wide format: one row per market/commodity
# ---------------------------------------------------------

forecast_wide = data.pivot_table(
    index=[
        "district", "market", "commodity",
        "actual_date", "actual_price",
        "latitude", "longitude",
        "review_status", "freshness_status",
        "model_used", "last_observation_date",
        "last_actual_price", "coordinate_available"
    ],
    columns="forecast_step",
    values="forecast_price_inr_per_quintal",
    aggfunc="first"
).reset_index()

forecast_wide.columns.name = None

forecast_wide = forecast_wide.rename(columns={
    col: f"forecast_step_{col}"
    for col in forecast_wide.columns
    if isinstance(col, int)
})

wide_file = OUT / "market_map_latest.csv"
forecast_wide.to_csv(wide_file, index=False)

# ---------------------------------------------------------
# 7. Diagnostic summary
# ---------------------------------------------------------

print("\n" + "=" * 60)
print("MARKET MAP DATASET SUMMARY")
print("=" * 60)

print("Forecast rows:", len(data))
print("Unique market-commodity series:",
      data[["district_key", "market_key", "commodity"]].drop_duplicates().shape[0])

print("Rows with coordinates:", int(data["coordinate_available"].sum()))
print("Rows without coordinates:", int((~data["coordinate_available"]).sum()))

print("\nCoordinate match status:")
print(data["review_status"].value_counts(dropna=False))

print("\nFreshness status:")
print(data["freshness_status"].value_counts(dropna=False))

print("\nActual date matches forecast date:")
print(data["actual_date_matches_forecast"].value_counts(dropna=False))

print("\nForecast steps:")
print(sorted(data["forecast_step"].dropna().unique()))

print("\nOUTPUT FILES:")
print(long_file)
print(wide_file)
print("\nCompleted.")
