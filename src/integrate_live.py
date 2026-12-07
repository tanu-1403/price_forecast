
from pathlib import Path
import pandas as pd
import numpy as np
import re

ROOT = Path(".")
OUT = ROOT / "data/processed/integrated_v2_live"
OUT.mkdir(parents=True, exist_ok=True)

HIST_MARKET = ROOT / "data/processed/integrated_v1/integrated_market_daily.parquet"
HIST_DISTRICT = ROOT / "data/processed/integrated_v1/integrated_district_daily.parquet"
LIVE_MARKET = ROOT / "data/intermediate/agmarknet_live/live_market_daily.csv"

CROSSWALK = ROOT / "config/agmarknet_market_crosswalk.csv"
ALIAS_REVIEW = ROOT / "config/agmarknet_market_alias_review.csv"
ELIGIBILITY = ROOT / "config/agmarknet_alias_coverage_review.csv"
DISTRICT_CROSSWALK = ROOT / "config/agmarknet_district_crosswalk.csv"

PROVISIONAL_DISTRICTS = {"350", "366", "370"}
APPROVED_STATUSES = {"EXACT_NORMALIZED_MATCH", "MANUAL_ALIAS_MATCH"}

def norm(value):
    value = str(value).upper().strip()
    value = re.sub(r"\bAPMC\b", "", value)
    value = re.sub(r"[^A-Z0-9]+", "", value)
    return value

def read_csv(path):
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path, dtype=str).fillna("")

def require_columns(df, cols, label):
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{label}: missing columns {missing}")

print("\n1. LOADING INPUTS")

hist_m = pd.read_parquet(HIST_MARKET)
hist_d = pd.read_parquet(HIST_DISTRICT)
live = read_csv(LIVE_MARKET)
cw = read_csv(CROSSWALK)
review = read_csv(ALIAS_REVIEW)
elig = read_csv(ELIGIBILITY)
dcw = read_csv(DISTRICT_CROSSWALK)

require_columns(
    hist_m,
    ["arrival_date", "district", "market", "commodity",
     "mandi_modal_price", "mandi_modal_price_median",
     "mandi_min_price", "mandi_max_price", "n_rows",
     "n_varieties", "n_grades"],
    "Historical market"
)
require_columns(
    hist_d,
    ["arrival_date", "district", "commodity", "price_mean",
     "price_median", "price_sd", "price_min", "price_max",
     "n_mandis", "n_source_rows", "district_modal_price"],
    "Historical district"
)
require_columns(
    live,
    ["market_id", "market_name", "district_id", "commodity",
     "arrival_date", "variety_count", "mandi_mean_price",
     "mandi_median_price", "mandi_min_price", "mandi_max_price"],
    "Live market"
)

print("Historical market rows:", len(hist_m))
print("Historical district rows:", len(hist_d))
print("Live market rows:", len(live))

print("\n2. BUILDING APPROVED MARKET LOOKUP")

# Alias review overrides the market crosswalk.
review["market_id"] = review["market_id"].astype(str).str.strip()
review_status = dict(zip(review["market_id"], review["review_status"]))

# Only approved aliases may enter the manual-alias route.
elig["market_id"] = elig["market_id"].astype(str).str.strip()
elig["commodity"] = elig["commodity"].str.upper().str.strip()

eligible_pairs = set()
for _, r in elig.iterrows():
    if (
        r["review_result"] == "HISTORY_ELIGIBLE"
        and r["series_eligible"].strip() in {"1", "1.0", "True", "TRUE"}
    ):
        eligible_pairs.add((r["market_id"], r["commodity"]))

dcw["district_id"] = dcw["district_id"].astype(str).str.replace(r"\.0$", "", regex=True)
dcw_lookup = dict(zip(dcw["district_id"], dcw["canonical_district"]))
dcw_status = dict(zip(dcw["district_id"], dcw["mapping_status"]))

# Historical market names available for validating crosswalk candidates.
hist_m["arrival_date"] = pd.to_datetime(hist_m["arrival_date"], errors="coerce")
hist_m["commodity"] = hist_m["commodity"].astype(str).str.upper().str.strip()
hist_m["district"] = hist_m["district"].astype(str).str.strip()
hist_m["market"] = hist_m["market"].astype(str).str.strip()

historical_names = {}
for (district, commodity), group in hist_m.groupby(["district", "commodity"]):
    historical_names[(district, commodity)] = set(group["market"].dropna())

lookup_rows = []

for _, r in cw.iterrows():
    mid = str(r["market_id"]).strip()
    status = str(r["mapping_status"]).strip()
    district_id = str(r["district_id"]).strip()
    district_id = re.sub(r"\.0$", "", district_id)

    # Review decisions take precedence over crosswalk status.
    decision = review_status.get(mid, "")

    if decision in {"REVIEW_REQUIRED", "DO_NOT_MERGE"}:
        continue

    if status not in APPROVED_STATUSES:
        continue

    if district_id in PROVISIONAL_DISTRICTS:
        continue

    district = str(r["canonical_district"]).strip()
    if not district:
        continue

    if dcw_status.get(district_id) == "PROVISIONAL_VERIFY":
        continue

    # Split alias groups; never use the whole "A | B" string as a market.
    candidates = [
        x.strip()
        for x in str(r["historical_market_name"]).split("|")
        if x.strip()
    ]
    if not candidates:
        continue

    # Select a historical name actually present in the integrated panel.
    # Match within the mapped district, across either commodity.
    available = set()
    for (d, c), names in historical_names.items():
        if norm(d) == norm(district):
            available.update(names)

    matching = [x for x in candidates if x in available]
    if not matching:
        continue

    # Prefer a candidate whose normalized name matches the live market name.
    live_name = str(r["agmarknet_market_name"])
    matching.sort(key=lambda x: norm(x) != norm(live_name))
    historical_market = matching[0]

    lookup_rows.append({
        "market_id": mid,
        "historical_market": historical_market,
        "district": district,
        "crosswalk_status": status,
        "review_status": decision or "NOT_IN_ALIAS_REVIEW"
    })

lookup = pd.DataFrame(lookup_rows).drop_duplicates("market_id")

if lookup.empty:
    raise RuntimeError("No approved live-to-historical market mappings found.")

print("Approved mapped market IDs:", lookup["market_id"].nunique())
print("Mapping audit:")
print(lookup["crosswalk_status"].value_counts().to_string())

lookup.to_csv(OUT / "live_market_mapping_audit.csv", index=False)

print("\n3. PREPARING LIVE MARKET RECORDS")

live["market_id"] = live["market_id"].astype(str).str.strip()
live["commodity"] = live["commodity"].astype(str).str.upper().str.strip()
live["arrival_date"] = pd.to_datetime(live["arrival_date"], errors="coerce")

numeric_cols = [
    "variety_count", "mandi_mean_price", "mandi_median_price",
    "mandi_min_price", "mandi_max_price"
]
for col in numeric_cols:
    live[col] = pd.to_numeric(live[col], errors="coerce")

live = live.merge(lookup, on="market_id", how="inner")

# Manual aliases additionally require commodity-specific historical eligibility.
manual_ids = set(
    lookup.loc[
        lookup["crosswalk_status"] == "MANUAL_ALIAS_MATCH", "market_id"
    ]
)
if manual_ids:
    live = live[
        ~live["market_id"].isin(manual_ids)
        | live.apply(
            lambda r: (r["market_id"], r["commodity"]) in eligible_pairs,
            axis=1
        )
    ].copy()

# Keep only usable positive prices.
live = live[
    live["arrival_date"].notna()
    & live["mandi_mean_price"].gt(0)
    & live["mandi_median_price"].gt(0)
    & live["mandi_min_price"].gt(0)
    & live["mandi_max_price"].gt(0)
    & live["commodity"].isin(["WHEAT", "MAIZE"])
].copy()

live_market = pd.DataFrame({
    "arrival_date": live["arrival_date"],
    "district": live["district"],
    "market": live["historical_market"],
    "commodity": live["commodity"],
    # Historical target = mean of variety modal prices.
    "mandi_modal_price": live["mandi_mean_price"],
    "mandi_modal_price_median": live["mandi_median_price"],
    "mandi_min_price": live["mandi_min_price"],
    "mandi_max_price": live["mandi_max_price"],
    "n_rows": live["variety_count"].fillna(0),
    "n_varieties": live["variety_count"].fillna(0),
    "n_grades": np.nan
})

# One row per mapped mandi-day. Stop rather than silently average collisions.
market_key = ["arrival_date", "district", "market", "commodity"]
dups = live_market.duplicated(market_key, keep=False)
if dups.any():
    live_market.loc[dups].to_csv(
        OUT / "live_market_key_collisions.csv", index=False
    )
    raise RuntimeError(
        "Multiple live market IDs map to the same historical mandi-day. "
        "See live_market_key_collisions.csv; resolve before merging."
    )

print("Usable live market rows:", len(live_market))
print("Live date range:",
      live_market["arrival_date"].min(),
      "to", live_market["arrival_date"].max())

print("\n4. REBUILDING LIVE DISTRICT AGGREGATES")

live_district = (
    live_market.groupby(
        ["arrival_date", "district", "commodity"], as_index=False
    )
    .agg(
        price_mean=("mandi_modal_price", "mean"),
        price_median=("mandi_modal_price", "median"),
        price_sd=("mandi_modal_price", "std"),
        price_min=("mandi_modal_price", "min"),
        price_max=("mandi_modal_price", "max"),
        n_mandis=("market", "nunique"),
        n_source_rows=("n_rows", "sum")
    )
)

# Historical district target is the mean of reporting mandi means.
live_district["district_modal_price"] = live_district["price_mean"]

print("Live district rows:", len(live_district))

print("\n5. MERGING HISTORICAL + GAP + LIVE")

hist_m["arrival_date"] = pd.to_datetime(hist_m["arrival_date"])
hist_d["arrival_date"] = pd.to_datetime(hist_d["arrival_date"])

combined_m = pd.concat(
    [hist_m, live_market], ignore_index=True
)
combined_d = pd.concat(
    [hist_d, live_district], ignore_index=True
)

# No silent overwrites or duplicate key averaging.
if combined_m.duplicated(market_key).any():
    bad = combined_m[
        combined_m.duplicated(market_key, keep=False)
    ].sort_values(market_key)
    bad.to_csv(OUT / "combined_market_key_collisions.csv", index=False)
    raise RuntimeError(
        "Duplicate market keys found after merge. See collision report."
    )

district_key = ["arrival_date", "district", "commodity"]
if combined_d.duplicated(district_key).any():
    bad = combined_d[
        combined_d.duplicated(district_key, keep=False)
    ].sort_values(district_key)
    bad.to_csv(OUT / "combined_district_key_collisions.csv", index=False)
    raise RuntimeError(
        "Duplicate district keys found after merge. See collision report."
    )

combined_m = combined_m.sort_values(market_key).reset_index(drop=True)
combined_d = combined_d.sort_values(district_key).reset_index(drop=True)

print("\n6. SAVING NEW OUTPUTS")

combined_m.to_parquet(OUT / "integrated_market_daily.parquet", index=False)
combined_m.to_csv(OUT / "integrated_market_daily.csv", index=False)

combined_d.to_parquet(OUT / "integrated_district_daily.parquet", index=False)
combined_d.to_csv(OUT / "integrated_district_daily.csv", index=False)

# Audit by source date range and row count.
audit = pd.DataFrame([
    {
        "dataset": "INTEGRATED_MARKET",
        "rows": len(combined_m),
        "first_date": combined_m["arrival_date"].min(),
        "last_date": combined_m["arrival_date"].max(),
        "series": combined_m.groupby(["district", "market", "commodity"]).ngroups
    },
    {
        "dataset": "INTEGRATED_DISTRICT",
        "rows": len(combined_d),
        "first_date": combined_d["arrival_date"].min(),
        "last_date": combined_d["arrival_date"].max(),
        "series": combined_d.groupby(["district", "commodity"]).ngroups
    },
    {
        "dataset": "LIVE_MARKET_ADDED",
        "rows": len(live_market),
        "first_date": live_market["arrival_date"].min(),
        "last_date": live_market["arrival_date"].max(),
        "series": live_market.groupby(["district", "market", "commodity"]).ngroups
    },
    {
        "dataset": "LIVE_DISTRICT_ADDED",
        "rows": len(live_district),
        "first_date": live_district["arrival_date"].min(),
        "last_date": live_district["arrival_date"].max(),
        "series": live_district.groupby(["district", "commodity"]).ngroups
    }
])

audit.to_csv(OUT / "integration_audit.csv", index=False)

print(audit.to_string(index=False))
print("\nOUTPUT FOLDER:", OUT.resolve())
print("\nLIVE INTEGRATION COMPLETE")

