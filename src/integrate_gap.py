from pathlib import Path
import pandas as pd

from src.clean import clean_prices, load_district_map
from src.aggregate import market_daily, district_daily, build_panel
from src import config

# ---------------------------------------------------------
# PATHS
# ---------------------------------------------------------
HISTORICAL = Path("data/intermediate/maha_wheat_maize_raw.parquet")
GAP = Path("data/intermediate/data_gov_in_gap/maharashtra_wheat_maize_gap.parquet")

OUT = Path("data/processed/integrated_v1")
CLEAN_OUT = Path("data/intermediate/integrated_v1")

OUT.mkdir(parents=True, exist_ok=True)
CLEAN_OUT.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------
# STANDARDISE SOURCE SCHEMAS
# ---------------------------------------------------------
ALIASES = {
    "state": ["state"],
    "district": ["district"],
    "market": ["market"],
    "commodity": ["commodity"],
    "variety": ["variety"],
    "grade": ["grade"],
    "arrival_date": ["arrival_date", "date"],
    "min_price": ["min_price", "minprice"],
    "max_price": ["max_price", "maxprice"],
    "modal_price": ["modal_price", "modalprice"],
    "commodity_code": ["commodity_code"],
    "source_file": ["source_file", "filename"],
}

REQUIRED = [
    "state", "district", "market", "commodity",
    "variety", "grade", "arrival_date",
    "min_price", "max_price", "modal_price"
]

def standardise_source(df, source_label):
    df = df.copy()
    lookup = {str(c).strip().lower(): c for c in df.columns}
    out = pd.DataFrame(index=df.index)

    for target, candidates in ALIASES.items():
        found = next(
            (lookup[c] for c in candidates if c in lookup),
            None
        )
        if found is not None:
            out[target] = df[found]

    missing = [c for c in REQUIRED if c not in out.columns]
    if missing:
        raise ValueError(
            f"{source_label}: missing columns {missing}. "
            f"Available columns: {list(df.columns)}"
        )

    if "commodity_code" not in out.columns:
        out["commodity_code"] = ""

    out["source_file"] = source_label
    out["integration_source"] = source_label

    out["arrival_date"] = pd.to_datetime(
        out["arrival_date"], errors="coerce", dayfirst=True
    )

    for c in ["min_price", "max_price", "modal_price"]:
        out[c] = pd.to_numeric(out[c], errors="coerce")

    out["state"] = out["state"].fillna("MAHARASHTRA")

    return out

# ---------------------------------------------------------
# LOAD SOURCES
# ---------------------------------------------------------
print("\nLoading historical data...")
historical_raw = pd.read_parquet(HISTORICAL)
historical = standardise_source(historical_raw, "HISTORICAL")

print("Historical rows:", f"{len(historical):,}")
print(
    "Historical dates:",
    historical["arrival_date"].min(),
    "to",
    historical["arrival_date"].max()
)

print("\nLoading recovered gap data...")
gap_raw = pd.read_parquet(GAP)
gap = standardise_source(gap_raw, "DATA_GOV_IN_GAP")

print("Gap rows:", f"{len(gap):,}")
print(
    "Gap dates:",
    gap["arrival_date"].min(),
    "to",
    gap["arrival_date"].max()
)

# ---------------------------------------------------------
# VALIDATE DATE CONTINUITY
# ---------------------------------------------------------
hist_end = historical["arrival_date"].max()
gap_start = gap["arrival_date"].min()
gap_end = gap["arrival_date"].max()

print("\nDATE CONTINUITY CHECK")
print("Historical end:", hist_end)
print("Gap start:", gap_start)
print("Gap end:", gap_end)

if pd.isna(hist_end) or pd.isna(gap_start):
    raise ValueError("Invalid date range in one of the input datasets.")

if gap_start <= hist_end:
    print("WARNING: Historical and gap date ranges overlap.")
else:
    print("No date overlap detected.")

# ---------------------------------------------------------
# COMBINE AND CLEAN USING EXISTING PROJECT LOGIC
# ---------------------------------------------------------
print("\nCombining source records...")
combined_raw = pd.concat(
    [historical, gap],
    ignore_index=True,
    sort=False
)

print("Combined raw rows:", f"{len(combined_raw):,}")

# Retain the existing district-map behaviour for reproducibility.
# Mapping statuses are separately reported below for review.
dmap = load_district_map()

if not dmap.empty and "status" in dmap.columns:
    print("\nDISTRICT MAP STATUS AUDIT")
    print(dmap["status"].value_counts(dropna=False).to_string())

print("\nRunning project cleaning function...")
cleaned, clean_summary = clean_prices(combined_raw, dmap=dmap)

print("\nCLEANING SUMMARY")
for key, value in clean_summary.items():
    print(f"{key}: {value:,}" if isinstance(value, int) else f"{key}: {value}")

# ---------------------------------------------------------
# AGGREGATE
# ---------------------------------------------------------
print("\nBuilding market-day data...")
market = market_daily(cleaned)

print("Market-day rows:", f"{len(market):,}")

print("\nBuilding district-day data...")
district = district_daily(market)

print("District-day rows:", f"{len(district):,}")

# ---------------------------------------------------------
# HISTORICAL REPRODUCTION CHECK
# ---------------------------------------------------------
print("\nChecking historical-only aggregation against existing outputs...")

historical_clean, _ = clean_prices(
    historical.drop(columns=["integration_source"], errors="ignore"),
    dmap=dmap
)

historical_market = market_daily(historical_clean)
historical_district = district_daily(historical_market)

def compare_existing(new_df, existing_path, keys, price_col):
    p = Path(existing_path)

    if not p.exists():
        print(f"NOT CHECKED: {p} not found.")
        return

    old = pd.read_csv(p)
    old["arrival_date"] = pd.to_datetime(
        old["arrival_date"], errors="coerce"
    )
    new = new_df.copy()
    new["arrival_date"] = pd.to_datetime(
        new["arrival_date"], errors="coerce"
    )

    merged = old[keys + [price_col]].merge(
        new[keys + [price_col]],
        on=keys,
        how="outer",
        suffixes=("_old", "_new"),
        indicator=True
    )

    both = merged[merged["_merge"] == "both"]
    if len(both):
        max_diff = (
            both[f"{price_col}_old"] - both[f"{price_col}_new"]
        ).abs().max()
    else:
        max_diff = None

    print(f"\n{p}")
    print("Existing rows:", len(old))
    print("Rebuilt rows:", len(new))
    print("Matched keys:", len(both))
    print("Only existing:", int((merged["_merge"] == "left_only").sum()))
    print("Only rebuilt:", int((merged["_merge"] == "right_only").sum()))
    print("Maximum absolute price difference:", max_diff)

compare_existing(
    historical_market,
    "data/processed/market_daily.csv",
    ["arrival_date", "district", "market", "commodity"],
    "mandi_modal_price"
)

compare_existing(
    historical_district,
    "data/processed/district_daily.csv",
    ["arrival_date", "district", "commodity"],
    "district_modal_price"
)

# ---------------------------------------------------------
# BUILD DISTRICT PANEL
# ---------------------------------------------------------
print("\nBuilding district panel...")
panel, thin = build_panel(
    district,
    min_obs=config.MIN_OBS_DAYS
)

# ---------------------------------------------------------
# SAVE NEW OUTPUTS ONLY
# ---------------------------------------------------------
print("\nSaving integrated outputs...")

cleaned.to_parquet(
    CLEAN_OUT / "integrated_clean.parquet", index=False
)
cleaned.to_csv(
    CLEAN_OUT / "integrated_clean.csv", index=False
)

market.to_parquet(
    OUT / "integrated_market_daily.parquet", index=False
)
market.to_csv(
    OUT / "integrated_market_daily.csv", index=False
)

district.to_parquet(
    OUT / "integrated_district_daily.parquet", index=False
)
district.to_csv(
    OUT / "integrated_district_daily.csv", index=False
)

panel.to_parquet(
    OUT / "integrated_district_panel.parquet", index=False
)

thin.to_csv(
    OUT / "thin_district_series.csv", index=False
)

# Source-level audit
source_audit = (
    cleaned.groupby("integration_source")
    .agg(
        rows=("modal_price", "size"),
        usable_rows=("usable", "sum"),
        first_date=("arrival_date", "min"),
        last_date=("arrival_date", "max")
    )
    .reset_index()
)

source_audit.to_csv(
    OUT / "integration_source_audit.csv", index=False
)

print("\nSOURCE AUDIT")
print(source_audit.to_string(index=False))

print("\nINTEGRATED DATE RANGE")
print(cleaned["arrival_date"].min(), "to", cleaned["arrival_date"].max())

print("\nFINAL OUTPUTS")
for p in sorted(OUT.iterdir()):
    print(p, f"({p.stat().st_size / 1024 / 1024:.2f} MB)")

print("\nINTEGRATION COMPLETE")
