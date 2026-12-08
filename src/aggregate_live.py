from pathlib import Path
import re
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LIVE_DIR = ROOT / "data" / "intermediate" / "agmarknet_live"

SOURCE = LIVE_DIR / "live_variety_prices.csv"
MARKETS = ROOT / "data" / "external" / "agmarknet_maharashtra_markets.csv"

VARIETY_OUTPUT = LIVE_DIR / "live_variety_prices_latest.csv"
MARKET_OUTPUT = LIVE_DIR / "live_market_daily.csv"
DISTRICT_OUTPUT = LIVE_DIR / "live_district_daily.csv"


def normalise_name(value):
    if pd.isna(value):
        return ""
    return re.sub(r"\s+", " ", str(value)).strip().casefold()


def clean_variety(variety, market_aliases):
    if pd.isna(variety):
        return pd.NA

    value = re.sub(r"\s+", " ", str(variety)).strip()

    if " - " in value:
        prefix, _, suffix = value.partition(" - ")
        if normalise_name(prefix) in market_aliases and suffix.strip():
            return suffix.strip()

    return value


def load_inventory():
    inventory = pd.read_csv(MARKETS)

    required = {"id", "mkt_name", "district_id"}
    missing = required - set(inventory.columns)
    if missing:
        raise ValueError(
            f"Market inventory is missing columns: {sorted(missing)}"
        )

    inventory = inventory[["id", "mkt_name", "district_id"]].copy()
    inventory["market_id"] = pd.to_numeric(
        inventory["id"], errors="coerce"
    ).astype("Int64")

    inventory["canonical_market_name"] = (
        inventory["mkt_name"].astype("string").str.strip()
    )
    inventory["district_id"] = pd.to_numeric(
        inventory["district_id"], errors="coerce"
    ).astype("Int64")

    inventory = inventory.dropna(subset=["market_id"])

    duplicates = inventory[
        inventory.duplicated("market_id", keep=False)
    ]
    if not duplicates.empty:
        raise ValueError(
            "Duplicate market IDs in official inventory:\n"
            + duplicates.to_string(index=False)
        )

    return inventory[
        ["market_id", "canonical_market_name", "district_id"]
    ]


def main():
    if not SOURCE.exists():
        raise FileNotFoundError(SOURCE)
    if not MARKETS.exists():
        raise FileNotFoundError(MARKETS)

    LIVE_DIR.mkdir(parents=True, exist_ok=True)

    d = pd.read_csv(SOURCE)

    required = {
        "market_id", "market_name", "commodity", "variety",
        "arrival_date", "modal_price", "retrieved_at"
    }
    missing = required - set(d.columns)
    if missing:
        raise ValueError(
            f"Source file is missing columns: {sorted(missing)}"
        )

    inventory = load_inventory()

    # Standardise identifiers and data types.
    d["market_id"] = pd.to_numeric(
        d["market_id"], errors="coerce"
    ).astype("Int64")
    d["modal_price"] = pd.to_numeric(
        d["modal_price"], errors="coerce"
    )
    d["arrival_date"] = pd.to_datetime(
        d["arrival_date"], errors="coerce"
    ).dt.normalize()
    d["retrieved_at_parsed"] = pd.to_datetime(
        d["retrieved_at"], format="mixed",
        errors="coerce", utc=True
    )
    d["commodity"] = d["commodity"].astype("string").str.strip().str.upper()
    d["market_name_original"] = d["market_name"]

    # Match every observed market to its official inventory record.
    d = d.merge(
        inventory,
        on="market_id",
        how="left",
        validate="many_to_one"
    )

    unmatched = d["canonical_market_name"].isna()
    unmatched_markets = (
        d.loc[unmatched, ["market_id", "market_name_original"]]
        .drop_duplicates()
    )

    # Use inventory name wherever available; preserve source name otherwise.
    d["market_name"] = d["canonical_market_name"].fillna(
        d["market_name_original"].astype("string").str.strip()
    )

    # Clean variety labels using both source and canonical market names.
    aliases_by_market = {}
    for market_id, group in d.groupby("market_id", dropna=False):
        aliases = set()
        for col in ["market_name_original", "canonical_market_name"]:
            aliases.update(
                normalise_name(x)
                for x in group[col].dropna().unique()
                if normalise_name(x)
            )
        aliases_by_market[market_id] = aliases

    d["variety_clean"] = [
        clean_variety(variety, aliases_by_market.get(market_id, set()))
        for variety, market_id in zip(d["variety"], d["market_id"])
    ]

    # Keep the newest snapshot for each market/commodity/variety/arrival date.
    keys = [
        "market_id", "commodity", "variety_clean", "arrival_date"
    ]

    d = d.dropna(subset=["market_id", "commodity", "arrival_date"])
    d = d.sort_values(
        ["retrieved_at_parsed"],
        na_position="first"
    )

    latest = d.drop_duplicates(keys, keep="last").copy()

    # Save the latest variety-level records, including non-numeric/no-report rows.
    latest.to_csv(VARIETY_OUTPUT, index=False)

    # Only positive numeric prices enter price aggregates.
    valid = latest[
        latest["modal_price"].notna()
        & (latest["modal_price"] > 0)
    ].copy()

    # One record per mandi, commodity and arrival date.
    market_daily = valid.groupby(
        ["market_id", "market_name", "district_id",
         "commodity", "arrival_date"],
        as_index=False,
        dropna=False
    ).agg(
        variety_count=("variety_clean", "nunique"),
        mandi_mean_price=("modal_price", "mean"),
        mandi_median_price=("modal_price", "median"),
        mandi_min_price=("modal_price", "min"),
        mandi_max_price=("modal_price", "max"),
        latest_retrieval=("retrieved_at_parsed", "max")
    )

    market_daily["variety_spread"] = (
        market_daily["mandi_max_price"]
        - market_daily["mandi_min_price"]
    )

    market_daily["spread_pct_of_mean"] = (
        market_daily["variety_spread"]
        / market_daily["mandi_mean_price"].where(
            market_daily["mandi_mean_price"] != 0
        )
    ) * 100

    market_daily["district_mapping_status"] = (
        market_daily["district_id"]
        .notna()
        .map({True: "MAPPED", False: "UNMAPPED"})
    )

    market_daily.to_csv(MARKET_OUTPUT, index=False)

    # Equal-weight mandi aggregation:
    # each reporting mandi contributes its mandi mean price.
    # This matches the historical district target definition.
    district_input = market_daily.dropna(
        subset=["district_id", "mandi_mean_price"]
    ).copy()

    district_daily = district_input.groupby(
        ["district_id", "commodity", "arrival_date"],
        as_index=False
    ).agg(
        reporting_markets=("market_id", "nunique"),
        district_mean_price=("mandi_mean_price", "mean"),
        district_median_price=("mandi_mean_price", "median"),
        lowest_mandi_price=("mandi_mean_price", "min"),
        highest_mandi_price=("mandi_mean_price", "max"),
        latest_retrieval=("latest_retrieval", "max")
    )

    district_daily["inter_mandi_spread"] = (
        district_daily["highest_mandi_price"]
        - district_daily["lowest_mandi_price"]
    )

    district_daily["single_market_district"] = (
        district_daily["reporting_markets"] == 1
    )

    district_daily.to_csv(DISTRICT_OUTPUT, index=False)

    # Summary and quality checks.
    print("\n========== LIVE AGGREGATION COMPLETE ==========")
    print("Raw normalized rows:", len(pd.read_csv(SOURCE)))
    print("Latest variety records:", len(latest))
    print("Usable positive variety prices:", len(valid))
    print("Unmatched market IDs:", unmatched_markets["market_id"].nunique())
    print("Mandi-day observations:", len(market_daily))
    print("District-day observations:", len(district_daily))

    print("\nUsable variety prices by commodity:")
    print(
        valid.groupby("commodity").agg(
            rows=("modal_price", "size"),
            markets=("market_id", "nunique"),
            varieties=("variety_clean", "nunique")
        ).to_string()
    )

    print("\nMandi-day observations by commodity:")
    print(
        market_daily.groupby("commodity").agg(
            mandi_days=("market_id", "size"),
            markets=("market_id", "nunique"),
            districts=("district_id", "nunique")
        ).to_string()
    )

    print("\nDistrict-day coverage by number of reporting mandis:")
    print(
        district_daily.groupby(
            ["commodity", "reporting_markets"]
        ).size().to_string()
    )

    print("\nDistrict observations supported by multiple mandis:")
    print(
        district_daily.groupby("commodity").agg(
            district_days=("district_id", "size"),
            multi_mandi_days=(
                "single_market_district",
                lambda x: (~x).sum()
            )
        ).to_string()
    )

    if not unmatched_markets.empty:
        print("\nWARNING: Markets not matched to inventory:")
        print(unmatched_markets.to_string(index=False))

    print("\nCreated:")
    print(" -", VARIETY_OUTPUT)
    print(" -", MARKET_OUTPUT)
    print(" -", DISTRICT_OUTPUT)


if __name__ == "__main__":
    main()
