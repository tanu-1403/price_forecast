from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LIVE_DIR = ROOT / "data" / "intermediate" / "agmarknet_live"

SOURCE = LIVE_DIR / "live_variety_prices.csv"
MARKETS = ROOT / "data" / "external" / "agmarknet_maharashtra_markets.csv"

def main():
    if not SOURCE.exists():
        raise FileNotFoundError(SOURCE)

    d = pd.read_csv(SOURCE)
    required = {
        "market_id", "market_name", "commodity", "variety",
        "arrival_date", "modal_price", "retrieved_at"
    }
    missing = required - set(d.columns)
    if missing:
        raise ValueError(f"Missing source columns: {sorted(missing)}")

    d["market_id"] = pd.to_numeric(
        d["market_id"], errors="coerce"
    ).astype("Int64")
    d["modal_price"] = pd.to_numeric(
        d["modal_price"], errors="coerce"
    )
    d["retrieved_at_parsed"] = pd.to_datetime(
        d["retrieved_at"], errors="coerce", utc=True
    )

    # Remove market-name prefix from variety labels where present.
    d["variety_clean"] = d.apply(
        lambda r: str(r["variety"])[len(str(r["market_name"])) + 3:]
        if str(r["variety"]).startswith(str(r["market_name"]) + " - ")
        else str(r["variety"]),
        axis=1
    )

    # Keep the latest retrieval for each market/commodity/variety/date.
    keys = [
        "market_id", "commodity", "variety_clean", "arrival_date"
    ]
    d = d.sort_values("retrieved_at_parsed")
    latest = d.drop_duplicates(keys, keep="last").copy()

    latest.to_csv(
        LIVE_DIR / "live_variety_prices_latest.csv", index=False
    )

    # Only usable numeric prices enter the aggregates.
    valid = latest.dropna(subset=["modal_price"]).copy()

    market_daily = valid.groupby(
        ["market_id", "market_name", "commodity", "arrival_date"],
        as_index=False
    ).agg(
        variety_count=("variety_clean", "nunique"),
        mandi_mean_price=("modal_price", "mean"),
        mandi_median_price=("modal_price", "median"),
        mandi_min_price=("modal_price", "min"),
        mandi_max_price=("modal_price", "max"),
    )

    market_daily["variety_spread"] = (
        market_daily["mandi_max_price"]
        - market_daily["mandi_min_price"]
    )
    market_daily["spread_pct_of_mean"] = (
        market_daily["variety_spread"]
        / market_daily["mandi_mean_price"] * 100
    )

    # Attach district IDs from the official market inventory.
    inventory = pd.read_csv(MARKETS)
    inventory = inventory[["id", "district_id"]].copy()
    inventory["id"] = pd.to_numeric(
        inventory["id"], errors="coerce"
    ).astype("Int64")

    market_daily = market_daily.merge(
        inventory,
        left_on="market_id",
        right_on="id",
        how="left",
        validate="many_to_one"
    ).drop(columns=["id"])

    market_daily.to_csv(
        LIVE_DIR / "live_market_daily.csv", index=False
    )

    # Each reporting mandi contributes one representative price.
    district_input = market_daily.dropna(
        subset=["district_id", "mandi_median_price"]
    )

    district_daily = district_input.groupby(
        ["district_id", "commodity", "arrival_date"],
        as_index=False
    ).agg(
        reporting_markets=("market_id", "nunique"),
        district_mean_price=("mandi_median_price", "mean"),
        district_median_price=("mandi_median_price", "median"),
        lowest_mandi_price=("mandi_median_price", "min"),
        highest_mandi_price=("mandi_median_price", "max"),
    )

    district_daily.to_csv(
        LIVE_DIR / "live_district_daily.csv", index=False
    )

    print("\n========== LIVE AGGREGATION COMPLETE ==========")
    print("Latest variety rows:", len(latest))
    print("Usable variety prices:", len(valid))
    print("Clean variety categories:",
          valid["variety_clean"].nunique())
    print("Mandi-day observations:", len(market_daily))
    print("District-day observations:", len(district_daily))

    print("\nClean variety categories by commodity:")
    print(
        valid.groupby("commodity")["variety_clean"]
        .nunique().to_string()
    )

    print("\nMandi-level preview:")
    print(market_daily.head(12).round(2).to_string(index=False))

    print("\nDistrict-level preview:")
    print(district_daily.head(12).round(2).to_string(index=False))

    print("\nCreated:")
    print(" - live_variety_prices_latest.csv")
    print(" - live_market_daily.csv")
    print(" - live_district_daily.csv")

if __name__ == "__main__":
    main()
