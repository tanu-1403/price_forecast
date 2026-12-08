from pathlib import Path
from datetime import datetime
import json
import re
import shutil
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

ARCHIVE = ROOT / "data" / "raw" / "agmarknet_live"
LIVE_DIR = ROOT / "data" / "intermediate" / "agmarknet_live"

SOURCE = LIVE_DIR / "live_variety_prices.csv"
INVENTORY = ROOT / "data" / "external" / "agmarknet_maharashtra_markets.csv"

COMMODITY_IDS = {"WHEAT": 1, "MAIZE": 4}

REQUIRED = [
    "source", "state", "state_id", "market_id", "market_name",
    "commodity", "commodity_id", "variety", "arrival_date",
    "modal_price", "price_unit", "retrieved_at", "raw_file"
]


def parse_retrieval_time(filename):
    match = re.search(
        r"_(\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2}(?:\.\d+)?_\d{2}-\d{2})\.json$",
        filename
    )
    if not match:
        raise ValueError(f"Cannot parse retrieval timestamp: {filename}")

    value = match.group(1)
    value = re.sub(r"T(\d{2})-(\d{2})-(\d{2})", r"T\1:\2:\3", value)
    value = re.sub(r"_(\d{2})-(\d{2})$", r"+\1:\2", value)

    return pd.Timestamp(value)


def main():
    if not SOURCE.exists():
        raise FileNotFoundError(SOURCE)

    if not INVENTORY.exists():
        raise FileNotFoundError(INVENTORY)

    existing = pd.read_csv(SOURCE)

    missing = set(REQUIRED) - set(existing.columns)
    if missing:
        raise ValueError(f"Source CSV missing columns: {sorted(missing)}")

    inventory = pd.read_csv(INVENTORY)

    inventory["id"] = pd.to_numeric(inventory["id"], errors="coerce")
    inventory = inventory.dropna(subset=["id"]).copy()
    inventory["id"] = inventory["id"].astype(int)

    market_names = inventory.set_index("id")["mkt_name"].to_dict()

    recovered = []
    files_seen = 0
    files_with_prices = 0
    invalid_files = []

    print("Reading archived API responses...")

    for path in sorted(ARCHIVE.rglob("*.json")):
        files_seen += 1

        match = re.match(
            r"market_(\d+)_(WHEAT|MAIZE)_",
            path.name,
            flags=re.IGNORECASE
        )

        if not match:
            continue

        market_id = int(match.group(1))
        commodity = match.group(2).upper()

        try:
            retrieved_at = parse_retrieval_time(path.name)

            obj = json.loads(path.read_text(encoding="utf-8"))

            if not obj.get("success"):
                continue

            rows = obj.get("data", [])
            if not isinstance(rows, list):
                continue

            market_name = market_names.get(market_id)

            if not market_name:
                continue

            file_added = 0

            for row in rows:
                if not isinstance(row, dict):
                    continue

                variety = str(row.get("variety", "")).strip()

                if not variety or variety.casefold() == "unknown":
                    continue

                for date_column, raw_price in row.items():
                    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(date_column)):
                        continue

                    price = pd.to_numeric(raw_price, errors="coerce")

                    if pd.isna(price) or price <= 0:
                        continue

                    arrival_date = pd.Timestamp(date_column)

                    # Do not accept a reporting date later than retrieval.
                    if arrival_date.date() > retrieved_at.date():
                        continue

                    recovered.append({
                        "source": "AGMARKNET_LIVE_API",
                        "state": "MAHARASHTRA",
                        "state_id": 20,
                        "market_id": market_id,
                        "market_name": market_name,
                        "commodity": commodity,
                        "commodity_id": COMMODITY_IDS[commodity],
                        "variety": variety,
                        "arrival_date": arrival_date.strftime("%Y-%m-%d"),
                        "modal_price": float(price),
                        "price_unit": "INR_PER_QUINTAL",
                        "retrieved_at": retrieved_at.isoformat(),
                        "raw_file": str(path.resolve())
                    })

                    file_added += 1

            if file_added:
                files_with_prices += 1

        except Exception as exc:
            invalid_files.append((str(path), str(exc)))

    print("\n========== EXTRACTION SUMMARY ==========")
    print("Archive files scanned:", files_seen)
    print("Files containing usable prices:", files_with_prices)
    print("Recovered positive price rows:", len(recovered))
    print("Invalid files:", len(invalid_files))

    if not recovered:
        raise RuntimeError("No usable archived prices found. Source unchanged.")

    recovered_df = pd.DataFrame(recovered, columns=REQUIRED)

    # Combine original and recovered records.
    combined = pd.concat(
        [existing[REQUIRED], recovered_df],
        ignore_index=True
    )

    combined["market_id"] = pd.to_numeric(
        combined["market_id"], errors="coerce"
    )
    combined["modal_price"] = pd.to_numeric(
        combined["modal_price"], errors="coerce"
    )
    combined["arrival_date"] = pd.to_datetime(
        combined["arrival_date"], errors="coerce"
    )
    combined["retrieved_at_parsed"] = pd.to_datetime(
        combined["retrieved_at"], errors="coerce", utc=True, format="mixed"
    )

    keys = [
        "market_id", "commodity", "variety", "arrival_date"
    ]

    before = len(combined)

    combined = combined.dropna(
        subset=["market_id", "commodity", "variety", "arrival_date"]
    )

    combined = combined.sort_values(
        "retrieved_at_parsed",
        na_position="first"
    )

    combined = combined.drop_duplicates(keys, keep="last")

    combined = combined.drop(
        columns=["retrieved_at_parsed"]
    )

    combined["market_id"] = combined["market_id"].astype(int)

    # Create a timestamped backup before replacing the source.
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = SOURCE.with_name(
        f"live_variety_prices_backup_{timestamp}.csv"
    )

    shutil.copy2(SOURCE, backup)

    combined.to_csv(SOURCE, index=False)

    print("\n========== RECOVERY COMPLETE ==========")
    print("Original rows:", len(existing))
    print("Recovered rows extracted:", len(recovered_df))
    print("Combined rows before deduplication:", before)
    print("Final rows:", len(combined))
    print("Rows removed by deduplication:", before - len(combined))
    print("Backup:", backup)
    print("Updated source:", SOURCE)

    print("\nFinal date range:")
    print(combined["arrival_date"].min(), "to", combined["arrival_date"].max())

    print("\nFinal commodity summary:")
    print(
        combined.groupby("commodity").agg(
            rows=("modal_price", "size"),
            markets=("market_id", "nunique"),
            reporting_dates=("arrival_date", "nunique")
        ).to_string()
    )

    print("\nRecovered observations by commodity:")
    print(
        recovered_df.groupby("commodity").agg(
            rows=("modal_price", "size"),
            markets=("market_id", "nunique"),
            dates=("arrival_date", "nunique")
        ).to_string()
    )

    if invalid_files:
        print("\nFirst invalid files:")
        for item in invalid_files[:10]:
            print(item)


if __name__ == "__main__":
    main()
