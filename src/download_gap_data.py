from pathlib import Path
from datetime import datetime, timedelta
import requests
import json
import time
import pandas as pd

# ============================================================
# CONFIGURATION
# ============================================================

BASE_URL = (
    "https://api.data.gov.in/resource/"
    "35985678-0d79-46b4-9ed6-6f13308a1d24"
)

API_KEY = "579b464db66ec23bdd000001ccbff313cbb6433144d978b54436025e"

STATE = "Maharashtra"
COMMODITIES = ["Wheat", "Maize"]

START_DATE = datetime(2026, 4, 21)
END_DATE = datetime(2026, 11, 22)

PAGE_SIZE = 500
MAX_RETRIES = 5

RAW_DIR = Path("data/raw/data_gov_in_gap")
OUTPUT_DIR = Path("data/intermediate/data_gov_in_gap")

RAW_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MANIFEST_PATH = OUTPUT_DIR / "download_manifest.csv"

# ============================================================
# SESSION
# ============================================================

session = requests.Session()

session.headers.update({
    "User-Agent": "Mozilla/5.0",
    "Accept": "application/json"
})

# ============================================================
# API REQUEST WITH RETRIES
# ============================================================

def fetch_page(params):

    for attempt in range(1, MAX_RETRIES + 1):

        try:
            response = session.get(
                BASE_URL,
                params=params,
                timeout=(20, 120)
            )

            response.raise_for_status()
            return response.json()

        except Exception as e:

            print(
                f"  Request failed "
                f"(attempt {attempt}/{MAX_RETRIES}): {e}"
            )

            if attempt == MAX_RETRIES:
                raise

            wait = min(15 * attempt, 90)
            print(f"  Retrying in {wait} seconds...")
            time.sleep(wait)

    raise RuntimeError("API request failed.")

# ============================================================
# DOWNLOAD ONE DATE + COMMODITY
# ============================================================

def download_one(date, commodity):

    date_text = date.strftime("%d/%m/%Y")
    date_key = date.strftime("%Y-%m-%d")

    output_file = (
        RAW_DIR / f"{date_key}_{commodity.upper()}.json"
    )

    # Resume: skip completed downloads
    if output_file.exists():

        with open(output_file, "r", encoding="utf-8") as f:
            saved = json.load(f)

        if saved.get("complete") is True:

            print(
                f"  Already downloaded: "
                f"{commodity}, {date_key}"
            )

            return saved

    print(f"\nDownloading {commodity} | {date_key}")

    all_records = []
    offset = 0
    expected_total = None

    while True:

        params = {
            "api-key": API_KEY,
            "format": "json",
            "limit": PAGE_SIZE,
            "offset": offset,
            "filters[State]": STATE,
            "filters[Commodity]": commodity,
            "filters[Arrival_Date]": date_text
        }

        data = fetch_page(params)

        if expected_total is None:
            expected_total = int(data.get("total", 0))

            print("  Expected records:", expected_total)

        records = data.get("records", [])

        if not records and offset < expected_total:
            raise RuntimeError(
                f"Empty page before completion: "
                f"offset={offset}, expected={expected_total}"
            )

        all_records.extend(records)

        print(
            f"  Retrieved {len(records)} records "
            f"(cumulative {len(all_records)}/{expected_total})"
        )

        offset += len(records)

        if len(all_records) >= expected_total:
            break

        if len(records) < PAGE_SIZE:
            raise RuntimeError(
                "Pagination ended before expected total. "
                "Download marked incomplete."
            )

        time.sleep(1.5)

    if len(all_records) != expected_total:
        raise RuntimeError(
            f"Record count mismatch: "
            f"{len(all_records)} downloaded, "
            f"{expected_total} expected"
        )

    result = {
        "complete": True,
        "date": date_key,
        "commodity": commodity,
        "state": STATE,
        "expected_total": expected_total,
        "downloaded_records": len(all_records),
        "records": all_records
    }

    # Save only after the complete date/commodity download
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False)

    print("  SAVED:", output_file)

    return result

# ============================================================
# MAIN DOWNLOAD
# ============================================================

manifest = []

date = START_DATE

while date <= END_DATE:

    for commodity in COMMODITIES:

        try:

            result = download_one(date, commodity)

            manifest.append({
                "date": date.strftime("%Y-%m-%d"),
                "commodity": commodity,
                "status": "COMPLETE",
                "expected_records": result["expected_total"],
                "downloaded_records": result["downloaded_records"]
            })

        except Exception as e:

            print("\nDOWNLOAD FAILED:")
            print(date.strftime("%Y-%m-%d"), commodity, repr(e))

            manifest.append({
                "date": date.strftime("%Y-%m-%d"),
                "commodity": commodity,
                "status": "FAILED",
                "expected_records": None,
                "downloaded_records": None
            })

        # Save progress after every date/commodity
        pd.DataFrame(manifest).to_csv(
            MANIFEST_PATH,
            index=False
        )

        time.sleep(2)

    date += timedelta(days=1)

# ============================================================
# REBUILD MANIFEST FROM ALL CHECKPOINTS
# ============================================================

print("\nRebuilding final dataset from completed downloads...")

all_records = []
final_manifest = []

for file in sorted(RAW_DIR.glob("*.json")):

    try:

        with open(file, "r", encoding="utf-8") as f:
            saved = json.load(f)

        if saved.get("complete") is not True:
            continue

        records = saved.get("records", [])

        all_records.extend(records)

        final_manifest.append({
            "date": saved["date"],
            "commodity": saved["commodity"],
            "status": "COMPLETE",
            "expected_records": saved["expected_total"],
            "downloaded_records": len(records)
        })

    except Exception as e:
        print("Could not read:", file, repr(e))

# ============================================================
# SAVE FINAL DATA
# ============================================================

if all_records:

    df = pd.DataFrame(all_records)

    csv_path = OUTPUT_DIR / "maharashtra_wheat_maize_gap.csv"

    df.to_csv(csv_path, index=False)

    print("\nCSV SAVED:", csv_path)

    parquet_path = (
        OUTPUT_DIR / "maharashtra_wheat_maize_gap.parquet"
    )

    try:
        df.to_parquet(parquet_path, index=False)
        print("PARQUET SAVED:", parquet_path)

    except Exception as e:
        print("Parquet could not be saved:", repr(e))
        print("CSV and raw JSON files are preserved.")

    print("\nFINAL RECORD COUNT:", len(df))
    print("COMMODITY COUNTS:")
    print(df["Commodity"].value_counts())

else:
    print("\nNo completed records available yet.")

final_manifest_df = pd.DataFrame(final_manifest)

final_manifest_df.to_csv(
    MANIFEST_PATH,
    index=False
)

print("\nMANIFEST:", MANIFEST_PATH)
print("RAW CHECKPOINTS:", RAW_DIR)
print("\nDOWNLOAD PROCESS FINISHED.")

