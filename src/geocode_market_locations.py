from pathlib import Path
import pandas as pd
import time
from geopy.geocoders import Nominatim
from geopy.extra.rate_limiter import RateLimiter

ROOT = Path.cwd()
INPUT = ROOT / "data/processed/integrated_v2_live/integrated_market_daily.parquet"
OUT_DIR = ROOT / "data/intermediate/market_locations"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT = OUT_DIR / "maharashtra_market_coordinates.csv"

df = pd.read_parquet(INPUT, columns=["district", "market"])
locations = (
    df[["district", "market"]]
    .dropna()
    .drop_duplicates()
    .sort_values(["district", "market"])
)

if OUTPUT.exists():
    old = pd.read_csv(OUTPUT)
    done = old.drop_duplicates(["district", "market"])
    print("Previously processed:", len(done))
else:
    done = pd.DataFrame()

records = done.to_dict("records")
completed = set(
    zip(done.get("district", []), done.get("market", []))
)

geolocator = Nominatim(
    user_agent="maharashtra_mandi_research_project"
)

geocode = RateLimiter(
    geolocator.geocode,
    min_delay_seconds=1.1,
    max_retries=2,
    error_wait_seconds=5,
    swallow_exceptions=True
)

def inside_maharashtra(lat, lon):
    return 15.5 <= lat <= 22.1 and 72.5 <= lon <= 80.9

total = len(locations)
new_count = 0

for i, row in enumerate(locations.itertuples(index=False), 1):
    district, market = row

    if (district, market) in completed:
        continue

    query = f"{market}, {district}, Maharashtra, India"

    try:
        result = geocode(query, country_codes="in", timeout=15)

        if result:
            lat, lon = result.latitude, result.longitude
            address = result.raw.get("address", {})
            state = address.get("state", "")

            status = (
                "MATCHED"
                if inside_maharashtra(lat, lon)
                else "REVIEW_OUTSIDE_MAHARASHTRA"
            )

            record = {
                "district": district,
                "market": market,
                "latitude": lat,
                "longitude": lon,
                "geocoded_name": result.address,
                "state_returned": state,
                "status": status
            }
        else:
            record = {
                "district": district,
                "market": market,
                "latitude": None,
                "longitude": None,
                "geocoded_name": None,
                "state_returned": None,
                "status": "NOT_FOUND"
            }

    except Exception as e:
        record = {
            "district": district,
            "market": market,
            "latitude": None,
            "longitude": None,
            "geocoded_name": str(e),
            "state_returned": None,
            "status": "ERROR"
        }

    records.append(record)
    completed.add((district, market))
    new_count += 1

    # Save after every location so the process can resume.
    pd.DataFrame(records).to_csv(OUTPUT, index=False)

    if i % 25 == 0:
        print(f"Processed {i}/{total} | Newly geocoded: {new_count}")

print("\nGEOCODING COMPLETE")
final = pd.read_csv(OUTPUT)
print("Total locations:", len(final))
print("\nStatus:")
print(final["status"].value_counts(dropna=False).to_string())
print("\nOutput:", OUTPUT)
