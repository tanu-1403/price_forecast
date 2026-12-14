
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

files = {
    "Live market daily": ROOT / "data/intermediate/agmarknet_live/live_market_daily.csv",
    "Live district daily": ROOT / "data/intermediate/agmarknet_live/live_district_daily.csv",
    "Integrated market": ROOT / "data/processed/integrated_v2_live/integrated_market_daily.parquet",
    "Integrated district": ROOT / "data/processed/integrated_v2_live/integrated_district_daily.parquet",
}

for name, path in files.items():
    print("\n" + "=" * 65)
    print(name)
    print("=" * 65)

    if not path.exists():
        print("FILE NOT FOUND:", path)
        continue

    if path.suffix == ".parquet":
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path)

    print("Rows:", len(df))
    print("Columns:", list(df.columns))

    date_col = next(
        (c for c in ["arrival_date", "date", "price_date"] if c in df.columns),
        None
    )

    if date_col:
        dates = pd.to_datetime(df[date_col], errors="coerce")
        print("Earliest date:", dates.min())
        print("Latest date:", dates.max())
        print("Rows on latest date:", (dates == dates.max()).sum())
    else:
        print("No recognized date column found.")
