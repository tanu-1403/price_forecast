
from pathlib import Path
import pandas as pd

ROOT = Path(".")
OUT = ROOT / "data/processed/date_coverage_audit"
OUT.mkdir(parents=True, exist_ok=True)

SOURCES = {
    "HISTORICAL": ROOT / "data/intermediate/maha_wheat_maize_raw.parquet",
    "RECOVERED_GAP": ROOT / "data/intermediate/data_gov_in_gap/maharashtra_wheat_maize_gap.parquet",
    "LIVE_MARKET": ROOT / "data/intermediate/agmarknet_live/live_market_daily.csv",
}

def load_source(name, path):
    if not path.exists():
        print(f"\n{name}: FILE NOT FOUND: {path}")
        return None

    df = (
        pd.read_parquet(path)
        if path.suffix.lower() == ".parquet"
        else pd.read_csv(path, low_memory=False)
    )

    date_col = next(
        (c for c in ["arrival_date", "Arrival_Date"] if c in df.columns),
        None
    )
    if date_col is None:
        print(f"\n{name}: No date column found. Columns: {list(df.columns)}")
        return None

    df["audit_date"] = pd.to_datetime(df[date_col], errors="coerce").dt.normalize()

    commodity_col = next(
        (c for c in ["commodity", "Commodity"] if c in df.columns),
        None
    )
    if commodity_col:
        df["audit_commodity"] = df[commodity_col].astype(str).str.upper().str.strip()
    else:
        df["audit_commodity"] = "UNKNOWN"

    df = df[df["audit_date"].notna()].copy()

    print(f"\n{'=' * 65}")
    print(name)
    print(f"File: {path}")
    print(f"Rows: {len(df):,}")
    print(f"Date range: {df['audit_date'].min().date()} to {df['audit_date'].max().date()}")
    print(f"Unique dates: {df['audit_date'].nunique():,}")

    return df

all_daily = []

for name, path in SOURCES.items():
    df = load_source(name, path)

    if df is None:
        continue

    # Overall daily coverage
    daily = (
        df.groupby("audit_date")
        .agg(
            total_rows=("audit_date", "size"),
            commodities=("audit_commodity", "nunique")
        )
        .reset_index()
    )
    daily["source"] = name
    all_daily.append(daily)

    # Commodity-wise coverage
    print("\nCommodity-wise coverage:")
    print(
        df.groupby("audit_commodity")
        .agg(
            rows=("audit_date", "size"),
            unique_dates=("audit_date", "nunique"),
            first_date=("audit_date", "min"),
            last_date=("audit_date", "max")
        )
        .to_string()
    )

    # Missing calendar dates between first and last observation
    print("\nCalendar dates with ZERO records:")
    full_dates = pd.date_range(
        df["audit_date"].min(),
        df["audit_date"].max(),
        freq="D"
    )
    missing = full_dates.difference(pd.DatetimeIndex(df["audit_date"].unique()))

    print("Count:", len(missing))
    if len(missing):
        print([d.strftime("%Y-%m-%d") for d in missing[:50]])

    # Date coverage separately for each commodity
    for commodity, group in df.groupby("audit_commodity"):
        dates = pd.DatetimeIndex(group["audit_date"].unique()).sort_values()
        expected = pd.date_range(dates.min(), dates.max(), freq="D")
        missing_commodity = expected.difference(dates)

        print(
            f"{commodity}: {len(dates)} observed dates; "
            f"{len(missing_commodity)} calendar dates without records"
        )

# Combined daily coverage report
if all_daily:
    combined = pd.concat(all_daily, ignore_index=True)
    combined.to_csv(OUT / "source_daily_coverage.csv", index=False)

# Live mandi-level reporting gaps
live_path = SOURCES["LIVE_MARKET"]
if live_path.exists():
    live = load_source("LIVE_MARKET_MANDI_CHECK", live_path)

    if live is not None:
        required = {"market_name", "commodity", "audit_date"}

        if required.issubset(live.columns):
            live["series"] = (
                live["market_name"].astype(str).str.strip()
                + " | "
                + live["audit_commodity"]
            )

            gap_rows = []

            for series, group in live.groupby("series"):
                dates = pd.DatetimeIndex(
                    group["audit_date"].unique()
                ).sort_values()

                if len(dates) < 2:
                    continue

                differences = dates.to_series().diff().dt.days

                for date, gap_days in differences.items():
                    if pd.notna(gap_days) and gap_days > 1:
                        gap_rows.append({
                            "series": series,
                            "previous_observation": (
                                date - pd.Timedelta(days=int(gap_days))
                            ),
                            "next_observation": date,
                            "calendar_days_between": int(gap_days) - 1
                        })

            gaps = pd.DataFrame(gap_rows)

            if not gaps.empty:
                gaps = gaps.sort_values(
                    "calendar_days_between", ascending=False
                )
                gaps.to_csv(OUT / "live_mandi_reporting_gaps.csv", index=False)
                print("\nLargest live mandi reporting gaps:")
                print(gaps.head(25).to_string(index=False))
            else:
                print("\nNo multi-day gaps found in individual live mandi series.")

# Check actual live collection archive folders
archive = ROOT / "data/raw/agmarknet_live"

print("\n" + "=" * 65)
print("LIVE COLLECTION ARCHIVE CHECK")

if archive.exists():
    folders = sorted(
        p.name for p in archive.iterdir()
        if p.is_dir()
    )
    print("Archive date folders:", len(folders))
    print("First folders:", folders[:10])
    print("Last folders:", folders[-15:])
else:
    print("Live archive folder not found:", archive)

# Check collection run logs
logs = ROOT / "logs/live_collection_runs"

print("\nLIVE COLLECTION RUN LOGS")
if logs.exists():
    files = sorted(logs.glob("*.csv"))
    print("Log files:", len(files))
    for p in files[-10:]:
        print(p.name)
else:
    print("No collection run log folder found.")

print("\n" + "=" * 65)
print("AUDIT COMPLETE")
print("Reports saved to:", OUT.resolve())
