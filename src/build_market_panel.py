
"""Build a complete daily panel for every mandi-commodity series.

Input:
    data/processed/market_daily.csv

Outputs:
    data/processed/market_panel.parquet
    reports/data_quality/market_series_coverage.csv
    reports/data_quality/market_series_not_yet_eligible.csv
    reports/data_quality/market_series_status_summary.csv

Missing reporting days remain NaN. No forward filling or zero filling.

History and reporting freshness are classified separately.
Freshness is measured against the latest date in the source dataset.
"""

import argparse
import logging

import numpy as np
import pandas as pd

from . import config

log = logging.getLogger(__name__)

KEYS = ["district", "market", "commodity"]
DATE_COL = "arrival_date"
PRICE_COL = "mandi_modal_price"

REQUIRED_COLUMNS = [
    DATE_COL,
    *KEYS,
    PRICE_COL,
    "mandi_modal_price_median",
    "mandi_min_price",
    "mandi_max_price",
    "n_rows",
    "n_varieties",
    "n_grades",
]


def load_market_daily(path=config.MARKET_DAILY):
    """Load and validate the existing mandi-day table."""

    df = pd.read_csv(path)

    missing = sorted(set(REQUIRED_COLUMNS) - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df[DATE_COL] = pd.to_datetime(df[DATE_COL], errors="coerce")

    if df[DATE_COL].isna().any():
        raise ValueError("Invalid or missing arrival_date values found.")

    for col in KEYS:
        df[col] = df[col].astype("string").str.strip()

        if df[col].isna().any() or df[col].eq("").any():
            raise ValueError(f"Missing or blank values found in {col}.")

    df[PRICE_COL] = pd.to_numeric(df[PRICE_COL], errors="coerce")

    invalid_prices = (
        df[PRICE_COL].isna()
        | ~np.isfinite(df[PRICE_COL])
        | (df[PRICE_COL] <= 0)
    )

    if invalid_prices.any():
        raise ValueError(
            f"{int(invalid_prices.sum())} invalid mandi prices found. "
            "Inspect market_daily.csv before building the panel."
        )

    duplicate_count = df.duplicated([DATE_COL, *KEYS]).sum()

    if duplicate_count:
        raise ValueError(
            f"Found {duplicate_count} duplicate mandi-day keys."
        )

    return df.sort_values([*KEYS, DATE_COL]).reset_index(drop=True)


def classify_series(
    observations,
    days_since_last_observation,
    min_observations=365,
    emerging_min_observations=30,
    freshness_days=7,
):
    """Classify history sufficiency and reporting freshness separately."""

    if observations >= min_observations:
        history_status = "ESTABLISHED"
    elif observations >= emerging_min_observations:
        history_status = "EMERGING"
    else:
        history_status = "INSUFFICIENT_HISTORY"

    reporting_status = (
        "RECENT"
        if days_since_last_observation <= freshness_days
        else "STALE"
    )

    if reporting_status == "STALE":
        series_status = "STALE"
    elif history_status == "INSUFFICIENT_HISTORY":
        series_status = "INSUFFICIENT_HISTORY"
    elif history_status == "ESTABLISHED":
        series_status = "ESTABLISHED_CANDIDATE"
    else:
        series_status = "EMERGING_CANDIDATE"

    return history_status, reporting_status, series_status


def build_market_panel(
    df,
    min_observations=365,
    emerging_min_observations=30,
    freshness_days=7,
):
    """
    Build a daily calendar for every district-market-commodity series.

    All series are retained. History sufficiency and reporting freshness
    are recorded independently.

    eligible_for_forecasting is retained for backward compatibility.
    It represents the historical observation-count threshold only.
    It does NOT mean the series is currently fresh or production-ready.
    """

    if min_observations < 1:
        raise ValueError("min_observations must be at least 1.")

    if emerging_min_observations < 1:
        raise ValueError(
            "emerging_min_observations must be at least 1."
        )

    if emerging_min_observations >= min_observations:
        raise ValueError(
            "Emerging minimum must be lower than established minimum."
        )

    if freshness_days < 0:
        raise ValueError("freshness_days cannot be negative.")

    if df.empty:
        raise ValueError("Input mandi-day data is empty.")

    source_cutoff = df[DATE_COL].max()

    panel_parts = []
    coverage_rows = []

    grouped = df.groupby(KEYS, sort=True, observed=True)

    for (district, market, commodity), group in grouped:

        group = group.set_index(DATE_COL).sort_index()

        first_date = group.index.min()
        last_date = group.index.max()

        full_dates = pd.date_range(
            start=first_date,
            end=last_date,
            freq="D",
            name=DATE_COL,
        )

        expanded = group.reindex(full_dates)

        # n_rows identifies an actual reporting record.
        observed = expanded["n_rows"].notna()

        observed_days = int(observed.sum())
        calendar_days = len(full_dates)

        days_since_last = int(
            (source_cutoff - last_date).days
        )

        history_status, reporting_status, series_status = (
            classify_series(
                observations=observed_days,
                days_since_last_observation=days_since_last,
                min_observations=min_observations,
                emerging_min_observations=emerging_min_observations,
                freshness_days=freshness_days,
            )
        )

        # Retain the original flag for compatibility with existing code.
        # This flag measures history only, not freshness.
        eligible = observed_days >= min_observations

        expanded["district"] = district
        expanded["market"] = market
        expanded["commodity"] = commodity

        expanded["observed"] = observed.astype("int8")
        expanded["eligible_for_forecasting"] = int(eligible)

        expanded["last_observed_date"] = last_date
        expanded["days_since_last_observation"] = days_since_last
        expanded["fresh_at_source_cutoff"] = int(
            reporting_status == "RECENT"
        )

        expanded["history_status"] = history_status
        expanded["reporting_status"] = reporting_status
        expanded["series_status"] = series_status

        expanded = expanded.reset_index()
        panel_parts.append(expanded)

        coverage_rows.append({
            "district": district,
            "market": market,
            "commodity": commodity,
            "first_observed_date": first_date,
            "last_observed_date": last_date,
            "source_cutoff_date": source_cutoff,
            "observed_days": observed_days,
            "calendar_days": calendar_days,
            "missing_days": calendar_days - observed_days,
            "coverage_pct": round(
                100 * observed_days / calendar_days, 2
            ),
            "days_since_last_observation": days_since_last,
            "fresh_at_source_cutoff": int(
                reporting_status == "RECENT"
            ),
            "history_status": history_status,
            "reporting_status": reporting_status,
            "series_status": series_status,
            "eligible_for_forecasting": int(eligible),
        })

    if not panel_parts:
        raise ValueError("No mandi series were available to build.")

    panel = pd.concat(panel_parts, ignore_index=True)
    coverage = pd.DataFrame(coverage_rows)

    panel = panel.sort_values(
        [*KEYS, DATE_COL]
    ).reset_index(drop=True)

    return panel, coverage


def validate_market_panel(panel, coverage):
    """Run structural and classification checks before saving."""

    if panel.duplicated([DATE_COL, *KEYS]).any():
        raise AssertionError("Duplicate keys found in market panel.")

    for column in [
        "observed",
        "eligible_for_forecasting",
        "fresh_at_source_cutoff",
    ]:
        if not panel[column].isin([0, 1]).all():
            raise AssertionError(f"Invalid values in {column}.")

    missing_days = panel["observed"] == 0

    if panel.loc[missing_days, PRICE_COL].notna().any():
        raise AssertionError(
            "Some unobserved dates contain a mandi price."
        )

    observed_days = panel["observed"] == 1

    if (
        panel.loc[observed_days, PRICE_COL].isna().any()
        or (panel.loc[observed_days, PRICE_COL] <= 0).any()
    ):
        raise AssertionError(
            "Observed dates contain missing or non-positive prices."
        )

    if panel["history_status"].isna().any():
        raise AssertionError("Missing history_status values.")

    if panel["reporting_status"].isna().any():
        raise AssertionError("Missing reporting_status values.")

    if panel["series_status"].isna().any():
        raise AssertionError("Missing series_status values.")

    for column in [
        "eligible_for_forecasting",
        "history_status",
        "reporting_status",
        "series_status",
        "last_observed_date",
        "days_since_last_observation",
    ]:
        counts = panel.groupby(KEYS)[column].nunique(dropna=False)

        if (counts != 1).any():
            raise AssertionError(
                f"Inconsistent {column} within a series."
            )

    if coverage.duplicated(KEYS).any():
        raise AssertionError("Duplicate series in coverage report.")

    if len(coverage) != panel.groupby(KEYS).ngroups:
        raise AssertionError("Coverage report series count mismatch.")

    if coverage["series_status"].isna().any():
        raise AssertionError("Missing series status in coverage report.")

    return True


def main(argv=None):

    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--min-obs",
        type=int,
        default=config.MIN_OBS_DAYS,
        help="Minimum observations for established history.",
    )

    parser.add_argument(
        "--emerging-min-obs",
        type=int,
        default=30,
        help="Minimum observations for emerging history.",
    )

    parser.add_argument(
        "--freshness-days",
        type=int,
        default=7,
        help="Maximum days since last report, relative to source cutoff.",
    )

    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s: %(message)s",
    )

    config.PROC_DIR.mkdir(parents=True, exist_ok=True)
    config.REPORT_DIR.mkdir(parents=True, exist_ok=True)

    log.info("Loading mandi-day data: %s", config.MARKET_DAILY)

    market_daily = load_market_daily()

    log.info(
        "Loaded %s mandi-day records across %s series.",
        f"{len(market_daily):,}",
        market_daily.groupby(KEYS).ngroups,
    )

    log.info(
        "Source cutoff date: %s",
        market_daily[DATE_COL].max().date(),
    )

    panel, coverage = build_market_panel(
        market_daily,
        min_observations=args.min_obs,
        emerging_min_observations=args.emerging_min_obs,
        freshness_days=args.freshness_days,
    )

    validate_market_panel(panel, coverage)

    panel_path = config.PROC_DIR / "market_panel.parquet"

    coverage_path = (
        config.REPORT_DIR / "market_series_coverage.csv"
    )

    thin_path = (
        config.REPORT_DIR / "market_series_not_yet_eligible.csv"
    )

    summary_path = (
        config.REPORT_DIR / "market_series_status_summary.csv"
    )

    panel.to_parquet(panel_path, index=False)
    coverage.to_csv(coverage_path, index=False)

    not_eligible = coverage[
        coverage["eligible_for_forecasting"] == 0
    ].copy()

    not_eligible.to_csv(thin_path, index=False)

    status_summary = (
        coverage.groupby(
            ["history_status", "reporting_status", "series_status"],
            dropna=False,
        )
        .size()
        .reset_index(name="series_count")
        .sort_values(
            ["history_status", "reporting_status", "series_status"]
        )
    )

    status_summary.to_csv(summary_path, index=False)

    total_series = len(coverage)

    log.info("MARKET PANEL BUILD SUCCESSFUL")
    log.info("Panel rows: %s", f"{len(panel):,}")
    log.info("Total mandi-commodity series: %s", total_series)

    log.info(
        "History status:\n%s",
        coverage["history_status"].value_counts().to_string(),
    )

    log.info(
        "Reporting status:\n%s",
        coverage["reporting_status"].value_counts().to_string(),
    )

    log.info(
        "Combined series status:\n%s",
        coverage["series_status"].value_counts().to_string(),
    )

    log.info(
        "Legacy history-only eligible series: %s",
        int(coverage["eligible_for_forecasting"].sum()),
    )

    log.info(
        "Observed panel rows: %s",
        f"{int(panel['observed'].sum()):,}",
    )

    log.info(
        "Missing calendar rows: %s",
        f"{int((panel['observed'] == 0).sum()):,}",
    )

    log.info("Saved panel: %s", panel_path)
    log.info("Saved coverage: %s", coverage_path)
    log.info("Saved ineligible series: %s", thin_path)
    log.info("Saved status summary: %s", summary_path)


if __name__ == "__main__":
    main()
