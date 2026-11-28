
"""STEP 3 - Aggregate variety rows -> mandi-day -> district-day -> calendar panel.

The source has no arrivals quantity, so prices are not arrival-weighted.

Aggregation:
1. Variety/grade rows -> mandi-day: equal-weight mean.
2. Mandi-day -> district-day: equal-weight mean across reporting mandis.
3. District-day -> calendar panel: missing dates remain NaN.
"""

import logging

import pandas as pd

from . import config

log = logging.getLogger(__name__)

MARKET_KEYS = [
    "arrival_date", "district", "market", "commodity"
]

DISTRICT_KEYS = [
    "arrival_date", "district", "commodity"
]


def _check_columns(df, required, module_name):
    """Check that the input contains the required columns."""
    missing = [column for column in required if column not in df.columns]

    if missing:
        raise ValueError(
            f"{module_name}: missing required columns: {missing}"
        )


def market_daily(clean):
    """
    One row per date, district, market and commodity.

    Prices are equal-weight averages across usable variety/grade rows.
    A median is also retained for comparison.
    """

    _check_columns(
        clean,
        MARKET_KEYS + [
            "usable", "modal_price", "min_price",
            "max_price", "variety", "grade"
        ],
        "market_daily"
    )

    # Only aggregation-eligible records enter the calculation.
    u = clean.loc[clean["usable"].fillna(False)].copy()

    if u.empty:
        raise ValueError(
            "market_daily: no usable rows available for aggregation."
        )

    invalid_keys = u[MARKET_KEYS].isna().any(axis=1)

    for column in ["district", "market", "commodity"]:
        invalid_keys = invalid_keys | (
            u[column].astype("string").str.strip().eq("")
        )

    if invalid_keys.any():
        raise ValueError(
            f"market_daily: {int(invalid_keys.sum())} usable rows "
            "have missing aggregation keys. Review clean.py."
        )
    
    out = (
        u.groupby(MARKET_KEYS, dropna=False)
        .agg(
            mandi_modal_price=("modal_price", "mean"),
            mandi_modal_price_median=("modal_price", "median"),
            mandi_min_price=("min_price", "mean"),
            mandi_max_price=("max_price", "mean"),
            n_rows=("modal_price", "size"),
            n_varieties=("variety", "nunique"),
            n_grades=("grade", "nunique")
        )
        .reset_index()
    )

    log.info(
        "market_daily: %s mandi-days from %s usable rows",
        f"{len(out):,}",
        f"{len(u):,}"
    )

    return out


def district_daily(mkt):
    """
    One row per date, district and commodity.

    Every reporting mandi receives equal weight.
    price_mean is the primary provisional district target.
    price_median is retained as a comparison measure.
    """

    _check_columns(
        mkt,
        MARKET_KEYS + [
            "mandi_modal_price",
            "n_rows"
        ],
        "district_daily"
    )

    if mkt.empty:
        raise ValueError(
            "district_daily: no mandi-day records available."
        )

    # Each market-day should appear only once.
    duplicate_mask = mkt.duplicated(MARKET_KEYS, keep=False)

    if duplicate_mask.any():
        examples = mkt.loc[
            duplicate_mask, MARKET_KEYS
        ].head(5)

        raise ValueError(
            "district_daily: duplicate mandi-day keys found. "
            "Check market_daily output. Examples:\n"
            f"{examples.to_string(index=False)}"
        )

    out = (
        mkt.groupby(DISTRICT_KEYS, dropna=False)
        .agg(
            price_mean=("mandi_modal_price", "mean"),
            price_median=("mandi_modal_price", "median"),
            price_sd=("mandi_modal_price", "std"),
            price_min=("mandi_modal_price", "min"),
            price_max=("mandi_modal_price", "max"),
            n_mandis=("market", "nunique"),
            n_source_rows=("n_rows", "sum")
        )
        .reset_index()
    )

    # Preserve the existing target column for downstream compatibility.
    # Despite its name, this is the mean of reporting mandi prices,
    # not a statistical mode.
    out["district_modal_price"] = out["price_mean"]

    log.info(
        "district_daily: %s district-days",
        f"{len(out):,}"
    )

    return out


def build_panel(dd, min_obs=config.MIN_OBS_DAYS, start=None):
    """
    Build a complete daily calendar for each eligible district-commodity series.

    Eligibility is based on distinct observed dates, not row count.
    Missing dates remain NaN and are never forward-filled.

    Returns:
        panel: complete daily calendar panel
        thin: series excluded for having fewer than min_obs observed days
    """

    required = DISTRICT_KEYS + [
        "district_modal_price", "n_mandis"
    ]

    _check_columns(dd, required, "build_panel")

    if dd.empty:
        raise ValueError(
            "build_panel: district_daily input is empty."
        )

    if min_obs < 1:
        raise ValueError("min_obs must be at least 1.")

    d = dd.copy()

    d["arrival_date"] = pd.to_datetime(
        d["arrival_date"], errors="coerce"
    ).dt.normalize()

    if d["arrival_date"].isna().any():
        raise ValueError(
            "build_panel: district_daily contains invalid dates."
        )

    if d[["district", "commodity"]].isna().any().any():
        raise ValueError(
            "build_panel: district or commodity contains missing values."
        )

    # One row per district, commodity and calendar date is essential.
    duplicate_mask = d.duplicated(DISTRICT_KEYS, keep=False)

    if duplicate_mask.any():
        examples = d.loc[
            duplicate_mask, DISTRICT_KEYS
        ].head(5)

        raise ValueError(
            "build_panel: duplicate district-day records found. "
            "Resolve these before building the panel. Examples:\n"
            f"{examples.to_string(index=False)}"
        )

    # Count actual distinct observed dates.
    counts = (
        d.groupby(["district", "commodity"])["arrival_date"]
        .nunique()
        .rename("n_obs")
        .reset_index()
    )

    keep = counts.loc[
        counts["n_obs"] >= min_obs,
        ["district", "commodity"]
    ]

    thin = (
        counts.loc[counts["n_obs"] < min_obs]
        .sort_values("n_obs")
        .reset_index(drop=True)
    )

    # Construct the common calendar.
    first_day = d["arrival_date"].min()
    last_day = d["arrival_date"].max()

    if start is not None:
        start = pd.Timestamp(start).normalize()
        first_day = max(first_day, start)

    if first_day > last_day:
        raise ValueError(
            "build_panel: configured start date is later "
            "than the latest observed date."
        )

    calendar = pd.DataFrame({
        "arrival_date": pd.date_range(
            first_day, last_day, freq="D"
        )
    })

    if keep.empty:
        log.warning(
            "build_panel: no series meet the minimum "
            "observation requirement of %d days.",
            min_obs
        )

        return pd.DataFrame(), thin

    # Create every date for every eligible series.
    panel = (
        keep.merge(calendar, how="cross")
        .merge(
            d,
            on=DISTRICT_KEYS,
            how="left",
            validate="one_to_one"
        )
    )

    # 1 = at least one mandi reported a price on that date.
    panel["observed"] = (
        panel["n_mandis"].notna().astype("int8")
    )

    # 1 = date lies between the series' first and last observations.
    span = (
        d.groupby(["district", "commodity"])["arrival_date"]
        .agg(
            first_obs="min",
            last_obs="max"
        )
        .reset_index()
    )

    panel = panel.merge(
        span,
        on=["district", "commodity"],
        how="left",
        validate="many_to_one"
    )

    panel["in_window"] = (
        panel["arrival_date"].ge(panel["first_obs"])
        & panel["arrival_date"].le(panel["last_obs"])
    ).astype("int8")

    panel = (
        panel.drop(columns=["first_obs", "last_obs"])
        .sort_values(
            ["commodity", "district", "arrival_date"]
        )
        .reset_index(drop=True)
    )

    log.info(
        "panel: %d series x %d days = %s rows; "
        "%d thin series left out",
        len(keep),
        len(calendar),
        f"{len(panel):,}",
        len(thin)
    )

    return panel, thin
