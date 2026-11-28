
"""
Load the processed district-level daily price panel for analysis and modelling.

This module is the common data-loading entry point for EDA, model training,
evaluation and forecasting.

Missing calendar days remain NaN. Prices are never automatically forward-filled.
"""

import pandas as pd

from . import config


REQUIRED_COLUMNS = [
    "arrival_date",
    "district",
    "commodity",
    "district_modal_price",
    "observed",
    "in_window"
]

SERIES_KEYS = ["district", "commodity", "arrival_date"]


def load_panel(
    commodity=None,
    observed_only=False,
    path=config.DISTRICT_PANEL
):
    """
    Load the complete daily district panel.

    Parameters
    ----------
    commodity : str or None
        Optional commodity filter, e.g. 'WHEAT' or 'MAIZE'.

    observed_only : bool
        If True, return only dates with actual reported prices.

    path : Path or str
        Location of the processed district panel.

    Returns
    -------
    pandas.DataFrame
        Validated district-level price panel.
    """

    if not path.exists():
        raise FileNotFoundError(
            f"District panel not found: {path}. "
            "Run the data pipeline first."
        )

    df = pd.read_csv(path, parse_dates=["arrival_date"])

    # Validate required columns.
    missing = [
        column for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"District panel is missing required columns: {missing}"
        )

    if df.empty:
        raise ValueError("District panel contains no records.")

    # Standardise dates.
    df["arrival_date"] = pd.to_datetime(
        df["arrival_date"], errors="coerce"
    ).dt.normalize()

    if df["arrival_date"].isna().any():
        raise ValueError(
            "District panel contains invalid arrival dates."
        )

    # Standardise identifiers for consistent filtering.
    df["district"] = df["district"].astype("string").str.strip()
    df["commodity"] = df["commodity"].astype("string").str.strip().str.upper()

    if df[["district", "commodity"]].isna().any().any():
        raise ValueError(
            "District panel contains missing district or commodity names."
        )

    if df["district"].eq("").any() or df["commodity"].eq("").any():
        raise ValueError(
            "District panel contains blank district or commodity names."
        )

    # Check one record per district, commodity and date.
    duplicate_count = df.duplicated(SERIES_KEYS).sum()

    if duplicate_count:
        raise ValueError(
            f"District panel contains {duplicate_count} duplicate "
            "district-commodity-date records."
        )

    # Validate observation indicators.
    df["observed"] = pd.to_numeric(
        df["observed"], errors="coerce"
    )

    if not df["observed"].isin([0, 1]).all():
        raise ValueError(
            "The observed column must contain only 0 and 1."
        )

    # Validate target prices.
    df["district_modal_price"] = pd.to_numeric(
        df["district_modal_price"], errors="coerce"
    )

    invalid_observed = (
        df["observed"].eq(1)
        & df["district_modal_price"].isna()
    )

    if invalid_observed.any():
        raise ValueError(
            f"{int(invalid_observed.sum())} observed records "
            "have missing target prices."
        )

    invalid_unobserved = (
        df["observed"].eq(0)
        & df["district_modal_price"].notna()
    )

    if invalid_unobserved.any():
        raise ValueError(
            f"{int(invalid_unobserved.sum())} unobserved records "
            "have target prices. Check panel construction."
        )

    # Apply commodity filter.
    if commodity is not None:
        commodity = commodity.strip().upper()

        df = df.loc[
            df["commodity"].eq(commodity)
        ].copy()

        if df.empty:
            raise ValueError(
                f"No records found for commodity: {commodity}"
            )

    # Keep only actual reporting days when requested.
    if observed_only:
        df = df.loc[df["observed"].eq(1)].copy()

    return (
        df.sort_values(
            ["commodity", "district", "arrival_date"]
        )
        .reset_index(drop=True)
    )


def load_series(
    commodity,
    district,
    path=config.DISTRICT_PANEL
):
    """
    Load one district-commodity series on a complete daily calendar.

    Missing reporting days remain NaN.

    Returns
    -------
    pandas.Series
        Daily price series indexed by calendar date.
    """

    if not commodity or not district:
        raise ValueError(
            "Both commodity and district must be provided."
        )

    commodity = commodity.strip().upper()
    district = district.strip()

    df = load_panel(
        commodity=commodity,
        observed_only=False,
        path=path
    )

    # Case-insensitive district matching.
    selected = df.loc[
        df["district"].str.casefold().eq(district.casefold())
    ].copy()

    if selected.empty:
        available = sorted(df["district"].dropna().unique())

        raise ValueError(
            f"District '{district}' not found for {commodity}. "
            f"Available districts: {available}"
        )

    selected = selected.sort_values("arrival_date")

    series = (
        selected.set_index("arrival_date")["district_modal_price"]
        .asfreq("D")
    )

    series.name = f"{commodity}_{district}_price"

    return series


def lag_calendar(series, days):
    """
    Return the price exactly `days` calendar days earlier.

    Requires a complete daily DatetimeIndex.
    """

    if not isinstance(series.index, pd.DatetimeIndex):
        raise TypeError(
            "Series must have a DatetimeIndex. Use load_series()."
        )

    if not series.index.is_unique:
        raise ValueError(
            "Series contains duplicate dates."
        )

    if not series.index.is_monotonic_increasing:
        raise ValueError(
            "Series dates must be sorted in ascending order."
        )

    if not isinstance(days, int) or days < 1:
        raise ValueError(
            "days must be a positive integer."
        )

    if not (
        series.index.to_series().diff().dropna()
        == pd.Timedelta(days=1)
    ).all():
        raise ValueError(
            "Series is not a complete daily index. "
            "Use load_series()."
        )

    return series.shift(days)


def lag_observed(series, observations):
    """
    Return the price from the previous N reported observations.

    Unlike lag_calendar(), this ignores missing calendar dates.

    Example:
        lag_observed(series, 7) = seventh previous non-missing price.
    """

    if not isinstance(series, pd.Series):
        raise TypeError("Input must be a pandas Series.")

    if not isinstance(observations, int) or observations < 1:
        raise ValueError(
            "observations must be a positive integer."
        )

    # Retain only dates with actual observed prices.
    observed = series.dropna()

    return observed.shift(observations)
