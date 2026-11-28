
"""STEP 2 - Standardise and VALIDATE rows.

Nothing is deleted. Original district/market values are preserved.
Suspicious records receive flags, and `usable` identifies rows eligible
for aggregation.
"""

import logging

import pandas as pd

from . import config

log = logging.getLogger(__name__)

REQUIRED = [
    "state", "district", "market", "commodity", "variety", "grade",
    "arrival_date", "min_price", "max_price", "modal_price"
]

FLAGS = [
    "flag_bad_date",
    "flag_missing_district_or_market",
    "flag_district_unmapped",
    "flag_missing_modal",
    "flag_nonpositive_modal",
    "flag_missing_min_or_max",
    "flag_min_gt_modal",
    "flag_modal_gt_max",
    "flag_min_gt_max",
    "flag_price_outlier",
    "flag_key_dup",
    "flag_exact_dup"
]

# These flags prevent a row from entering aggregation.
# Mapping and incomplete min/max information are review flags only.
EXCLUDING_FLAGS = [
    "flag_bad_date",
    "flag_missing_district_or_market",
    "flag_missing_modal",
    "flag_nonpositive_modal",
    "flag_min_gt_modal",
    "flag_modal_gt_max",
    "flag_min_gt_max",
    "flag_price_outlier",
    "flag_exact_dup"
]


def _text(series):
    """Standardise text for processing without changing the raw columns."""
    return (
        series.astype("string")
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )


def _normalise_name(series):
    """Normalised key used only for matching district names."""
    return _text(series).str.upper()


def load_district_map(path=config.DISTRICT_MAP):
    """Load the source-to-canonical district mapping file."""
    if not path.exists():
        return pd.DataFrame(
            columns=["source_name", "canonical_name", "status", "note"]
        )

    dmap = pd.read_csv(path, dtype=str, keep_default_na=False)

    required_map_columns = {"source_name", "canonical_name"}
    missing = required_map_columns - set(dmap.columns)

    if missing:
        raise ValueError(
            f"District map is missing columns: {sorted(missing)}"
        )

    return dmap


def _district_lookup(dmap):
    """Build a case-insensitive lookup using only nonblank canonical names."""
    if dmap is None or dmap.empty:
        return {}

    m = dmap.copy()

    m["source_key"] = _normalise_name(m["source_name"])
    m["canonical_name"] = _text(m["canonical_name"])

    m = m[
        m["source_key"].notna()
        & m["source_key"].ne("")
        & m["canonical_name"].notna()
        & m["canonical_name"].ne("")
    ]

    # If a source name appears more than once, use its last mapping entry.
    m = m.drop_duplicates("source_key", keep="last")

    return dict(zip(m["source_key"], m["canonical_name"]))


def apply_district_map(df, dmap):
    """Apply canonical district names and flag names needing review."""
    lookup = _district_lookup(dmap)

    source_keys = _normalise_name(df["district"])
    mapped = source_keys.map(lookup)

    df["flag_district_unmapped"] = (
        source_keys.isna()
        | source_keys.eq("")
        | mapped.isna()
    )

    df["district"] = mapped.fillna(df["district"]).astype("string")

    return df


def outlier_flag(
    df,
    low=config.OUTLIER_LOW,
    high=config.OUTLIER_HIGH,
    window=config.OUTLIER_WINDOW_DAYS
):
    """
    Flag prices outside the configured multiples of a trailing median.

    The reference for a date uses only earlier calendar days.
    The current date is excluded to prevent look-ahead information.
    """
    flag = pd.Series(False, index=df.index, dtype=bool)

    valid = (
        df["modal_price"].gt(0)
        & df["arrival_date"].notna()
        & df["commodity"].notna()
        & df["commodity"].ne("")
    )

    for _, group in df.loc[valid].groupby("commodity"):
        daily = (
            group.groupby("arrival_date")["modal_price"]
            .median()
            .sort_index()
        )

        if daily.empty:
            continue

        calendar = pd.date_range(
            start=daily.index.min(),
            end=daily.index.max(),
            freq="D"
        )

        daily = daily.reindex(calendar)

        # Shift by one day: today's prices cannot influence today's reference.
        reference = (
            daily.rolling(
                window=window,
                min_periods=5,
                center=False
            )
            .median()
            .shift(1)
        )

        row_reference = group["arrival_date"].map(reference)
        ratio = group["modal_price"].div(row_reference)

        group_flags = (
            row_reference.notna()
            & ((ratio < low) | (ratio > high))
        )

        flag.loc[group.index] = group_flags.fillna(False).to_numpy()

    return flag


def clean_prices(raw, dmap=None):
    """Return (validated_dataframe, summary_dictionary)."""

    d = raw.copy().reset_index(drop=True)

    # Standardise column names.
    d.columns = [str(c).strip().lower() for c in d.columns]
    d = d.rename(columns={"filename": "source_file"})

    missing = [c for c in REQUIRED if c not in d.columns]

    if missing:
        raise ValueError(
            f"Columns missing from extracted data: {missing}. "
            f"Found: {list(d.columns)}"
        )

    # Preserve original source values before standardising.
    d["district_raw"] = d["district"].copy()
    d["market_raw"] = d["market"].copy()

    # Standardise text columns for consistent processing.
    text_columns = [
        "state", "district", "market",
        "commodity", "variety", "grade"
    ]

    for column in text_columns:
        d[column] = _text(d[column])

    d["state"] = d["state"].str.upper()
    d["commodity"] = d["commodity"].str.upper()

    # Apply canonical district names.
    district_map = dmap if dmap is not None else load_district_map()
    d = apply_district_map(d, district_map)

    # Standardise dates and numeric prices.
    d["arrival_date"] = pd.to_datetime(
        d["arrival_date"],
        errors="coerce"
    ).dt.normalize()

    for column in ["min_price", "max_price", "modal_price"]:
        d[column] = pd.to_numeric(d[column], errors="coerce")

    # Validation flags.
    d["flag_bad_date"] = d["arrival_date"].isna()

    d["flag_missing_district_or_market"] = (
        d["district"].isna()
        | d["market"].isna()
        | d["district"].eq("")
        | d["market"].eq("")
    )

    d["flag_missing_modal"] = d["modal_price"].isna()

    d["flag_nonpositive_modal"] = (
        d["modal_price"].notna()
        & d["modal_price"].le(0)
    )

    d["flag_missing_min_or_max"] = (
        d["min_price"].isna()
        | d["max_price"].isna()
    )

    d["flag_min_gt_modal"] = (
        d["min_price"].notna()
        & d["modal_price"].notna()
        & d["min_price"].gt(d["modal_price"])
    )

    d["flag_modal_gt_max"] = (
        d["modal_price"].notna()
        & d["max_price"].notna()
        & d["modal_price"].gt(d["max_price"])
    )

    d["flag_min_gt_max"] = (
        d["min_price"].notna()
        & d["max_price"].notna()
        & d["min_price"].gt(d["max_price"])
    )

    # Trailing outlier reference: no future observations are used.
    d["flag_price_outlier"] = outlier_flag(d)

    # Duplicate checks.
    key = [
        "arrival_date", "district", "market",
        "commodity", "variety", "grade"
    ]

    d["flag_key_dup"] = d.duplicated(key, keep=False)

    exact_key = key + ["min_price", "max_price", "modal_price"]

    # Preserve the first exact copy; flag and exclude subsequent copies.
    d["flag_exact_dup"] = d.duplicated(exact_key, keep="first")

    # A row is usable only if none of the exclusion flags is raised.
    d["usable"] = ~d[EXCLUDING_FLAGS].any(axis=1)

    summary = {
        "rows": int(len(d)),
        "usable_rows": int(d["usable"].sum()),
        **{flag: int(d[flag].sum()) for flag in FLAGS}
    }

    log.info(
        "clean: %s rows, %s usable. Flags: %s",
        f"{summary['rows']:,}",
        f"{summary['usable_rows']:,}",
        {
            key: value
            for key, value in summary.items()
            if key.startswith("flag_") and value
        }
    )

    return d, summary


def district_review_list(clean, dmap=None):
    """
    Return district names needing mapping review, with their row counts.

    Includes names absent from the mapping file as well as names whose
    canonical mapping is blank.
    """
    district_map = dmap if dmap is not None else load_district_map()
    lookup = _district_lookup(district_map)

    counts = (
        clean.groupby("district_raw", dropna=False)
        .size()
        .rename("rows")
        .reset_index()
    )

    raw_keys = _normalise_name(counts["district_raw"])

    counts["needs_review"] = (
        raw_keys.isna()
        | raw_keys.eq("")
        | ~raw_keys.isin(lookup.keys())
    )

    return counts.sort_values("rows", ascending=False)
