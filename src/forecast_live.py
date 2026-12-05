
"""
Live Maharashtra mandi and district price forecasting.

Run from the project root:
    python -m src.forecast_live

This module is separate from the historical forecasting pipeline.
It reads historical panels and live AGMARKNET aggregates, and writes
only to output/live_forecasts/.

Forecast horizon: five upcoming reporting observations, not calendar days.

Gap safeguard:
    If the first live arrival date is more than 45 calendar days after the
    last historical observation, recent live observations form a new
    forecasting context. Historical observations still train Linear
    Regression, but are not mixed into recent lag features.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from . import config


# ---------------------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------------------

HORIZON = 5
MAX_LAG = 30
LONG_GAP_DAYS = 45

MIN_HISTORICAL_OBSERVATIONS = int(
    getattr(config, "MIN_OBS_DAYS", 365)
)

MIN_MARKET_LINEAR_TRAIN_ROWS = 100
MIN_DISTRICT_LINEAR_TRAIN_ROWS = 50

MARKET_PANEL_PATH = Path(config.PROC_DIR) / "market_panel.parquet"
DISTRICT_PANEL_PATH = Path(config.DISTRICT_PANEL)

LIVE_MARKET_PATH = Path(
    "data/intermediate/agmarknet_live/live_market_daily.csv"
)

MARKET_CROSSWALK_PATH = Path(
    "config/agmarknet_market_crosswalk.csv"
)

DISTRICT_CROSSWALK_PATH = Path(
    "config/agmarknet_district_crosswalk.csv"
)

OUTPUT_DIR = Path("output/live_forecasts")

MARKET_OUTPUT = OUTPUT_DIR / "market_forecasts.csv"
DISTRICT_OUTPUT = OUTPUT_DIR / "district_forecasts.csv"
QUALITY_OUTPUT = OUTPUT_DIR / "forecast_data_quality.csv"
RUN_SUMMARY_OUTPUT = OUTPUT_DIR / "forecast_run_summary.csv"

ALLOWED_MARKET_STATUSES = {
    "EXACT_NORMALIZED_MATCH",
    "MANUAL_ALIAS_MATCH",
}

ALLOWED_DISTRICT_STATUSES = {
    "MATCHED_FROM_MARKET_CROSSWALK",
    "RESOLVED_MANUAL",
}

FEATURES = [
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_30",
    "rolling_mean_7",
    "rolling_mean_30",
]

logging.basicConfig(
    level=getattr(
        logging,
        getattr(config, "LOG_LEVEL", "INFO"),
    ),
    format="%(asctime)s | %(levelname)s | %(message)s",
)

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------
# COMMON HELPERS
# ---------------------------------------------------------------------

def require_file(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found: {path}"
        )


def normalize_district(series):
    """
    Canonicalize the reviewed Murum/Dharashiv district variation.
    Original historical labels remain unchanged in source files.
    """
    return (
        series.astype("string")
        .str.strip()
        .replace({"Murum": "Dharashiv"})
    )


def make_training_frame(values):
    """
    Build supervised lag features using only previous observations.
    """
    frame = pd.DataFrame({
        "target": np.asarray(values, dtype=float)
    })

    frame["lag_1"] = frame["target"].shift(1)
    frame["lag_7"] = frame["target"].shift(7)
    frame["lag_14"] = frame["target"].shift(14)
    frame["lag_30"] = frame["target"].shift(30)

    previous = frame["target"].shift(1)

    frame["rolling_mean_7"] = previous.rolling(7).mean()
    frame["rolling_mean_30"] = previous.rolling(30).mean()

    # No inplace=True: compatible with newer Pandas versions.
    frame = frame.dropna()

    return frame


def make_next_features(history):
    """
    Create features for the next reporting observation.
    """
    if len(history) < MAX_LAG:
        raise ValueError(
            "At least 30 context observations are required."
        )

    h = np.asarray(history, dtype=float)

    return pd.DataFrame(
        [{
            "lag_1": h[-1],
            "lag_7": h[-7],
            "lag_14": h[-14],
            "lag_30": h[-30],
            "rolling_mean_7": float(np.mean(h[-7:])),
            "rolling_mean_30": float(np.mean(h[-30:])),
        }],
        columns=FEATURES,
    )


# ---------------------------------------------------------------------
# MODEL FITTING
# ---------------------------------------------------------------------

def fit_market_linear(historical_values):
    """
    Fit market-level Linear Regression on all available supervised
    observations. This is the final live-model fit, not a backtest.
    """
    frame = make_training_frame(historical_values)

    if len(frame) < MIN_MARKET_LINEAR_TRAIN_ROWS:
        return None

    model = LinearRegression()

    model.fit(
        frame[FEATURES],
        frame["target"],
    )

    return model


def fit_district_linear(historical_values):
    """
    Fit district-level Linear Regression on all available supervised
    observations.
    """
    values = np.asarray(
        historical_values,
        dtype=float,
    )

    if len(values) < max(120, MAX_LAG + 1):
        return None

    X = []
    y = []

    for i in range(MAX_LAG, len(values)):
        history = values[:i]

        X.append([
            history[-1],
            history[-7],
            history[-14],
            history[-30],
            np.mean(history[-7:]),
            np.mean(history[-30:]),
        ])

        y.append(values[i])

    if len(y) < MIN_DISTRICT_LINEAR_TRAIN_ROWS:
        return None

    model = LinearRegression()

    model.fit(
        np.asarray(X),
        np.asarray(y),
    )

    return model


# ---------------------------------------------------------------------
# RECURSIVE FORECASTING
# ---------------------------------------------------------------------

def recursive_forecast(context, linear_model):
    """
    Generate five reporting-observation forecasts.

    Naive:
        Repeats the latest known price.

    Lag-7:
        Uses the seventh previous reporting observation.

    Linear Regression:
        Recursively predicts using lag and rolling features.

    Models are emitted only when sufficient context is available.
    """
    history = list(
        np.asarray(context, dtype=float)
    )

    output = []

    if not history:
        return output

    predictions = {
        "Naive": [],
        "Lag-7 Reporting Benchmark": [],
    }

    # Naive forecast
    naive_history = list(history)

    for _ in range(HORIZON):
        value = float(naive_history[-1])

        predictions["Naive"].append(value)
        naive_history.append(value)

    # Lag-7 benchmark
    if len(history) >= 7:

        lag_history = list(history)

        for _ in range(HORIZON):
            value = max(
                0.0,
                float(lag_history[-7]),
            )

            predictions[
                "Lag-7 Reporting Benchmark"
            ].append(value)

            lag_history.append(value)

    # Linear Regression
    if (
        linear_model is not None
        and len(history) >= MAX_LAG
    ):

        linear_history = list(history)
        linear_values = []

        for _ in range(HORIZON):

            X_next = make_next_features(
                linear_history
            )

            value = max(
                0.0,
                float(
                    linear_model.predict(X_next)[0]
                ),
            )

            linear_values.append(value)
            linear_history.append(value)

        predictions["Linear Regression"] = (
            linear_values
        )

    for model_name, values in predictions.items():

        for step, value in enumerate(
            values,
            start=1,
        ):

            output.append({
                "model": model_name,
                "forecast_step": step,
                "forecast_price": value,
            })

    return output


# ---------------------------------------------------------------------
# HISTORICAL + LIVE SERIES PREPARATION
# ---------------------------------------------------------------------

def prepare_series(
    historical,
    live,
    date_col,
    price_col,
):
    """
    Prepare training history and recent forecasting context.

    If the historical-to-live gap exceeds 45 days:
        - Historical observations train Linear Regression.
        - Live observations alone form the recent forecast context.

    Otherwise:
        - Historical and live observations are combined chronologically.
    """
    historical = historical[
        [date_col, price_col]
    ].copy()

    live = live[
        [date_col, price_col]
    ].copy()

    historical[date_col] = pd.to_datetime(
        historical[date_col],
        errors="coerce",
    )

    live[date_col] = pd.to_datetime(
        live[date_col],
        errors="coerce",
    )

    historical[price_col] = pd.to_numeric(
        historical[price_col],
        errors="coerce",
    )

    live[price_col] = pd.to_numeric(
        live[price_col],
        errors="coerce",
    )

    # Pandas-compatible filtering without inplace=True.
    historical = historical.dropna(
        subset=[date_col, price_col]
    )

    live = live.dropna(
        subset=[date_col, price_col]
    )

    historical = historical[
        historical[price_col] > 0
    ].sort_values(date_col)

    live = live[
        live[price_col] > 0
    ].sort_values(date_col)

    # One price per series/date.
    historical = (
        historical.groupby(
            date_col,
            as_index=False,
        )[price_col]
        .mean()
        .sort_values(date_col)
    )

    live = (
        live.groupby(
            date_col,
            as_index=False,
        )[price_col]
        .mean()
        .sort_values(date_col)
    )

    # If both sources contain the same date, use live data.
    if not live.empty:
        live_dates = set(live[date_col])

        historical = historical[
            ~historical[date_col].isin(live_dates)
        ]

    historical_values = historical[
        price_col
    ].to_numpy(dtype=float)

    live_values = live[
        price_col
    ].to_numpy(dtype=float)

    if historical.empty:
        return (
            historical_values,
            live_values,
            False,
            np.nan,
            "NO_HISTORICAL_DATE",
        )

    if live.empty:
        return (
            historical_values,
            historical_values,
            False,
            np.nan,
            "NO_LIVE_OBSERVATION",
        )

    gap = int(
        (
            live[date_col].min()
            - historical[date_col].max()
        ).days
    )

    reset = gap > LONG_GAP_DAYS

    if reset:

        context = live_values

        status = (
            "LIVE_CONTEXT_WITH_HISTORICAL_MODEL"
        )

    else:

        combined = pd.concat(
            [historical, live],
            ignore_index=True,
        )

        combined = (
            combined.sort_values(date_col)
            .drop_duplicates(
                date_col,
                keep="last",
            )
        )

        context = combined[
            price_col
        ].to_numpy(dtype=float)

        status = "HISTORICAL_PLUS_LIVE"

    return (
        historical_values,
        context,
        reset,
        gap,
        status,
    )


# ---------------------------------------------------------------------
# LOAD INPUTS
# ---------------------------------------------------------------------

def load_inputs():

    required_files = [
        MARKET_PANEL_PATH,
        DISTRICT_PANEL_PATH,
        LIVE_MARKET_PATH,
        MARKET_CROSSWALK_PATH,
        DISTRICT_CROSSWALK_PATH,
    ]

    for path in required_files:
        require_file(path)

    market_hist = pd.read_parquet(
        MARKET_PANEL_PATH
    )

    district_hist = pd.read_csv(
        DISTRICT_PANEL_PATH
    )

    live_market = pd.read_csv(
        LIVE_MARKET_PATH
    )

    market_cw = pd.read_csv(
        MARKET_CROSSWALK_PATH
    )

    district_cw = pd.read_csv(
        DISTRICT_CROSSWALK_PATH
    )

    return (
        market_hist,
        district_hist,
        live_market,
        market_cw,
        district_cw,
    )


# ---------------------------------------------------------------------
# MARKET-LEVEL FORECASTS
# ---------------------------------------------------------------------

def build_market_forecasts(
    market_hist,
    live_market,
    market_cw,
    district_cw,
):

    required_hist = {
        "arrival_date",
        "district",
        "market",
        "commodity",
        "mandi_modal_price",
        "observed",
        "eligible_for_forecasting",
    }

    missing = required_hist - set(
        market_hist.columns
    )

    if missing:
        raise ValueError(
            f"Market panel missing columns: {sorted(missing)}"
        )

    required_live = {
        "market_id",
        "commodity",
        "arrival_date",
        "mandi_median_price",
        "latest_retrieval",
    }

    missing = required_live - set(
        live_market.columns
    )

    if missing:
        raise ValueError(
            f"Live market file missing columns: {sorted(missing)}"
        )

    # Historical market panel
    hist = market_hist.copy()

    hist["arrival_date"] = pd.to_datetime(
        hist["arrival_date"],
        errors="coerce",
    )

    hist["district"] = normalize_district(
        hist["district"]
    )

    hist["commodity"] = (
        hist["commodity"]
        .astype(str)
        .str.upper()
        .str.strip()
    )

    hist["mandi_modal_price"] = pd.to_numeric(
        hist["mandi_modal_price"],
        errors="coerce",
    )

    hist = hist[
        (
            pd.to_numeric(
                hist["observed"],
                errors="coerce",
            ) == 1
        )
        & (
            pd.to_numeric(
                hist["eligible_for_forecasting"],
                errors="coerce",
            ) == 1
        )
        & hist["mandi_modal_price"].gt(0)
    ].dropna(
        subset=[
            "arrival_date",
            "district",
            "market",
            "commodity",
        ]
    )

    # Live market data
    live = live_market.copy()

    live["market_id"] = pd.to_numeric(
        live["market_id"],
        errors="coerce",
    )

    live["arrival_date"] = pd.to_datetime(
        live["arrival_date"],
        errors="coerce",
    )

    live["mandi_median_price"] = pd.to_numeric(
        live["mandi_median_price"],
        errors="coerce",
    )

    live["commodity"] = (
        live["commodity"]
        .astype(str)
        .str.upper()
        .str.strip()
    )

    live["latest_retrieval"] = pd.to_datetime(
        live["latest_retrieval"],
        errors="coerce",
        utc=True,
    )

    live = live.dropna(
        subset=[
            "market_id",
            "arrival_date",
            "commodity",
            "mandi_median_price",
        ]
    )

    live["market_id"] = (
        live["market_id"].astype(int)
    )

    live = live[
        live["mandi_median_price"] > 0
    ]

    # Market crosswalk
    mcw = market_cw.copy()

    mcw["market_id"] = pd.to_numeric(
        mcw["market_id"],
        errors="coerce",
    )

    mcw = mcw.dropna(
        subset=["market_id"]
    )

    mcw["market_id"] = (
        mcw["market_id"].astype(int)
    )

    mcw = mcw[
        mcw["mapping_status"].isin(
            ALLOWED_MARKET_STATUSES
        )
    ].copy()

    mcw["canonical_district"] = normalize_district(
        mcw["canonical_district"]
    )

    # District crosswalk
    dcw = district_cw.copy()

    dcw["district_id"] = pd.to_numeric(
        dcw["district_id"],
        errors="coerce",
    )

    dcw = dcw.dropna(
        subset=["district_id"]
    )

    dcw["district_id"] = (
        dcw["district_id"].astype(int)
    )

    # Attach historical market identity.
    live = live.merge(
        mcw[[
            "market_id",
            "historical_market_name",
            "canonical_district",
            "mapping_status",
        ]],
        on="market_id",
        how="inner",
        validate="many_to_one",
    )

    # Attach district verification status.
    live = live.merge(
        dcw[[
            "district_id",
            "mapping_status",
        ]].rename(
            columns={
                "mapping_status": (
                    "district_crosswalk_status"
                )
            }
        ),
        on="district_id",
        how="left",
        validate="many_to_one",
    )

    live["district"] = live[
        "canonical_district"
    ]

    live["market"] = live[
        "historical_market_name"
    ]

    output_rows = []
    quality_rows = []

    grouped_live = {
        (int(mid), commodity): group.sort_values(
            "arrival_date"
        )
        for (mid, commodity), group in live.groupby(
            ["market_id", "commodity"],
            sort=False,
        )
    }

    # Eligible historical market series.
    hist_groups = {
        (
            str(district),
            str(market),
            str(commodity),
        ): group.sort_values("arrival_date")
        for (
            district,
            market,
            commodity,
        ), group in hist.groupby(
            [
                "district",
                "market",
                "commodity",
            ],
            sort=False,
        )
    }

    for (
        market_id,
        commodity,
    ), live_group in grouped_live.items():

        cw_row = mcw.loc[
            mcw["market_id"] == market_id
        ].iloc[0]

        district = str(
            cw_row["canonical_district"]
        )

        market = str(
            cw_row["historical_market_name"]
        )

        key = (
            district,
            market,
            commodity,
        )

        historical_group = hist_groups.get(key)

        if (
            historical_group is None
            or len(historical_group)
            < MIN_HISTORICAL_OBSERVATIONS
        ):

            quality_rows.append({
                "level": "MARKET",
                "market_id": market_id,
                "district": district,
                "market": market,
                "commodity": commodity,
                "status": (
                    "NO_ELIGIBLE_HISTORICAL_SERIES"
                ),
                "historical_observations": (
                    0
                    if historical_group is None
                    else len(historical_group)
                ),
                "live_observations": len(live_group),
            })

            continue

        hist_part = historical_group.rename(
            columns={
                "arrival_date": "date",
                "mandi_modal_price": "price",
            }
        )

        live_part = live_group.rename(
            columns={
                "arrival_date": "date",
                "mandi_median_price": "price",
            }
        )

        (
            train_values,
            context,
            reset,
            gap,
            context_status,
        ) = prepare_series(
            hist_part,
            live_part,
            "date",
            "price",
        )

        if context_status == "HISTORICAL_PLUS_LIVE":
            model_training_values = context
        else:
            model_training_values = train_values

        linear_model = fit_market_linear(
            model_training_values
        )

        forecasts = recursive_forecast(
            context,
            linear_model,
        )

        retrieval = live_group[
            "latest_retrieval"
        ].max()

        live_last_date = live_group[
            "arrival_date"
        ].max()

        live_first_date = live_group[
            "arrival_date"
        ].min()

        for row in forecasts:

            output_rows.append({
                "district": district,
                "market": market,
                "market_id": market_id,
                "market_name": str(
                    live_group["market_name"].iloc[0]
                ) if "market_name" in live_group.columns else market,
                "historical_market_name": market,
                "historical_district": district,
                "mapping_status": cw_row[
                    "mapping_status"
                ],
                "commodity": commodity,
                "model": row["model"],
                "forecast_origin_date": live_last_date,
                "forecast_step": row["forecast_step"],
                "forecast_description": (
                    "Next reporting observation "
                    f"{row['forecast_step']}"
                ),
                "forecast_price": row["forecast_price"],
                "price_unit": "INR_PER_QUINTAL",
                "historical_observations": len(
                    train_values
                ),
                "live_context_observations": len(
                    context
                ),
                "history_last_date": (
                    historical_group["arrival_date"].max()
                ),
                "live_first_date": live_first_date,
                "live_last_date": live_last_date,
                "history_to_live_gap_days": gap,
                "context_source": context_status,
                "latest_retrieval": retrieval,
                "historical_price_definition": (
                    "Historical mandi modal price"
                ),
                "live_price_definition": (
                    "Median of reporting variety modal prices"
                ),
            })

        quality_rows.append({
            "level": "MARKET",
            "market_id": market_id,
            "district": district,
            "market": market,
            "commodity": commodity,
            "status": (
                "FORECASTED"
                if forecasts
                else "INSUFFICIENT_LIVE_CONTEXT"
            ),
            "historical_observations": len(
                train_values
            ),
            "live_observations": len(live_group),
            "context_observations": len(context),
            "history_to_live_gap_days": gap,
            "context_source": context_status,
            "linear_model_trained": (
                linear_model is not None
            ),
            "linear_forecast_emitted": (
                linear_model is not None
                and len(context) >= MAX_LAG
            ),
            "lag7_forecast_emitted": (
                len(context) >= 7
            ),
            "latest_live_date": live_last_date,
            "latest_retrieval": retrieval,
            "district_crosswalk_status": (
                live_group[
                    "district_crosswalk_status"
                ].iloc[0]
            ),
        })

    return (
        pd.DataFrame(output_rows),
        pd.DataFrame(quality_rows),
        live,
    )


# ---------------------------------------------------------------------
# DISTRICT-LEVEL FORECASTS
# ---------------------------------------------------------------------

def build_district_forecasts(
    district_hist,
    mapped_live_market,
):

    target = getattr(
        config,
        "TARGET_COLUMN",
        "district_modal_price",
    )

    required_hist = {
        "arrival_date",
        "district",
        "commodity",
        "observed",
        target,
    }

    missing = required_hist - set(
        district_hist.columns
    )

    if missing:
        raise ValueError(
            "District panel missing columns: "
            f"{sorted(missing)}"
        )

    hist = district_hist.copy()

    hist["arrival_date"] = pd.to_datetime(
        hist["arrival_date"],
        errors="coerce",
    )

    hist["district"] = normalize_district(
        hist["district"]
    )

    hist["commodity"] = (
        hist["commodity"]
        .astype(str)
        .str.upper()
        .str.strip()
    )

    hist[target] = pd.to_numeric(
        hist[target],
        errors="coerce",
    )

    hist["observed"] = pd.to_numeric(
        hist["observed"],
        errors="coerce",
    ).fillna(0)

    hist = hist[
        (hist["observed"] == 1)
        & hist[target].gt(0)
    ].dropna(
        subset=[
            "arrival_date",
            "district",
            "commodity",
        ]
    )

    # Only verified district mappings are used.
    live = mapped_live_market[
        mapped_live_market[
            "district_crosswalk_status"
        ].isin(ALLOWED_DISTRICT_STATUSES)
    ].copy()

    # Rebuild district prices from one mandi median per mandi/day.
    # Each reporting mandi receives equal weight.
    live_district = (
        live.groupby(
            [
                "canonical_district",
                "commodity",
                "arrival_date",
            ],
            as_index=False,
        )
        .agg(
            district_live_price=(
                "mandi_median_price",
                "mean",
            ),
            reporting_markets=(
                "market_id",
                "nunique",
            ),
            latest_retrieval=(
                "latest_retrieval",
                "max",
            ),
        )
        .rename(
            columns={
                "canonical_district": "district"
            }
        )
    )

    output_rows = []
    quality_rows = []

    # Canonicalize and aggregate historical district series.
    hist = (
        hist.groupby(
            [
                "district",
                "commodity",
                "arrival_date",
            ],
            as_index=False,
        )
        .agg({
            target: "mean"
        })
    )

    hist_groups = {
        (
            str(district),
            str(commodity),
        ): group.sort_values("arrival_date")
        for (
            district,
            commodity,
        ), group in hist.groupby(
            [
                "district",
                "commodity",
            ],
            sort=False,
        )
    }

    for (
        district,
        commodity,
    ), live_group in live_district.groupby(
        [
            "district",
            "commodity",
        ],
        sort=False,
    ):

        historical_group = hist_groups.get(
            (
                str(district),
                str(commodity),
            )
        )

        if (
            historical_group is None
            or len(historical_group)
            < MIN_HISTORICAL_OBSERVATIONS
        ):

            quality_rows.append({
                "level": "DISTRICT",
                "district": district,
                "commodity": commodity,
                "status": (
                    "NO_ELIGIBLE_HISTORICAL_SERIES"
                ),
                "historical_observations": (
                    0
                    if historical_group is None
                    else len(historical_group)
                ),
                "live_observations": len(live_group),
            })

            continue

        hist_part = historical_group.rename(
            columns={
                "arrival_date": "date",
                target: "price",
            }
        )

        live_part = live_group.rename(
            columns={
                "arrival_date": "date",
                "district_live_price": "price",
            }
        )

        (
            train_values,
            context,
            reset,
            gap,
            context_status,
        ) = prepare_series(
            hist_part,
            live_part,
            "date",
            "price",
        )

        if context_status == "HISTORICAL_PLUS_LIVE":
            model_training_values = context
        else:
            model_training_values = train_values

        linear_model = fit_district_linear(
            model_training_values
        )

        forecasts = recursive_forecast(
            context,
            linear_model,
        )

        latest_date = live_group[
            "arrival_date"
        ].max()

        first_live_date = live_group[
            "arrival_date"
        ].min()

        retrieval = live_group[
            "latest_retrieval"
        ].max()

        latest_reporting_markets = int(
            live_group.loc[
                live_group["arrival_date"] == latest_date,
                "reporting_markets",
            ].max()
        )

        for row in forecasts:

            output_rows.append({
                "district": district,
                "commodity": commodity,
                "model": row["model"],
                "forecast_origin_date": latest_date,
                "forecast_step": row["forecast_step"],
                "forecast_description": (
                    "Next reporting observation "
                    f"{row['forecast_step']}"
                ),
                "forecast_price": row["forecast_price"],
                "price_unit": "INR_PER_QUINTAL",
                "historical_observations": len(
                    train_values
                ),
                "live_context_observations": len(
                    context
                ),
                "history_last_date": (
                    historical_group["arrival_date"].max()
                ),
                "live_first_date": first_live_date,
                "live_last_date": latest_date,
                "history_to_live_gap_days": gap,
                "context_source": context_status,
                "reporting_markets": (
                    latest_reporting_markets
                ),
                "single_market_district": (
                    latest_reporting_markets == 1
                ),
                "latest_retrieval": retrieval,
                "live_target_definition": (
                    "Equal-weighted mean of reporting "
                    "mandi median prices"
                ),
                "historical_target_column": target,
            })

        quality_rows.append({
            "level": "DISTRICT",
            "district": district,
            "commodity": commodity,
            "status": (
                "FORECASTED"
                if forecasts
                else "INSUFFICIENT_LIVE_CONTEXT"
            ),
            "historical_observations": len(
                train_values
            ),
            "live_observations": len(live_group),
            "context_observations": len(context),
            "history_to_live_gap_days": gap,
            "context_source": context_status,
            "linear_model_trained": (
                linear_model is not None
            ),
            "linear_forecast_emitted": (
                linear_model is not None
                and len(context) >= MAX_LAG
            ),
            "lag7_forecast_emitted": (
                len(context) >= 7
            ),
            "latest_live_date": latest_date,
            "latest_retrieval": retrieval,
            "reporting_markets_on_latest_date": (
                latest_reporting_markets
            ),
        })

    return (
        pd.DataFrame(output_rows),
        pd.DataFrame(quality_rows),
    )


# ---------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    log.info(
        "Loading historical panels, live aggregates and crosswalks."
    )

    (
        market_hist,
        district_hist,
        live_market,
        market_cw,
        district_cw,
    ) = load_inputs()

    log.info(
        "Building mandi-level live forecasts."
    )

    (
        market_forecasts,
        market_quality,
        mapped_live,
    ) = build_market_forecasts(
        market_hist,
        live_market,
        market_cw,
        district_cw,
    )

    log.info(
        "Building district-level live forecasts."
    )

    (
        district_forecasts,
        district_quality,
    ) = build_district_forecasts(
        district_hist,
        mapped_live,
    )

    quality = pd.concat(
        [
            market_quality,
            district_quality,
        ],
        ignore_index=True,
        sort=False,
    )

    # Save forecast outputs.
    market_forecasts.to_csv(
        MARKET_OUTPUT,
        index=False,
    )

    district_forecasts.to_csv(
        DISTRICT_OUTPUT,
        index=False,
    )

    quality.to_csv(
        QUALITY_OUTPUT,
        index=False,
    )

    # Run summary.
    summary_rows = [
        {
            "level": "MARKET",
            "forecast_rows": len(
                market_forecasts
            ),
            "series_forecasted": (
                market_forecasts[
                    ["market_id", "commodity"]
                ]
                .drop_duplicates()
                .shape[0]
                if not market_forecasts.empty
                else 0
            ),
            "models_emitted": (
                market_forecasts["model"].nunique()
                if not market_forecasts.empty
                else 0
            ),
        },
        {
            "level": "DISTRICT",
            "forecast_rows": len(
                district_forecasts
            ),
            "series_forecasted": (
                district_forecasts[
                    ["district", "commodity"]
                ]
                .drop_duplicates()
                .shape[0]
                if not district_forecasts.empty
                else 0
            ),
            "models_emitted": (
                district_forecasts["model"].nunique()
                if not district_forecasts.empty
                else 0
            ),
        },
    ]

    summary = pd.DataFrame(summary_rows)

    summary["run_timestamp"] = pd.Timestamp.now(
        tz="Asia/Kolkata"
    )

    summary["forecast_horizon"] = HORIZON

    summary["horizon_unit"] = (
        "REPORTING_OBSERVATIONS"
    )

    summary.to_csv(
        RUN_SUMMARY_OUTPUT,
        index=False,
    )

    # Console report.
    print("\nLIVE FORECAST RUN COMPLETE")

    print(
        summary.to_string(index=False)
    )

    print("\nQUALITY STATUS COUNTS")

    if not quality.empty:

        print(
            quality.groupby(
                ["level", "status"]
            )
            .size()
            .rename("series")
            .to_string()
        )

    print("\nOUTPUT FILES")

    print(MARKET_OUTPUT)
    print(DISTRICT_OUTPUT)
    print(QUALITY_OUTPUT)
    print(RUN_SUMMARY_OUTPUT)


if __name__ == "__main__":
    main()
