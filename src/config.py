
"""
Central configuration for Maharashtra Daily Crop Price Forecasting.

Edit project settings here rather than hardcoding them in individual modules.
"""

from pathlib import Path

# ============================================================
# 1. PROJECT DIRECTORIES
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "intermediate"
PROC_DIR = DATA_DIR / "processed"
EXTERNAL_DIR = DATA_DIR / "external"

REPORT_DIR = ROOT / "reports" / "data_quality"
LOG_DIR = ROOT / "logs"
OUTPUT_DIR = ROOT / "output"

DISTRICT_MAP = ROOT / "config" / "district_map.csv"

# Future operational outputs
FORECAST_DIR = OUTPUT_DIR / "forecasts"
METRICS_DIR = OUTPUT_DIR / "metrics"
PLOT_DIR = OUTPUT_DIR / "plots"

# ============================================================
# 2. DATA SOURCE
# ============================================================

DATA_SOURCE = "AGMARKNET"
DATA_SOURCE_TYPE = "THIRD_PARTY_HISTORICAL_COPY"

HF_REPO_ID = (
    "DHIVAKARNAIDUSUNKARI/"
    "mandi-india-daily-prices-2001-2026"
)

# ============================================================
# 3. PROJECT SCOPE
# ============================================================

STATE = "MAHARASHTRA"

COMMODITIES = ("WHEAT", "MAIZE")

START_DATE = "2015-01-01"

# Upper date filter only; actual coverage depends on
# the latest observation available in the source.
END_DATE = "2026-12-31"

# ============================================================
# 4. FORECAST CONFIGURATION
# ============================================================

# Provisional one-day forecast horizon.
FORECAST_HORIZON_DAYS = 1

# To be confirmed with the company:
# CALENDAR_DAY or NEXT_OBSERVED_MARKET_DAY
FORECAST_HORIZON_TYPE = "TO_BE_CONFIRMED"

PRICE_UNIT = "INR_PER_QUINTAL"

# Existing target column retained for compatibility.
TARGET_COLUMN = "district_modal_price"

# Current aggregation definition:
# Mean of reporting mandi-day prices within a district-day.
TARGET_PRICE_DEFINITION = "MEAN_OF_REPORTING_MANDI_PRICES"

# Source-level price used to construct the current target.
SOURCE_PRICE_FIELD = "modal_price"

# ============================================================
# 5. DATA FILES
# ============================================================

RAW_FILTERED = INTERIM_DIR / "maha_wheat_maize_raw.parquet"

CLEAN_FILE = INTERIM_DIR / "prices_clean.parquet"

MARKET_DAILY = PROC_DIR / "market_daily.csv"

DISTRICT_DAILY = PROC_DIR / "district_daily.csv"

DISTRICT_PANEL = PROC_DIR / "district_panel.csv"

# Future forecast output
FORECAST_FILE = FORECAST_DIR / "daily_price_forecasts.csv"

# ============================================================
# 6. DATA QUALITY SETTINGS
# ============================================================

# Outlier thresholds relative to rolling median.
OUTLIER_LOW = 0.4
OUTLIER_HIGH = 2.5

OUTLIER_WINDOW_DAYS = 31

# Preserve the current outlier method until clean.py
# is reviewed and its look-ahead implications are addressed.
OUTLIER_METHOD = "CENTERED_ROLLING_MEDIAN"

# Minimum observed days required for a district-commodity
# series to enter the modelling panel.
MIN_OBS_DAYS = 365

# Maximum acceptable age of the latest observation
# before a stale-data warning is raised.
STALE_WARNING_DAYS = 7

# ============================================================
# 7. MODEL EVALUATION SETTINGS
# ============================================================

TEST_SIZE = 0.20

RANDOM_STATE = 42

# Minimum historical observations for model training.
MIN_TRAIN_OBS = 365

# Future rolling-origin validation configuration.
VALIDATION_METHOD = "EXPANDING_WINDOW"

# ============================================================
# 8. LOGGING SETTINGS
# ============================================================

LOG_LEVEL = "INFO"

LOG_FILE = LOG_DIR / "price_forecasting.log"

# ============================================================
# 9. CREATE REQUIRED DIRECTORIES
# ============================================================

for directory in [
    RAW_DIR,
    INTERIM_DIR,
    PROC_DIR,
    EXTERNAL_DIR,
    REPORT_DIR,
    LOG_DIR,
    OUTPUT_DIR,
    FORECAST_DIR,
    METRICS_DIR,
    PLOT_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)
