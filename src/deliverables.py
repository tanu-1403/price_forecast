import folium
import html
import json
from folium.plugins import Fullscreen
from pathlib import Path
import pandas as pd
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parents[1]

# =========================================================
# PATHS AND SETTINGS
# =========================================================

FORECAST_FILE = ROOT / "output/production_forecasts/integrated_forecasts.csv"
MARKET_FILE = ROOT / "data/processed/integrated_v2_live/integrated_market_daily.parquet"
DISTRICT_FILE = ROOT / "data/processed/integrated_v2_live/integrated_district_daily.parquet"
TEST_FILE = ROOT / "output/integrated_final_test/final_test_predictions.csv"

OUT = ROOT / "output/deliverables"
OUT.mkdir(parents=True, exist_ok=True)

HISTORY_OBSERVATIONS = 30

# =========================================================
# LOAD DATA
# =========================================================

for path in [FORECAST_FILE, MARKET_FILE, DISTRICT_FILE, TEST_FILE]:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")

forecast = pd.read_csv(FORECAST_FILE)
market_history = pd.read_parquet(MARKET_FILE)
district_history = pd.read_parquet(DISTRICT_FILE)
test = pd.read_csv(TEST_FILE, low_memory=False)

forecast["last_observation_date"] = pd.to_datetime(
    forecast["last_observation_date"], errors="coerce"
)

market_history["arrival_date"] = pd.to_datetime(
    market_history["arrival_date"], errors="coerce"
)
district_history["arrival_date"] = pd.to_datetime(
    district_history["arrival_date"], errors="coerce"
)

# =========================================================
# HELPERS
# =========================================================

def clean_keys(df, keys):
    df = df.copy()
    for col in keys:
        df[col] = df[col].fillna("").astype(str).str.strip()
    return df


def numeric(series):
    return pd.to_numeric(series, errors="coerce")


def prepare_history(history, level):
    history = history.copy()

    if level == "MARKET":
        target = "mandi_modal_price"
        keys = ["district", "market", "commodity"]
    else:
        target = "district_modal_price"
        keys = ["district", "commodity"]

    required = keys + ["arrival_date", target]
    missing = [c for c in required if c not in history.columns]

    if missing:
        raise ValueError(
            f"{level} history is missing required columns: {missing}"
        )

    history = history[required].copy()
    history = clean_keys(history, keys)

    history["arrival_date"] = pd.to_datetime(
        history["arrival_date"], errors="coerce"
    )
    history["actual_price"] = numeric(history[target])

    history = history.dropna(
        subset=["arrival_date", "actual_price"]
    )
    history = history[history["actual_price"] > 0]

    return history, keys


market_history, market_keys = prepare_history(
    market_history, "MARKET"
)
district_history, district_keys = prepare_history(
    district_history, "DISTRICT"
)

# =========================================================
# BUILD PRODUCTION FORECAST TABLES
# =========================================================

def build_forecast_table(level, history, keys):
    fc = forecast[forecast["level"] == level].copy()
    fc = clean_keys(fc, keys)

    records = []

    for series_key, group in fc.groupby(keys, dropna=False):
        if not isinstance(series_key, tuple):
            series_key = (series_key,)

        key_values = dict(zip(keys, series_key))

        hist = history.copy()

        for col, value in key_values.items():
            hist = hist[hist[col] == value]

        hist = hist.sort_values("arrival_date").tail(
            HISTORY_OBSERVATIONS
        )

        latest_date = (
            hist["arrival_date"].max() if not hist.empty else pd.NaT
        )

        for _, row in hist.iterrows():
            is_latest = row["arrival_date"] == latest_date

            records.append({
                "level": level,
                **key_values,
                "record_type": (
                    "LATEST_ACTUAL" if is_latest else "HISTORICAL_ACTUAL"
                ),
                "date": row["arrival_date"],
                "forecast_step": None,
                "actual_price_inr_per_quintal": row["actual_price"],
                "predicted_price_inr_per_quintal": None,
                "model_used": None,
                "freshness_status": None,
                "observations_available": None,
                "last_observation_date": None,
            })

        group = group.sort_values("forecast_step")

        for _, row in group.iterrows():
            records.append({
                "level": level,
                **key_values,
                "record_type": "FORECAST",
                "date": pd.NaT,
                "forecast_step": row["forecast_step"],
                "actual_price_inr_per_quintal": None,
                "predicted_price_inr_per_quintal": row[
                    "forecast_price_inr_per_quintal"
                ],
                "model_used": row["model_used"],
                "freshness_status": row["freshness_status"],
                "observations_available": row[
                    "observations_available"
                ],
                "last_observation_date": row[
                    "last_observation_date"
                ],
            })

    result = pd.DataFrame(records)

    if not result.empty:
        result = result.sort_values(
            keys + ["record_type", "date", "forecast_step"],
            na_position="last"
        )

    return result


market_output = build_forecast_table(
    "MARKET", market_history, market_keys
)
district_output = build_forecast_table(
    "DISTRICT", district_history, district_keys
)

# =========================================================
# MODEL PERFORMANCE
# =========================================================

test = test[test["model"] == "SELECTED_MODEL"].copy()

if not test.empty:
    performance = (
        test.groupby(["level", "commodity", "selected_model"])
        .agg(
            predictions=("actual", "size"),
            MAE=("absolute_error", "mean"),
            RMSE=("squared_error", lambda x: x.mean() ** 0.5),
            MAPE=("absolute_percentage_error", "mean"),
        )
        .reset_index()
    )
else:
    performance = pd.DataFrame(
        columns=[
            "level", "commodity", "selected_model",
            "predictions", "MAE", "RMSE", "MAPE"
        ]
    )

# =========================================================
# DATA QUALITY SUMMARY
# =========================================================

series_keys = ["level", "district", "commodity", "market"]

quality = (
    forecast.sort_values("forecast_step")
    .drop_duplicates(series_keys)
    .copy()
)

quality = quality[
    [
        "level", "district", "market", "commodity",
        "last_observation_date", "last_actual_price",
        "observations_available", "days_since_last_observation",
        "freshness_status", "model_used", "model_refreshed"
    ]
].copy()

# =========================================================
# DASHBOARD SUMMARY
# =========================================================

unique_series = quality.drop_duplicates(series_keys)

dashboard = pd.DataFrame([
    ["Market forecast series", len(
        unique_series[unique_series["level"] == "MARKET"]
    )],
    ["District forecast series", len(
        unique_series[unique_series["level"] == "DISTRICT"]
    )],
    ["Wheat forecast series", int(
        (unique_series["commodity"] == "WHEAT").sum()
    )],
    ["Maize forecast series", int(
        (unique_series["commodity"] == "MAIZE").sum()
    )],
    ["Current series", int(
        (unique_series["freshness_status"] == "CURRENT").sum()
    )],
    ["Stale series", int(
        (unique_series["freshness_status"] == "STALE").sum()
    )],
    ["Linear Regression forecast series", int(
        (unique_series["model_used"] == "LINEAR_REGRESSION").sum()
    )],
    ["Naive fallback forecast series", int(
        (unique_series["model_used"] == "NAIVE_FALLBACK").sum()
    )],
    ["Historical observations per series", HISTORY_OBSERVATIONS],
    ["Forecast horizon (reporting observations)", 5],
], columns=["Metric", "Value"])

# =========================================================
# EXCEL FORMATTING
# =========================================================

def format_workbook(writer):
    workbook = writer.book

    header_fill = PatternFill("solid", fgColor="1F4E78")
    header_font = Font(bold=True, color="FFFFFF")

    for ws in workbook.worksheets:
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = ws.dimensions

        for cell in ws[1]:
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(
                horizontal="center",
                vertical="center"
            )

        ws.row_dimensions[1].height = 28

        for column_cells in ws.columns:
            column_letter = get_column_letter(
                column_cells[0].column
            )
            max_length = 0

            for cell in column_cells[:300]:
                if cell.value is not None:
                    max_length = max(
                        max_length, len(str(cell.value))
                    )

            ws.column_dimensions[column_letter].width = min(
                max(max_length + 2, 13), 32
            )

        headers = {
            cell.value: cell.column
            for cell in ws[1]
        }

        for name in [
            "actual_price_inr_per_quintal",
            "predicted_price_inr_per_quintal",
            "last_actual_price",
            "MAE",
            "RMSE",
        ]:
            if name in headers:
                col = headers[name]
                for row in range(2, ws.max_row + 1):
                    ws.cell(row, col).number_format = '#,##0.00'

        for name in ["date", "last_observation_date"]:
            if name in headers:
                col = headers[name]
                for row in range(2, ws.max_row + 1):
                    ws.cell(row, col).number_format = "yyyy-mm-dd"

        if "MAPE" in headers:
            col = headers["MAPE"]
            for row in range(2, ws.max_row + 1):
                ws.cell(row, col).number_format = "0.00"

# =========================================================
# CREATE PRODUCTION FORECAST WORKBOOK
# =========================================================

production_path = OUT / "production_forecast_report.xlsx"

with pd.ExcelWriter(
    production_path, engine="openpyxl"
) as writer:

    dashboard.to_excel(
        writer, sheet_name="Forecast_Dashboard", index=False
    )

    market_output.to_excel(
        writer, sheet_name="Market_Forecasts", index=False
    )

    district_output.to_excel(
        writer, sheet_name="District_Forecasts", index=False
    )

    performance.to_excel(
        writer, sheet_name="Model_Performance", index=False
    )

    quality.to_excel(
        writer, sheet_name="Data_Quality", index=False
    )

    format_workbook(writer)

# =========================================================
# CREATE HISTORICAL BACKTEST WORKBOOK
# =========================================================

backtest_path = OUT / "actual_vs_predicted.xlsx"

if not test.empty:
    test["forecast_date"] = pd.to_datetime(
        test["forecast_date"], errors="coerce"
    )
    test["test_origin_date"] = pd.to_datetime(
        test["test_origin_date"], errors="coerce"
    )

    series_cols = [
        "level", "district", "market", "commodity"
    ]

    series_summary = (
        test.groupby(
            series_cols + ["selected_model"], dropna=False
        )
        .agg(
            prediction_count=("actual", "size"),
            forecast_origins=("test_origin_date", "nunique"),
            first_test_date=("forecast_date", "min"),
            last_test_date=("forecast_date", "max"),
            MAE=("absolute_error", "mean"),
            RMSE=("squared_error", lambda x: x.mean() ** 0.5),
            MAPE=("absolute_percentage_error", "mean"),
        )
        .reset_index()
    )

    with pd.ExcelWriter(
        backtest_path, engine="openpyxl"
    ) as writer:

        test.to_excel(
            writer, sheet_name="All_Predictions", index=False
        )

        test[test["level"] == "MARKET"].to_excel(
            writer, sheet_name="Market_Predictions", index=False
        )

        test[test["level"] == "DISTRICT"].to_excel(
            writer, sheet_name="District_Predictions", index=False
        )

        series_summary.to_excel(
            writer, sheet_name="Series_Summary", index=False
        )

        performance.to_excel(
            writer, sheet_name="Model_Performance", index=False
        )

        format_workbook(writer)

# =========================================================
# INTERACTIVE MAHARASHTRA MANDI MAP
# =========================================================

MAP_LATEST_FILE = ROOT / "output/market_map/market_map_latest.csv"
MAP_LONG_FILE = ROOT / "output/market_map/market_map_forecasts_long.csv"

MAP_OUT = OUT / "maharashtra_mandi_forecast_map.html"
MAP_SUMMARY_FILE = OUT / "map_location_coverage.csv"

for path in [MAP_LATEST_FILE, MAP_LONG_FILE]:
    if not path.exists():
        raise FileNotFoundError(
            f"Required map data not found: {path}"
        )

map_latest = pd.read_csv(MAP_LATEST_FILE)
map_long = pd.read_csv(MAP_LONG_FILE)

# Normalize names and coordinates
for df in [map_latest, map_long]:
    for col in ["district", "market", "commodity"]:
        if col in df.columns:
            df[col] = (
                df[col].fillna("").astype(str).str.strip()
            )

    for col in ["latitude", "longitude"]:
        if col in df.columns:
            df[col] = pd.to_numeric(
                df[col], errors="coerce"
            )

# =========================================================
# LOCATION COVERAGE
# =========================================================

location_columns = [
    "district", "market", "latitude", "longitude"
]

locations = (
    map_long[location_columns]
    .drop_duplicates(["district", "market"])
    .copy()
)

mapped_mask = (
    locations["latitude"].notna()
    & locations["longitude"].notna()
)

total_locations = len(locations)
mapped_locations = int(mapped_mask.sum())
unmapped_locations = total_locations - mapped_locations

coverage_pct = (
    mapped_locations / total_locations * 100
    if total_locations else 0
)

coverage_summary = pd.DataFrame([
    ["Total unique mandi locations", total_locations],
    ["Mapped mandi locations", mapped_locations],
    ["Unmapped mandi locations", unmapped_locations],
    ["Coordinate coverage (%)", round(coverage_pct, 2)],
    ["Mapped forecast series", int(map_long["latitude"].notna().sum())],
    ["Unmapped forecast series", int(map_long["latitude"].isna().sum())],
], columns=["Metric", "Value"])

coverage_summary.to_csv(
    MAP_SUMMARY_FILE, index=False
)

# Keep valid mapped rows within Maharashtra
map_latest = map_latest[
    map_latest["latitude"].notna()
    & map_latest["longitude"].notna()
].copy()

map_latest = map_latest[
    map_latest["latitude"].between(15, 23)
    & map_latest["longitude"].between(72, 81)
].copy()

# =========================================================
# BUILD ONE MARKER PER MANDI
# =========================================================

features = []


def safe_value(value, decimals=2):
    if pd.isna(value):
        return "N/A"

    try:
        return f"{float(value):,.{decimals}f}"
    except (TypeError, ValueError):
        return html.escape(str(value))


for (district, market), group in map_latest.groupby(
    ["district", "market"], dropna=False
):
    first = group.iloc[0]

    latitude = float(first["latitude"])
    longitude = float(first["longitude"])

    popup_parts = [
        f"<h3>{html.escape(str(market))}</h3>",
        f"<b>District:</b> {html.escape(str(district))}",
    ]

    tooltip_parts = [
        f"<b>{html.escape(str(market))}</b>",
        f"District: {html.escape(str(district))}",
    ]

    commodities = sorted(
        group["commodity"].dropna().unique()
    )

    actual_prices = {}
    forecast_prices = {}

    for commodity in commodities:
        rows = group[group["commodity"] == commodity]
        row = rows.iloc[0]

        actual_value = pd.to_numeric(
            pd.Series([row.get("actual_price")]),
            errors="coerce"
        ).iloc[0]

        actual_prices[commodity] = (
            float(actual_value)
            if pd.notna(actual_value)
            else None
        )

        forecast_prices[commodity] = {}

        for step in range(1, 6):
            value = pd.to_numeric(
                pd.Series([row.get(f"forecast_step_{step}")]),
                errors="coerce"
            ).iloc[0]

            forecast_prices[commodity][str(step)] = (
                float(value)
                if pd.notna(value)
                else None
            )

        actual_text = (
            f"&#8377;{safe_value(actual_value)} / quintal"
            if pd.notna(actual_value)
            else "Not available"
        )

        tooltip_parts.append(
            f"<br><b>{html.escape(str(commodity))} actual:</b> "
            f"{actual_text}"
        )

        popup_parts.append(
            f"<hr><h4>{html.escape(str(commodity))}</h4>"
        )

        popup_parts.append(
            f"<b>Actual date:</b> "
            f"{html.escape(str(row.get('actual_date', 'N/A')))}<br>"
        )

        popup_parts.append(
            f"<b>Latest actual price:</b> "
            f"&#8377;{safe_value(row.get('actual_price'))} / quintal<br>"
        )

        popup_parts.append(
            f"<b>Model:</b> "
            f"{html.escape(str(row.get('model_used', 'N/A')))}<br>"
        )

        popup_parts.append(
            f"<b>Freshness:</b> "
            f"{html.escape(str(row.get('freshness_status', 'N/A')))}<br>"
        )

        popup_parts.append(
            "<b>Five forecast observations:</b><br>"
        )

        for step in range(1, 6):
            value = row.get(f"forecast_step_{step}", None)

            popup_parts.append(
                f"Observation {step}: "
                f"&#8377;{safe_value(value)} / quintal<br>"
            )

    tooltip_html = "".join(tooltip_parts)
    popup_html = "".join(popup_parts)

    features.append({
        "type": "Feature",
        "geometry": {
            "type": "Point",
            "coordinates": [longitude, latitude],
        },
        "properties": {
            "district": str(district),
            "market": str(market),
            "commodities": ", ".join(commodities),
            "tooltip_html": tooltip_html,
            "popup_html": popup_html,
            "actual_prices": actual_prices,
            "forecast_prices": forecast_prices,
        },
    })


geojson_data = {
    "type": "FeatureCollection",
    "features": features,
}

# =========================================================
# CREATE MAP
# =========================================================

if features:
    centre_lat = sum(
        f["geometry"]["coordinates"][1]
        for f in features
    ) / len(features)

    centre_lon = sum(
        f["geometry"]["coordinates"][0]
        for f in features
    ) / len(features)
else:
    centre_lat, centre_lon = 19.5, 75.5

mandi_map = folium.Map(
    location=[centre_lat, centre_lon],
    zoom_start=7,
    tiles=None,
    control_scale=True,
)

folium.TileLayer(
    tiles=(
        "https://server.arcgisonline.com/ArcGIS/rest/services/"
        "World_Street_Map/MapServer/tile/{z}/{y}/{x}"
    ),
    attr="Tiles © Esri",
    name="Esri Street Map",
    overlay=False,
    control=True,
).add_to(mandi_map)

Fullscreen(
    position="topright",
    title="Full screen",
    title_cancel="Exit full screen",
).add_to(mandi_map)

# =========================================================
# INTERACTIVE MANDI LAYER
# =========================================================

mandi_layer = folium.GeoJson(
    geojson_data,
    marker=folium.CircleMarker(
        radius=7,
        color="#174A7E",
        weight=1,
        fill=True,
        fill_color="#2878B5",
        fill_opacity=0.8,
    ),
    tooltip=folium.GeoJsonTooltip(
        fields=["tooltip_html"],
        aliases=[""],
        labels=False,
        sticky=True,
        parse_html=True,
    ),
    popup=folium.GeoJsonPopup(
        fields=["popup_html"],
        labels=False,
        parse_html=True,
        max_width=450,
    ),
    name="Maharashtra mandis",
).add_to(mandi_map)

# =========================================================
# FILTER OPTIONS
# =========================================================

district_options = sorted(
    map_latest["district"].dropna().unique().tolist()
)

district_option_html = "".join(
    f'<option value="{html.escape(str(d))}">'
    f'{html.escape(str(d))}</option>'
    for d in district_options
)

map_name = mandi_map.get_name()
layer_name = mandi_layer.get_name()

# =========================================================
# MAP DASHBOARD: FILTERS + ADJUSTABLE HEAT SCALE
# =========================================================

filter_html = f"""
<div style="
 position:fixed;
 top:12px;
 left:55px;
 z-index:9999;
 background:white;
 padding:14px;
 border:1px solid #777;
 border-radius:7px;
 box-shadow:0 1px 5px rgba(0,0,0,0.3);
 font-size:13px;
 min-width:225px;
 max-height:85vh;
 overflow-y:auto;
">

 <b style="font-size:15px;">
   Maharashtra Mandi Dashboard
 </b>
 <hr>

 <label><b>Price view</b></label><br>
 <select id="priceView" style="width:205px;padding:6px">
   <option value="ACTUAL">Actual Price</option>
   <option value="FORECAST">Forecast Price</option>
 </select><br><br>

 <label><b>Forecast observation</b></label><br>
 <select id="forecastStep" style="width:205px;padding:6px">
   <option value="1">Observation 1</option>
   <option value="2">Observation 2</option>
   <option value="3">Observation 3</option>
   <option value="4">Observation 4</option>
   <option value="5">Observation 5</option>
 </select><br><br>

 <label><b>Commodity</b></label><br>
 <select id="commodityFilter" style="width:205px;padding:6px">
   <option value="ALL">All commodities</option>
   <option value="WHEAT">Wheat</option>
   <option value="MAIZE">Maize</option>
 </select><br><br>

 <label><b>District</b></label><br>
 <select id="districtFilter" style="width:205px;padding:6px">
   <option value="ALL">All districts</option>
   {district_option_html}
 </select>

 <hr>

 <b>Heat-map scale</b><br><br>

 <label style="display:flex;align-items:center;gap:6px">
   <input type="checkbox" id="autoScale" checked>
   Automatic scale (5th–95th percentile)
 </label>

 <div style="margin-top:9px">
   <label><b>Minimum price (₹)</b></label><br>
   <input
     type="number"
     id="minPriceInput"
     placeholder="Automatic"
     style="width:195px;padding:5px"
     disabled
   >
 </div>

 <div style="margin-top:8px">
   <label><b>Maximum price (₹)</b></label><br>
   <input
     type="number"
     id="maxPriceInput"
     placeholder="Automatic"
     style="width:195px;padding:5px"
     disabled
   >
 </div>

 <button
   id="applyScale"
   style="margin-top:9px;padding:6px 10px;width:205px"
 >
   Apply heat scale
 </button>

 <div
   id="scaleMessage"
   style="font-size:11px;color:#666;margin-top:5px"
 ></div>

 <hr>

 <b id="legendTitle">Actual Price Intensity</b>

 <div style="
   height:15px;
   width:205px;
   border-radius:4px;
   background:linear-gradient(
     to right,
     #2166ac,
     #67a9cf,
     #ffffbf,
     #fdae61,
     #d73027
   );
   margin-top:8px;
 "></div>

 <div style="
   display:flex;
   justify-content:space-between;
   width:205px;
   margin-top:4px;
 ">
   <small id="legendMin">Lower price</small>
   <small id="legendMax">Higher price</small>
 </div>

 <small style="color:#666">
   Blue = lower | Red = higher
 </small>

 <hr>

 <button id="resetFilters" style="padding:6px 12px;width:205px">
   Reset filters and scale
 </button>

</div>

<script>
(function() {{

    var map = {map_name};
    var layer = {layer_name};

    var visibleMarkers = [];

    function getElement(id) {{
        return document.getElementById(id);
    }}

    function getPrice(properties) {{

        var commodity = getElement("commodityFilter").value;
        var view = getElement("priceView").value;
        var step = getElement("forecastStep").value;

        var values = [];

        function addValue(value) {{
            if (
                value !== null &&
                value !== undefined &&
                Number.isFinite(Number(value))
            ) {{
                values.push(Number(value));
            }}
        }}

        if (view === "ACTUAL") {{

            if (commodity === "ALL") {{
                Object.values(properties.actual_prices || {{}})
                    .forEach(addValue);
            }} else {{
                addValue(
                    (properties.actual_prices || {{}})[commodity]
                );
            }}

        }} else {{

            if (commodity === "ALL") {{
                Object.values(properties.forecast_prices || {{}})
                    .forEach(function(item) {{
                        if (item) addValue(item[step]);
                    }});
            }} else {{
                var forecasts =
                    (properties.forecast_prices || {{}})[commodity];

                if (forecasts) {{
                    addValue(forecasts[step]);
                }}
            }}
        }}

        if (values.length === 0) {{
            return null;
        }}

        return values.reduce(function(a, b) {{
            return a + b;
        }}, 0) / values.length;
    }}

    function percentile(sortedValues, p) {{

        if (!sortedValues.length) return 0;

        var index = (sortedValues.length - 1) * p;
        var lower = Math.floor(index);
        var upper = Math.ceil(index);

        if (lower === upper) {{
            return sortedValues[lower];
        }}

        return (
            sortedValues[lower] * (upper - index) +
            sortedValues[upper] * (index - lower)
        );
    }}

    function interpolateColor(value, min, max) {{

        var stops = [
            {{ position: 0.00, color: [33, 102, 172] }},
            {{ position: 0.25, color: [103, 169, 207] }},
            {{ position: 0.50, color: [255, 255, 191] }},
            {{ position: 0.75, color: [253, 174, 97] }},
            {{ position: 1.00, color: [215, 48, 39] }}
        ];

        var ratio = max === min
            ? 0.5
            : (value - min) / (max - min);

        ratio = Math.max(0, Math.min(1, ratio));

        for (var i = 0; i < stops.length - 1; i++) {{

            var left = stops[i];
            var right = stops[i + 1];

            if (
                ratio >= left.position &&
                ratio <= right.position
            ) {{

                var localRatio =
                    (ratio - left.position) /
                    (right.position - left.position);

                var rgb = left.color.map(function(channel, index) {{
                    return Math.round(
                        channel +
                        localRatio *
                        (right.color[index] - channel)
                    );
                }});

                return "rgb(" + rgb.join(",") + ")";
            }}
        }}

        return "rgb(215,48,39)";
    }}

    function formatPrice(value) {{

        return Number(value).toLocaleString(
            "en-IN",
            {{
                minimumFractionDigits: 0,
                maximumFractionDigits: 2
            }}
        );
    }}

    function applyFilters() {{

        var commodity = getElement("commodityFilter").value;
        var district = getElement("districtFilter").value;
        var view = getElement("priceView").value;

        getElement("forecastStep").disabled =
            view !== "FORECAST";

        visibleMarkers = [];

        layer.eachLayer(function(marker) {{

            var p = marker.feature.properties;

            var commodityMatch =
                commodity === "ALL" ||
                p.commodities.split(", ").includes(commodity);

            var districtMatch =
                district === "ALL" ||
                p.district === district;

            var price = getPrice(p);

            var visible =
                commodityMatch &&
                districtMatch &&
                price !== null;

            if (visible) {{

                visibleMarkers.push({{
                    marker: marker,
                    price: price
                }});

            }} else {{

                marker.setStyle({{
                    opacity: 0,
                    fillOpacity: 0
                }});
            }}
        }});

        updateHeatScale();

        getElement("legendTitle").innerText =
            view === "ACTUAL"
            ? "Actual Price Intensity"
            : "Forecast Price Intensity";
    }}

    function updateHeatScale() {{

        var prices = visibleMarkers.map(function(item) {{
            return item.price;
        }});

        if (!prices.length) {{

            getElement("scaleMessage").innerText =
                "No prices available for this selection.";

            getElement("legendMin").innerText = "N/A";
            getElement("legendMax").innerText = "N/A";

            return;
        }}

        var sortedPrices = prices.slice().sort(function(a, b) {{
            return a - b;
        }});

        var autoMin = percentile(sortedPrices, 0.05);
        var autoMax = percentile(sortedPrices, 0.95);

        var useAuto = getElement("autoScale").checked;

        var minPrice;
        var maxPrice;

        if (useAuto) {{

            minPrice = autoMin;
            maxPrice = autoMax;

            getElement("scaleMessage").innerText =
                "Automatic scale uses the 5th–95th percentiles.";

        }} else {{

            var enteredMin = parseFloat(
                getElement("minPriceInput").value
            );

            var enteredMax = parseFloat(
                getElement("maxPriceInput").value
            );

            minPrice = Number.isFinite(enteredMin)
                ? enteredMin
                : autoMin;

            maxPrice = Number.isFinite(enteredMax)
                ? enteredMax
                : autoMax;

            if (maxPrice <= minPrice) {{

                getElement("scaleMessage").innerText =
                    "Maximum must be greater than minimum.";

                return;
            }}

            getElement("scaleMessage").innerText =
                "Manual scale applied.";
        }}

        if (maxPrice <= minPrice) {{
            maxPrice = minPrice + 1;
        }}

        visibleMarkers.forEach(function(item) {{

            var colour = interpolateColor(
                item.price,
                minPrice,
                maxPrice
            );

            item.marker.setStyle({{
                color: colour,
                fillColor: colour,
                opacity: 1,
                fillOpacity: 0.9,
                weight: 1.5,
                radius: 8
            }});
        }});

        getElement("legendMin").innerText =
            "₹" + formatPrice(minPrice);

        getElement("legendMax").innerText =
            "₹" + formatPrice(maxPrice);
    }}

    // Enable or disable manual scale inputs
    getElement("autoScale").addEventListener(
        "change",
        function() {{

            var automatic = this.checked;

            getElement("minPriceInput").disabled = automatic;
            getElement("maxPriceInput").disabled = automatic;

            updateHeatScale();
        }}
    );

    getElement("applyScale").addEventListener(
        "click",
        updateHeatScale
    );

    getElement("priceView").addEventListener(
        "change",
        applyFilters
    );

    getElement("forecastStep").addEventListener(
        "change",
        applyFilters
    );

    getElement("commodityFilter").addEventListener(
        "change",
        applyFilters
    );

    getElement("districtFilter").addEventListener(
        "change",
        applyFilters
    );

    getElement("resetFilters").addEventListener(
        "click",
        function() {{

            getElement("priceView").value = "ACTUAL";
            getElement("forecastStep").value = "1";
            getElement("commodityFilter").value = "ALL";
            getElement("districtFilter").value = "ALL";

            getElement("autoScale").checked = true;
            getElement("minPriceInput").value = "";
            getElement("maxPriceInput").value = "";

            getElement("minPriceInput").disabled = true;
            getElement("maxPriceInput").disabled = true;

            applyFilters();
        }}
    );

    applyFilters();

}})();
</script>
"""

mandi_map.get_root().html.add_child(
    folium.Element(filter_html)
)

# =========================================================
# LOCATION COVERAGE PANEL
# =========================================================

coverage_html = f"""
<div style="
 position:fixed;
 bottom:25px;
 left:25px;
 z-index:9999;
 background:white;
 padding:12px;
 border:1px solid #777;
 border-radius:6px;
 box-shadow:0 1px 5px rgba(0,0,0,0.3);
 font-size:13px;
">
 <b>Location Coverage</b><br>
 Total mandis: {total_locations}<br>
 Mapped: {mapped_locations}<br>
 Unmapped: {unmapped_locations}<br>
 Coverage: {coverage_pct:.2f}%
</div>
"""

mandi_map.get_root().html.add_child(
    folium.Element(coverage_html)
)

folium.LayerControl(collapsed=True).add_to(mandi_map)

# Save interactive map
mandi_map.save(str(MAP_OUT))

print("\nINTERACTIVE MAP CREATED")
print("Map:", MAP_OUT)
print("Coverage summary:", MAP_SUMMARY_FILE)
print("Total unique mandi locations:", total_locations)
print("Mapped locations:", mapped_locations)
print("Unmapped locations:", unmapped_locations)
print("Coordinate coverage:", round(coverage_pct, 2), "%")
print("Markers created:", len(features))

# =========================================================
# COMPLETION SUMMARY
# =========================================================

print("\n" + "=" * 60)
print("DELIVERABLES CREATED")
print("=" * 60)

print(
    "Production forecast rows:",
    len(market_output) + len(district_output)
)
print("Market forecast rows:", len(market_output))
print("District forecast rows:", len(district_output))
print("Forecast series:", len(unique_series))
print("Historical backtest predictions:", len(test))

print("\nOUTPUT FOLDER:", OUT)
print("Production workbook:", production_path)

if not test.empty:
    print("Backtest workbook:", backtest_path)

print("\nMODEL PERFORMANCE:")
print(performance.to_string(index=False))
vsd
print("\nCOMPLETED")