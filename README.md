# Maharashtra Market — Daily Mandi Price Forecasting System

> **Purpose:** collect historical and recent Maharashtra mandi prices for Wheat and Maize, prepare market- and district-level time series, evaluate forecasting models, generate five upcoming reporting-observation forecasts, and publish Excel reports and an interactive map.

This README is written from the supplied `src (2).zip` source snapshot. It documents what the code in that snapshot supports. Where the archive does not contain required project assets (for example, data files, configuration crosswalks, or an environment lock file), that is stated explicitly rather than guessed.

---

## 1. What the system does

The project covers:

- **State:** Maharashtra
- **Commodities:** Wheat and Maize
- **Price unit:** INR per quintal
- **Forecast levels:** individual mandi/market and district
- **Forecast horizon:** five upcoming reporting observations (not necessarily five consecutive calendar days)

The system has two connected data workflows:

1. **Historical preparation workflow** — downloads the selected historical AGMARKNET-derived dataset, filters the required geography and commodities, cleans the observations, aggregates market/district prices, and creates historical panels.
2. **Live-to-integrated workflow** — collects recent market prices, aggregates live records, combines them with historical/gap data, and writes integrated market and district datasets used by the integrated model and production forecast scripts.

The final reporting workflow creates Excel deliverables and a standalone interactive HTML map.

### Important distinction

The repository contains more than one modelling/evaluation path:

- `train_integrated_models.py` trains and saves Linear Regression model registries used by `forecast_integrated.py`.
- `select_integrated_models.py` performs a separate validation-based choice between Linear Regression and Naive for each series and saves selection artifacts.
- `evaluate_integrated_final_test.py` produces a chronological final-test comparison of Linear Regression, Naive, Seasonal Naive 7, and the selected-model prediction.

Do not assume these scripts all write to or consume the same model registry. Their output folders differ, as described below.

---

## 2. Technology stack

The supplied source imports or uses the following packages:

- Python 3
- pandas
- NumPy
- scikit-learn
- DuckDB
- Hugging Face Hub client
- PyArrow (Parquet support)
- joblib
- openpyxl
- Folium

The live collector uses Python's standard-library HTTP and URL modules.

The ZIP snapshot does not include a `requirements.txt`, `pyproject.toml`, or environment lock file. The following is a practical starting installation list, not a verified pinned environment:

```powershell
python -m pip install --upgrade pip
python -m pip install pandas numpy scikit-learn duckdb huggingface_hub pyarrow joblib openpyxl folium
```

If the project has a separately maintained requirements file in the full project folder, use that file as the authoritative dependency list.

---

## 3. Folder structure

The code expects to run from the project root, which is the directory containing the `src` folder.

A simplified expected structure is:

```text
maha_price_forecast/
│
├── src/
│   ├── config.py
│   ├── run_pipeline.py
│   ├── extract.py
│   ├── clean.py
│   ├── aggregate.py
│   ├── report.py
│   ├── run_live_collection.py
│   ├── extract_live.py
│   ├── aggregate_live.py
│   ├── integrate_live.py
│   ├── train_integrated_models.py
│   ├── select_integrated_models.py
│   ├── evaluate_integrated_final_test.py
│   ├── forecast_integrated.py
│   ├── build_market_map_data.py
│   ├── validate_market_map_data.py
│   └── deliverables.py
│
├── config/
│   └── district_map.csv                 # required by the historical pipeline
│
├── data/
│   ├── raw/
│   ├── intermediate/
│   ├── external/
│   └── processed/
│       └── integrated_v2_live/
│
├── output/
│   ├── integrated_model_training/
│   ├── integrated_model_selection/
│   ├── integrated_final_test/
│   ├── production_forecasts/
│   ├── market_map/
│   └── deliverables/
│
├── logs/
├── reports/
└── README.md
```

The exact set of files in each folder depends on which pipeline stages have already been run. The source creates several directories automatically, but it does not create every required source dataset or crosswalk for you.

---

## 4. Configuration

The central historical pipeline configuration is `src/config.py`.

Important settings in the supplied snapshot:

| Setting | Current value in source | Meaning |
|---|---|---|
| `STATE` | `MAHARASHTRA` | Geographic filter |
| `COMMODITIES` | `WHEAT`, `MAIZE` | Commodity scope |
| `START_DATE` | `2015-01-01` | Lower date filter |
| `END_DATE` | `2026-12-31` | Upper date filter; actual coverage depends on source availability |
| `PRICE_UNIT` | `INR_PER_QUINTAL` | Price unit |
| `MIN_OBS_DAYS` | `365` | Minimum history for the historical district panel |
| `TEST_SIZE` | `0.20` | General evaluation configuration |
| `VALIDATION_METHOD` | `EXPANDING_WINDOW` | Intended time-series validation approach |

The integrated model scripts also define their own settings, including:

- Five-step forecast horizon.
- 30-observation maximum lag.
- Minimum history thresholds.
- Validation and test-origin limits.

**Do not change one configuration file and assume every module inherits it.** Some integrated scripts define constants directly in their own source.

---

## 5. Environment setup on Windows

Open PowerShell and move to the project root:

```powershell
cd "C:\Users\DELL\OneDrive\Desktop\maha_price_forecast\maha_price_forecast"
```

Create a virtual environment if one does not already exist:

```powershell
py -3.13 -m venv venv
```

Activate it:

```powershell
.\venv\Scripts\Activate.ps1
```

If PowerShell blocks activation for the current session, use:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\Activate.ps1
```

Install the practical dependency set:

```powershell
python -m pip install --upgrade pip
python -m pip install pandas numpy scikit-learn duckdb huggingface_hub pyarrow joblib openpyxl folium
```

Check the Python version and imports:

```powershell
python --version
python -c "import pandas, numpy, sklearn, duckdb, huggingface_hub, pyarrow, joblib, openpyxl, folium; print('Environment OK')"
```

Always run project modules from the project root using `python -m src.module_name`. This ensures relative imports such as `from . import config` work correctly.

---

## 6. Historical data preparation

### 6.1 Source

`src/config.py` identifies the historical source as an AGMARKNET-derived historical copy hosted in this Hugging Face dataset repository:

`DHIVAKARNAIDUSUNKARI/mandi-india-daily-prices-2001-2026`

The extractor downloads relevant yearly Parquet files rather than loading the entire source dataset into memory. It uses DuckDB to check Parquet readability and filter the source files.

### 6.2 Run the complete historical pipeline

```powershell
python -m src.run_pipeline
```

The default sequence is:

1. `extract`
2. `clean`
3. `aggregate`
4. `report`

To run selected stages:

```powershell
python -m src.run_pipeline --steps clean aggregate report
```

To force historical extraction again:

```powershell
python -m src.run_pipeline --steps extract --force
```

To change the extraction date range:

```powershell
python -m src.run_pipeline --start 2015-01-01 --end 2026-12-31
```

To use an existing raw-data directory:

```powershell
python -m src.run_pipeline --raw-dir "D:\path\to\existing\raw"
```

Only use the selected stages when their required upstream files already exist. For example, `clean` requires the extracted filtered Parquet file.

### 6.3 Historical pipeline outputs

The configuration and pipeline code identify these principal outputs:

| Output | Purpose |
|---|---|
| `data/intermediate/maha_wheat_maize_raw.parquet` | Filtered raw historical data |
| `data/intermediate/prices_clean.parquet` | Cleaned historical observations |
| `data/processed/market_daily.csv` | Daily mandi-level aggregation |
| `data/processed/district_daily.csv` | Daily district-level aggregation |
| `data/processed/district_panel.csv` | District time-series panel |
| `reports/data_quality/` | Data-quality report outputs |
| `logs/pipeline.log` | Historical pipeline log |

The historical `run_pipeline.py` workflow and the later `integrated_v2_live` workflow are separate stages. The integrated datasets used by the production forecasting code must exist before running the integrated modelling scripts.

---

## 7. Live market-price collection

### 7.1 Collection entry point

Use:

```powershell
python -m src.run_live_collection --help
```

The collector supports:

- Explicit market IDs.
- A limited number of markets.
- All markets (use cautiously).
- Wheat and/or Maize.
- Request delay.
- Resume mode.
- Dry-run mode.

### 7.2 Safe test before collection

First inspect the selected tasks without making API requests:

```powershell
python -m src.run_live_collection --limit 5 --dry-run
```

### 7.3 Collect a small market sample

```powershell
python -m src.run_live_collection --limit 5 --commodities WHEAT MAIZE --delay-seconds 5
```

### 7.4 Collect all markets

Only after confirming the inventory and collection behaviour:

```powershell
python -m src.run_live_collection --all-markets --commodities WHEAT MAIZE --delay-seconds 5
```

### 7.5 Resume an interrupted run

```powershell
python -m src.run_live_collection --all-markets --commodities WHEAT MAIZE --delay-seconds 5 --resume
```

`--resume` is intended to skip tasks already marked successful in the current day's collection report. Review the report before assuming every market has been collected.

### 7.6 Collection outcomes

The collection report distinguishes tasks that successfully returned prices from tasks that completed without price rows. A successful request with no reported prices is not the same as a network or request failure.

Review the generated collection report and logs after each run. Do not treat an empty market response as a zero price.

---

## 8. Aggregate live observations

After collection, run:

```powershell
python -m src.aggregate_live
```

The live aggregation stage transforms variety/grade-level source rows into usable daily mandi observations and creates the district daily aggregate.

The supplied `aggregate_live.py` should be checked for its exact input and output filenames before moving files or changing the folder layout. Preserve its expected directory structure.

Key aggregation principles:

- Convert source prices to numeric values.
- Retain valid positive prices.
- Combine source variety/grade rows into a daily mandi-level observation.
- Create district-day prices from the reporting mandi-day observations.
- Preserve the number of source rows/varieties where available.
- Do not interpret a missing report as a zero price.

---

## 9. Integrate historical and live data

The integration script is:

```powershell
python -m src.integrate_live
```

The supplied code reads historical market and district data together with live market observations, rebuilds live district aggregates, checks duplicate keys, and writes the integrated datasets.

Principal outputs are:

```text
data/processed/integrated_v2_live/
    integrated_market_daily.parquet
    integrated_market_daily.csv
    integrated_district_daily.parquet
    integrated_district_daily.csv
    integration_audit.csv
```

The market key is:

```text
arrival_date + district + market + commodity
```

The district key is:

```text
arrival_date + district + commodity
```

The integration script deliberately stops and writes collision reports if duplicate keys are found. Resolve the underlying mapping or data conflict rather than silently averaging or overwriting duplicate observations.

The integrated Parquet files are the principal inputs for the integrated model scripts.

---

## 10. Model training

Run:

```powershell
python -m src.train_integrated_models
```

The supplied training script trains Linear Regression models separately for market and district series.

### Feature engineering

The model uses nine features derived from previous observations:

1. Lag 1
2. Lag 2
3. Lag 3
4. Lag 7
5. Lag 14
6. Lag 30
7. Previous 7-observation mean
8. Previous 14-observation mean
9. Previous 30-observation mean

The model uses past observations to predict the next observation. For a five-observation horizon, forecasting is recursive: each predicted value is appended to the history before generating the next prediction.

### Training outputs

The source writes model artifacts and supporting outputs under:

```text
output/integrated_model_training/
    models/
    metrics/
```

It also writes model inventories and training metadata in the training output directory.

The production forecast script expects these model artifact paths:

```text
output/integrated_model_training/models/market_linear_models.joblib
output/integrated_model_training/models/district_linear_models.joblib
```

If those files do not exist, production forecasting cannot load the corresponding trained registry.

---

## 11. Validation-based model selection

Run:

```powershell
python -m src.select_integrated_models
```

This is a separate model-selection workflow. In the supplied snapshot it compares:

- Linear Regression
- Naive

It uses a chronological development/validation period and reserves the final 20% for final testing. Its selection metric is combined five-step MAE, with ties going to the simpler Naive model.

Outputs are written under:

```text
output/integrated_model_selection/
    market_model_selection.csv
    district_model_selection.csv
    all_model_selections.csv
    selection_metadata.json
    models/
```

This script does not, in the supplied snapshot, evaluate Random Forest, Extra Trees, or HistGradientBoosting.

**Important:** The selection registry is separate from the model artifact directory consumed by `forecast_integrated.py`. Do not assume running model selection automatically replaces the production model artifacts.

---

## 12. Final chronological test evaluation

Run:

```powershell
python -m src.evaluate_integrated_final_test
```

The supplied final-test script evaluates the final 20% of each eligible series using multiple chronological test origins (up to the configured maximum).

Models represented in its prediction output include:

- Linear Regression
- Naive
- Seasonal Naive 7
- Selected Model

The final-test script writes:

```text
output/integrated_final_test/
    final_test_predictions.csv
    final_test_summary.csv
    series_test_metrics.csv
    series_win_rates.csv
    final_test_metadata.json
```

### Metrics

- **MAE:** average absolute price error, in INR/quintal.
- **RMSE:** square root of average squared error; larger misses receive more weight.
- **MAPE:** average absolute percentage error.

Lower values are generally better for all three metrics.

The test output also includes series-level win-rate comparisons against the Naive baseline.

Do not describe MAPE as “accuracy” or claim a fixed accuracy percentage. Report the actual MAE, RMSE, and MAPE values, together with the evaluation sample and test design.

---

## 13. Production forecasting

Run all levels:

```powershell
python -m src.forecast_integrated
```

Run only market forecasts:

```powershell
python -m src.forecast_integrated --level MARKET
```

Run only district forecasts:

```powershell
python -m src.forecast_integrated --level DISTRICT
```

The script also accepts commodity, district, and market filters. Check the exact accepted values and combinations with:

```powershell
python -m src.forecast_integrated --help
```

### Production input files

```text
data/processed/integrated_v2_live/integrated_market_daily.parquet
data/processed/integrated_v2_live/integrated_district_daily.parquet
```

### Production model artifacts

```text
output/integrated_model_training/models/market_linear_models.joblib
output/integrated_model_training/models/district_linear_models.joblib
```

### Production outputs

```text
output/production_forecasts/
    integrated_forecasts.csv
    forecast_run_metadata.json
```

The forecast output contains fields such as level, series identifiers, forecast step, latest observation date and price, predicted price, model used, observation count, freshness status, and related metadata. Refer to the actual CSV header for the exact current schema.

The script uses a five-observation horizon. Its freshness logic uses a configured age threshold; inspect the output's freshness field before interpreting a forecast as current.

---

## 14. Build the map data and validate geographic coverage

The map-data builder is:

```powershell
python -m src.build_market_map_data
```

It combines production forecasts, integrated market history, and reviewed market-coordinate data to create map-ready records.

The coordinate review workflow in the source includes:

```powershell
python -m src.geocode_market_locations
python -m src.review_market_coordinates
```

Run geocoding/review only when the coordinate source files and required configuration are available and when coordinates need to be refreshed. The daily forecasting process should reuse reviewed coordinates rather than geocode every day.

Validate the map dataset:

```powershell
python -m src.validate_market_map_data
```

The validation script checks the map data and reports series counts, freshness, and coordinate coverage. A market may have a valid forecast but no map marker if its coordinates are unavailable.

---

## 15. Generate final Excel reports and interactive map

Once all required inputs exist, run:

```powershell
python -m src.deliverables
```

The supplied `deliverables.py` requires all of the following:

```text
output/production_forecasts/integrated_forecasts.csv
data/processed/integrated_v2_live/integrated_market_daily.parquet
data/processed/integrated_v2_live/integrated_district_daily.parquet
output/integrated_final_test/final_test_predictions.csv
```

It generates these outputs under `output/deliverables/`:

```text
production_forecast_report.xlsx
actual_vs_predicted.xlsx
maharashtra_mandi_forecast_map.html
map_location_coverage.csv
```

### Production forecast report

Provides the production forecast view alongside recent actual observations and supporting dashboard/performance/data-quality information.

### Actual-versus-predicted report

Uses historical final-test predictions to show how model forecasts compared with actual observations.

### Interactive map

The Folium HTML map presents geographic mandi information and forecast-related details. Open the HTML file in a modern browser:

```powershell
start .\output\deliverables\maharashtra_mandi_forecast_map.html
```

The map includes the filters, price visualisation, and popup/hover details implemented in the supplied `deliverables.py`. Map coverage information is also written to CSV.

---

## 16. Recommended execution order

### One-time or occasional setup

1. Create and activate the Python environment.
2. Install dependencies.
3. Verify the historical source and required configuration/crosswalk files.
4. Run historical extraction, cleaning, aggregation, and reporting if the historical datasets are not already prepared.
5. Run live collection and aggregation.
6. Integrate historical and live data.
7. Train model artifacts.
8. Run validation-based model selection and final-test evaluation.
9. Generate production forecasts.
10. Build and validate map data.
11. Generate Excel and map deliverables.

### Regular data refresh

When the historical foundation and model artifacts already exist, the operational refresh sequence is:

```powershell
python -m src.run_live_collection --all-markets --commodities WHEAT MAIZE --delay-seconds 5 --resume
python -m src.aggregate_live
python -m src.integrate_live
python -m src.forecast_integrated
python -m src.build_market_map_data
python -m src.validate_market_map_data
python -m src.deliverables
```

Run the sequence from the project root and check each command's completion and output before moving to the next one.

This is a proposed operational order based on the module dependencies in the source. Confirm the live input/output folder conventions in the local working copy before using it as an unattended scheduled job.

### Periodic model maintenance

Model evaluation and retraining should be performed on a planned schedule or when monitoring indicates deterioration. Do not assume that the daily live-data refresh automatically retrains the models.

---

## 17. Troubleshooting

### `ModuleNotFoundError: No module named 'src'`

- Change directory to the project root (the folder containing `src`).
- Activate the intended virtual environment.
- Run the module with `python -m src.module_name`, not by executing a file from inside `src`.

### Parquet engine or DuckDB errors

Install or repair the required packages:

```powershell
python -m pip install --upgrade duckdb pyarrow
```

Check that downloaded Parquet files are readable and complete.

### Hugging Face download errors

- Check internet connectivity.
- Check whether the repository is accessible.
- Review the extraction log and failure CSV.
- Re-run extraction after correcting the issue; already readable local files are reused.

### Live collection returns no prices

A successful request may have no reported price observations for that market/commodity. Review the collection report and distinguish no-price responses from request failures. Do not replace missing prices with zero.

### Integration reports duplicate keys

Inspect the collision CSV created by the integration script. Resolve the duplicate market mapping or source conflict before rerunning integration. Do not silently average duplicate market/date records.

### Model artifact not found

Run:

```powershell
python -m src.train_integrated_models
```

Then confirm that both market and district model registry files exist under `output/integrated_model_training/models/`.

### Forecast input file not found

Confirm that the integration stage created both integrated Parquet files and that they are in:

```text
data/processed/integrated_v2_live/
```

### Deliverables script reports a missing input

Run the upstream stages first:
- Production forecasts: `python -m src.forecast_integrated`
- Final-test predictions: `python -m src.evaluate_integrated_final_test`
- Integrated datasets: `python -m src.integrate_live`

### Map has fewer markers than forecast series

Some forecast series do not have reviewed coordinates. Check `map_location_coverage.csv` and the coordinate review data. Missing coordinates affect map display, not necessarily forecast generation.

---

## 18. Operational and modelling cautions

1. A reporting observation is not guaranteed to occur every calendar day.
2. Missing observations must not be interpreted as zero prices.
3. Market and district series are separate forecasting tasks and should be monitored separately.
4. A forecast can exist for a series whose latest observation is stale; always inspect freshness metadata.
5. Model evaluation must use chronological splits to avoid future information leaking into training.
6. Compare candidate models on identical series, origins, and forecast steps before declaring one superior.
7. Do not use the final test set to tune candidate models.
8. Do not promote a more complex model unless it demonstrates a meaningful and repeatable improvement over the current production approach.
9. Model performance should be communicated with MAE, RMSE, MAPE, sample counts, and test design—not an unsupported “accuracy” claim.
10. Keep backups of the last known-good integrated data, model artifacts, and deliverables before changing the pipeline.

---

## 19. Future development roadmap

The following are proposed next steps, not claims that they are already implemented:

### Model improvement
- Evaluate Random Forest, Extra Trees, and HistGradientBoosting against current baselines.
- Use identical chronological validation/test origins for every candidate.
- Compare MAE, RMSE, MAPE, and series-level win rates.
- Test pooled/global models only if they are computationally practical and methodologically justified.
- Deploy a candidate only if it beats the incumbent on fair out-of-sample evaluation.

### Monitoring
- Track new actual prices against previous forecasts.
- Monitor error by commodity, district, and mandi.
- Detect stale series and collection failures.
- Record dataset version, model version, and forecast run time.

### User interface
- Provide commodity, district, and mandi selection.
- Show actual history and five forecast observations.
- Display model used, performance, and data freshness.
- Provide map and downloadable report access.

### Governance and reproducibility
- Pin package versions in a requirements file.
- Keep run logs and metadata.
- Version the training data and model artifacts.
- Add automated checks for duplicate keys, missing columns, invalid prices, and stale data.
- Document recovery and rerun procedures.

---

## 20. Before handing the project to another person

Confirm that the handover folder includes:

- Complete project source code.
- Required configuration and crosswalk files.
- A dependency file with tested package versions.
- Instructions for any required API or dataset access.
- Historical and integrated data, or a clear reproducible process to obtain them.
- Model artifacts if production forecasting is expected immediately.
- Latest forecast and evaluation outputs.
- Coordinate review files required by the map.
- This README.

**The source ZIP used to prepare this README contained the `src` code snapshot only.** It did not independently verify every data file, configuration crosswalk, credential, generated output, or package version in the full working project. Before treating this as a production handover, verify those assets in the complete project directory.


---

## 21. Experimental ML candidate comparison (updated evaluator)

A revised version of `src/evaluate_integrated_final_test.py` is supplied separately as `evaluate_integrated_final_test_ML_candidates.py`. Copy this file over the existing project file:

```text
src/evaluate_integrated_final_test.py
```

The revised evaluator preserves the existing final-test outputs and adds a separate matched-sample experiment for:

- Linear Regression
- Naive
- Seasonal Naive 7
- Validation-selected model
- Random Forest
- Extra Trees
- HistGradientBoosting

### First run: small smoke test

From the project root, after replacing the evaluator:

```powershell
python -m src.evaluate_integrated_final_test --skip-existing-final-test --ml-max-series 20 --ml-max-origins 2
```

This skips regenerating the existing full final-test reports and limits the ML candidate experiment to the first 20 eligible series per level. Use this run to confirm that all candidate models fit and that the output files are created. It is a code/runtime check, not a representative final performance result.

### Full candidate experiment

After the smoke test completes successfully:

```powershell
python -m src.evaluate_integrated_final_test --ml-max-origins 2
```

This evaluates all eligible series. The additional candidate experiment uses two deterministic chronological origins per series by default to keep the tree models practical on a laptop. All models are evaluated on the same retained series, origins, actual dates, and five forecast steps. An origin is excluded for every model if any model fails to produce a complete five-step forecast.

Optional controls:

```powershell
python -m src.evaluate_integrated_final_test --help
```

- `--ml-max-series N`: smoke-test limit, applied separately to each level.
- `--ml-max-origins N`: number of selected chronological test origins per series.
- `--skip-ml-candidates`: run only the original final-test evaluation.
- `--skip-existing-final-test`: run only the ML candidate experiment and leave the existing final-test files untouched.

### Candidate settings

The initial settings are fixed in the evaluator and are not tuned against the final test:

| Candidate | Initial settings |
|---|---|
| Random Forest | 25 trees, max depth 8, minimum leaf size 5 |
| Extra Trees | 25 trees, max depth 8, minimum leaf size 5 |
| HistGradientBoosting | 80 iterations, 15 max leaf nodes, L2 regularisation 1.0 |

All candidates use the same nine lag/rolling-mean features as the Linear Regression model and generate forecasts recursively for five reporting observations.

### New outputs

The additional experiment writes to:

```text
output/integrated_final_test/ml_candidate_comparison/
    ml_candidate_predictions.csv
    ml_candidate_summary.csv
    ml_candidate_series_metrics.csv
    ml_candidate_win_rates.csv
    ml_candidate_step_summary.csv
    ml_candidate_metadata.json
```

Use `ml_candidate_summary.csv` for the overall comparison by level, commodity, and model. Use `ml_candidate_win_rates.csv` for paired series-level comparisons against Naive, Linear Regression, and the validation-selected model.

**Production remains unchanged.** This experiment only evaluates candidates. It does not replace the production model artifacts or modify `forecast_integrated.py`. Do not deploy a candidate until its performance has been reviewed and a separate deployment change is deliberately approved.
