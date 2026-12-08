from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed" / "integrated_v2_live"
SELECTION_DIR = ROOT / "output" / "integrated_model_selection"
OUT_DIR = ROOT / "output" / "integrated_final_test"

HORIZON = 5
MAX_LAG = 30
MAX_TEST_ORIGINS = 12
MIN_OBSERVATIONS = 365

OUT_DIR.mkdir(parents=True, exist_ok=True)


def make_training_matrix(values):
    values = np.asarray(values, dtype=float)
    indices = np.arange(MAX_LAG, len(values))

    if len(indices) == 0:
        return None, None

    cumulative = np.concatenate([[0.0], np.cumsum(values)])

    X = np.column_stack([
        values[indices - 1],
        values[indices - 2],
        values[indices - 3],
        values[indices - 7],
        values[indices - 14],
        values[indices - 30],
        (cumulative[indices] - cumulative[indices - 7]) / 7,
        (cumulative[indices] - cumulative[indices - 14]) / 14,
        (cumulative[indices] - cumulative[indices - 30]) / 30,
    ])

    y = values[indices]
    valid = np.isfinite(X).all(axis=1) & np.isfinite(y)

    return X[valid], y[valid]


def make_features(history):
    x = np.asarray(history, dtype=float)

    return np.array([[
        x[-1], x[-2], x[-3],
        x[-7], x[-14], x[-30],
        np.mean(x[-7:]),
        np.mean(x[-14:]),
        np.mean(x[-30:]),
    ]])


def forecast_lr(history):
    X, y = make_training_matrix(history)

    if X is None or len(y) < 100:
        return None

    model = LinearRegression()
    model.fit(X, y)

    simulated_history = list(np.asarray(history, dtype=float))
    predictions = []

    for _ in range(HORIZON):
        prediction = max(
            float(model.predict(make_features(simulated_history))[0]),
            0.01
        )
        predictions.append(prediction)
        simulated_history.append(prediction)

    return np.asarray(predictions)


def forecast_naive(history):
    return np.repeat(float(history[-1]), HORIZON)


def forecast_seasonal_naive(history):
    return np.asarray(history[-7:-2], dtype=float)


def series_key(row, keys):
    return tuple(str(row[k]).strip() for k in keys)


def load_selection(level, keys):
    path = SELECTION_DIR / f"{level.lower()}_model_selection.csv"
    selection = pd.read_csv(path)

    result = {}

    for _, row in selection.iterrows():
        result[series_key(row, keys)] = row["selected_model"]

    return result


def load_data(path, level):
    df = pd.read_parquet(path)

    if level == "MARKET":
        target = "mandi_modal_price"
        keys = ["district", "market", "commodity"]
    else:
        target = "district_modal_price"
        keys = ["district", "commodity"]

    required = keys + ["arrival_date", target]
    df = df[required].copy()

    df["arrival_date"] = pd.to_datetime(
        df["arrival_date"], errors="coerce"
    )
    df[target] = pd.to_numeric(df[target], errors="coerce")

    df = df.dropna(subset=required)
    df = df[df[target] > 0]

    if df.duplicated(keys + ["arrival_date"]).any():
        raise ValueError(f"{level}: duplicate series/date keys found")

    return df, target, keys


def evaluate_level(level, path):
    print("\n" + "=" * 70)
    print("FINAL UNTOUCHED TEST:", level)
    print("=" * 70)

    df, target, keys = load_data(path, level)
    selected_models = load_selection(level, keys)

    prediction_rows = []
    series_count = 0
    skipped = 0

    for number, (group_id, group) in enumerate(
        df.groupby(keys, sort=False), start=1
    ):
        group = group.sort_values("arrival_date")

        values = group[target].to_numpy(dtype=float)
        dates = group["arrival_date"].to_numpy()

        if len(values) < MIN_OBSERVATIONS:
            continue

        key = (
            group_id if isinstance(group_id, tuple)
            else (group_id,)
        )
        key = tuple(str(x).strip() for x in key)

        selected = selected_models.get(key)

        if selected not in ("NAIVE", "LINEAR_REGRESSION"):
            skipped += 1
            continue

        # Final 20% is strictly held out.
        test_start = int(len(values) * 0.80)

        if test_start < MIN_OBSERVATIONS:
            skipped += 1
            continue

        possible_origins = np.arange(
            test_start,
            len(values) - HORIZON + 1
        )

        if len(possible_origins) == 0:
            skipped += 1
            continue

        if len(possible_origins) > MAX_TEST_ORIGINS:
            positions = np.linspace(
                0,
                len(possible_origins) - 1,
                MAX_TEST_ORIGINS
            ).round().astype(int)

            origins = possible_origins[positions]
        else:
            origins = possible_origins

        valid_origins = 0

        for origin in origins:
            history = values[:origin]
            actual = values[origin:origin + HORIZON]
            forecast_dates = dates[origin:origin + HORIZON]

            lr_pred = forecast_lr(history)

            if lr_pred is None:
                continue

            naive_pred = forecast_naive(history)
            seasonal_pred = forecast_seasonal_naive(history)

            candidates = {
                "LINEAR_REGRESSION": lr_pred,
                "NAIVE": naive_pred,
                "SEASONAL_NAIVE_7": seasonal_pred,
            }

            candidates["SELECTED_MODEL"] = candidates[selected]

            for model_name, predictions in candidates.items():
                for step in range(len(actual)):
                    prediction_rows.append({
                        "level": level,
                        **dict(zip(keys, key)),
                        "selected_model": selected,
                        "test_origin_date": str(
                            pd.Timestamp(dates[origin - 1]).date()
                        ),
                        "forecast_date": str(
                            pd.Timestamp(forecast_dates[step]).date()
                        ),
                        "forecast_step": step + 1,
                        "model": model_name,
                        "actual": float(actual[step]),
                        "predicted": float(predictions[step]),
                        "absolute_error": float(
                            abs(actual[step] - predictions[step])
                        ),
                        "squared_error": float(
                            (actual[step] - predictions[step]) ** 2
                        ),
                        "absolute_percentage_error": float(
                            abs(actual[step] - predictions[step])
                            / actual[step] * 100
                        ),
                    })

            valid_origins += 1

        if valid_origins:
            series_count += 1
        else:
            skipped += 1

        if number % 100 == 0:
            print(
                f"Processed {number} series | "
                f"tested: {series_count} | skipped: {skipped}"
            )

    result = pd.DataFrame(prediction_rows)

    if result.empty:
        raise ValueError(f"No test predictions generated for {level}")

    print("\nTested series:", series_count)
    print("Skipped series:", skipped)
    print("Prediction rows:", len(result))

    return result


def calculate_metrics(df, group_columns):
    records = []

    for group_id, group in df.groupby(group_columns, dropna=False):
        if not isinstance(group_id, tuple):
            group_id = (group_id,)

        actual = group["actual"].to_numpy(dtype=float)
        predicted = group["predicted"].to_numpy(dtype=float)
        errors = actual - predicted

        record = dict(zip(group_columns, group_id))
        record.update({
            "n_predictions": len(group),
            "MAE": float(np.mean(np.abs(errors))),
            "RMSE": float(np.sqrt(np.mean(errors ** 2))),
            "MAPE_pct": float(np.mean(
                np.abs(errors) / actual * 100
            )),
        })

        records.append(record)

    return pd.DataFrame(records)


def main():
    market = evaluate_level(
        "MARKET",
        DATA_DIR / "integrated_market_daily.parquet"
    )

    district = evaluate_level(
        "DISTRICT",
        DATA_DIR / "integrated_district_daily.parquet"
    )

    predictions = pd.concat(
        [market, district],
        ignore_index=True
    )

    predictions.to_csv(
        OUT_DIR / "final_test_predictions.csv",
        index=False
    )

    # Overall performance by level, commodity and model.
    summary = calculate_metrics(
        predictions,
        ["level", "commodity", "model"]
    )

    summary.to_csv(
        OUT_DIR / "final_test_summary.csv",
        index=False
    )

    # Individual series performance.
    series_metrics = calculate_metrics(
        predictions,
        [
            "level", "district", "commodity",
            "market", "model"
        ]
    )

    series_metrics.to_csv(
        OUT_DIR / "series_test_metrics.csv",
        index=False
    )

    # Series-level win rates against Naive.
    comparison = series_metrics.pivot_table(
        index=["level", "district", "commodity", "market"],
        columns="model",
        values="MAE"
    ).reset_index()

    win_records = []

    for level in ["MARKET", "DISTRICT"]:
        subset = comparison[
            comparison["level"] == level
        ].copy()

        for model in [
            "LINEAR_REGRESSION",
            "SEASONAL_NAIVE_7",
            "SELECTED_MODEL",
        ]:
            if model not in subset.columns:
                continue

            valid = subset[[model, "NAIVE"]].dropna()

            win_records.append({
                "level": level,
                "model": model,
                "series_compared": len(valid),
                "win_rate_vs_naive_pct": (
                    float((valid[model] < valid["NAIVE"]).mean() * 100)
                    if len(valid) else np.nan
                ),
                "tie_rate_pct": (
                    float((valid[model] == valid["NAIVE"]).mean() * 100)
                    if len(valid) else np.nan
                ),
            })

    win_rates = pd.DataFrame(win_records)

    win_rates.to_csv(
        OUT_DIR / "series_win_rates.csv",
        index=False
    )

    metadata = {
        "source": "integrated_v2_live",
        "selection_source": "integrated_model_selection",
        "test_period": "final 20% of each series",
        "test_origins": MAX_TEST_ORIGINS,
        "forecast_horizon": HORIZON,
        "training_method": "expanding window; refit at each test origin",
        "test_used_for_model_selection": False,
        "models_compared": [
            "LINEAR_REGRESSION",
            "NAIVE",
            "SEASONAL_NAIVE_7",
            "SELECTED_MODEL",
        ],
        "metric_definitions": {
            "MAE": "Mean absolute error in INR per quintal",
            "RMSE": "Root mean squared error in INR per quintal",
            "MAPE_pct": "Mean absolute percentage error",
        },
    }

    with open(
        OUT_DIR / "final_test_metadata.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(metadata, f, indent=4)

    print("\n" + "=" * 70)
    print("FINAL TEST SUMMARY")
    print("=" * 70)

    print(
        summary.sort_values(
            ["level", "commodity", "model"]
        ).round(2).to_string(index=False)
    )

    print("\nSERIES WIN RATES VS NAIVE")
    print(win_rates.round(2).to_string(index=False))

    print("\nFINAL TEST COMPLETE.")
    print("Output:", OUT_DIR)


if __name__ == "__main__":
    main()
