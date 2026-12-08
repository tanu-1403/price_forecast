from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed" / "integrated_v2_live"
OUT_DIR = ROOT / "output" / "integrated_model_selection"
MODEL_DIR = OUT_DIR / "models"

MARKET_FILE = DATA_DIR / "integrated_market_daily.parquet"
DISTRICT_FILE = DATA_DIR / "integrated_district_daily.parquet"

MIN_OBSERVATIONS = 365
HORIZON = 5
MAX_LAG = 30
MAX_ORIGINS = 8

DEVELOPMENT_FRACTION = 0.80
VALIDATION_START_FRACTION = 0.60

OUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def make_features(history):
    x = np.asarray(history, dtype=float)

    return np.array([
        x[-1], x[-2], x[-3],
        x[-7], x[-14], x[-30],
        np.mean(x[-7:]),
        np.mean(x[-14:]),
        np.mean(x[-30:]),
    ], dtype=float)


def make_training_matrix(values):
    values = np.asarray(values, dtype=float)

    if len(values) <= MAX_LAG:
        return None, None

    indices = np.arange(MAX_LAG, len(values))

    X = np.column_stack([
        values[indices - 1],
        values[indices - 2],
        values[indices - 3],
        values[indices - 7],
        values[indices - 14],
        values[indices - 30],
        rolling_mean(values, indices, 7),
        rolling_mean(values, indices, 14),
        rolling_mean(values, indices, 30),
    ])

    y = values[indices]

    valid = np.isfinite(X).all(axis=1) & np.isfinite(y)

    return X[valid], y[valid]


def rolling_mean(values, indices, window):
    cumulative = np.concatenate([[0.0], np.cumsum(values)])

    return (
        cumulative[indices] - cumulative[indices - window]
    ) / window


def forecast_lr(model, history):
    history = list(np.asarray(history, dtype=float))
    result = []

    for _ in range(HORIZON):
        x = make_features(history).reshape(1, -1)
        prediction = max(float(model.predict(x)[0]), 0.01)
        result.append(prediction)
        history.append(prediction)

    return np.asarray(result)


def forecast_naive(history):
    return np.repeat(float(history[-1]), HORIZON)


def validation_origins(n):
    development_end = int(n * DEVELOPMENT_FRACTION)

    first = max(
        MIN_OBSERVATIONS,
        int(n * VALIDATION_START_FRACTION)
    )

    last = development_end - HORIZON

    if first > last:
        return []

    candidates = np.arange(first, last + 1)

    if len(candidates) <= MAX_ORIGINS:
        return candidates.tolist()

    selected = np.linspace(
        0, len(candidates) - 1, MAX_ORIGINS
    ).round().astype(int)

    return candidates[selected].tolist()


def select_model(values):
    origins = validation_origins(len(values))

    if not origins:
        return None

    lr_errors = []
    naive_errors = []

    for origin in origins:
        history = values[:origin]
        actual = values[origin:origin + HORIZON]

        X, y = make_training_matrix(history)

        if X is None or len(y) < 100:
            continue

        model = LinearRegression()
        model.fit(X, y)

        lr_pred = forecast_lr(model, history)
        naive_pred = forecast_naive(history)

        lr_errors.extend(np.abs(actual - lr_pred))
        naive_errors.extend(np.abs(actual - naive_pred))

    if not lr_errors:
        return None

    lr_mae = float(np.mean(lr_errors))
    naive_mae = float(np.mean(naive_errors))

    # Tie goes to Naive because it is simpler.
    selected = (
        "LINEAR_REGRESSION"
        if lr_mae < naive_mae
        else "NAIVE"
    )

    return {
        "selected_model": selected,
        "validation_lr_mae": lr_mae,
        "validation_naive_mae": naive_mae,
        "validation_improvement_pct": (
            (naive_mae - lr_mae) / naive_mae * 100
            if naive_mae > 0 else np.nan
        ),
        "validation_origins": len(origins),
        "validation_predictions": len(lr_errors),
    }


def load_data(path, level):
    df = pd.read_parquet(path)

    if level == "MARKET":
        target = "mandi_modal_price"
        keys = ["district", "market", "commodity"]
    else:
        target = "district_modal_price"
        keys = ["district", "commodity"]

    required = keys + ["arrival_date", target]
    missing = sorted(set(required) - set(df.columns))

    if missing:
        raise ValueError(f"{level}: missing columns {missing}")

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


def run_level(level, path):
    print("\n" + "=" * 70)
    print("MODEL SELECTION:", level)
    print("=" * 70)

    df, target, keys = load_data(path, level)

    registry = {}
    records = []

    grouped = df.groupby(keys, sort=False)

    for number, (series_id, group) in enumerate(grouped, start=1):
        group = group.sort_values("arrival_date")

        values = group[target].to_numpy(dtype=float)
        dates = group["arrival_date"]

        if len(values) < MIN_OBSERVATIONS:
            continue

        selection = select_model(values)

        if selection is None:
            continue

        selected = selection["selected_model"]

        # Refit the chosen model on all observations.
        if selected == "LINEAR_REGRESSION":
            X, y = make_training_matrix(values)

            if X is None or len(y) < 100:
                continue

            final_model = LinearRegression()
            final_model.fit(X, y)
        else:
            final_model = None

        series_key = (
            series_id if isinstance(series_id, tuple)
            else (series_id,)
        )

        series_key = tuple(str(x) for x in series_key)

        registry[series_key] = {
            "model_type": selected,
            "model": final_model,
            "last_observations": values[-MAX_LAG:].tolist(),
            "last_observation_date": str(
                pd.Timestamp(dates.iloc[-1]).date()
            ),
            "n_observations": int(len(values)),
            "target": target,
        }

        records.append({
            "level": level,
            **dict(zip(keys, series_key)),
            "n_observations": len(values),
            "first_observation": str(
                pd.Timestamp(dates.iloc[0]).date()
            ),
            "last_observation": str(
                pd.Timestamp(dates.iloc[-1]).date()
            ),
            **selection,
        })

        if number % 100 == 0:
            print(
                f"Processed {number} series | "
                f"selected: {len(registry)}"
            )

    result = pd.DataFrame(records)

    result.to_csv(
        OUT_DIR / f"{level.lower()}_model_selection.csv",
        index=False
    )

    joblib.dump({
        "level": level,
        "target": target,
        "horizon": HORIZON,
        "max_lag": MAX_LAG,
        "models": registry,
    }, MODEL_DIR / f"{level.lower()}_selected_models.joblib")

    if not result.empty:
        print("\nSELECTION COUNTS:")
        print(result["selected_model"].value_counts().to_string())

        print("\nCOMMODITY-WISE SELECTION:")
        print(
            result.groupby(
                ["commodity", "selected_model"]
            ).size().to_string()
        )

        print("\nVALIDATION PERFORMANCE:")
        print(
            result.groupby(
                ["commodity", "selected_model"]
            )[
                [
                    "validation_lr_mae",
                    "validation_naive_mae",
                    "validation_improvement_pct",
                ]
            ].mean().round(2).to_string()
        )

    print("\nSeries selected:", len(result))
    print("Saved selection and model registry.")

    return result


def main():
    market = run_level("MARKET", MARKET_FILE)
    district = run_level("DISTRICT", DISTRICT_FILE)

    combined = pd.concat(
        [market, district],
        ignore_index=True
    )

    combined.to_csv(
        OUT_DIR / "all_model_selections.csv",
        index=False
    )

    metadata = {
        "source": "integrated_v2_live",
        "latest_data_date": "2026-12-01",
        "development_fraction": DEVELOPMENT_FRACTION,
        "validation_window": "60%-80% of series observations",
        "final_test_window": "last 20% reserved",
        "horizon": HORIZON,
        "max_validation_origins": MAX_ORIGINS,
        "selection_metric": "combined five-step MAE",
        "tie_break": "NAIVE",
    }

    with open(
        OUT_DIR / "selection_metadata.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(metadata, f, indent=4)

    print("\nMODEL SELECTION COMPLETE.")
    print("Output:", OUT_DIR)


if __name__ == "__main__":
    main()
