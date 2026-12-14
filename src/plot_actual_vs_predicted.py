from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "output" / "integrated_final_test" / "final_test_predictions.csv"
OUT = ROOT / "output" / "integrated_final_test" / "charts"
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT)
df["forecast_date"] = pd.to_datetime(df["forecast_date"])

df = df[df["model"] == "LINEAR_REGRESSION"].copy()

def plot_series(level, district, commodity, market=None):
    data = df[
        (df["level"] == level) &
        (df["district"].str.lower() == district.lower()) &
        (df["commodity"].str.lower() == commodity.lower())
    ].copy()

    if level == "MARKET":
        data = data[
            data["market"].str.lower() == market.lower()
        ]

    if data.empty:
        print(f"No test predictions found for {level}: {district}, {commodity}, {market}")
        return

    # Combine overlapping test-origin predictions by forecast date.
    chart = (
        data.groupby("forecast_date")
        .agg(
            actual=("actual", "mean"),
            predicted=("predicted", "mean")
        )
        .reset_index()
        .sort_values("forecast_date")
    )

    plt.figure(figsize=(13, 6))
    plt.plot(
        chart["forecast_date"], chart["actual"],
        label="Actual Price", linewidth=2
    )
    plt.plot(
        chart["forecast_date"], chart["predicted"],
        label="Predicted Price", linewidth=2
    )

    title = f"{level} | {district} | {commodity}"
    if market:
        title += f" | {market}"

    plt.title(title)
    plt.xlabel("Date")
    plt.ylabel("Modal Price (? per quintal)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.xticks(rotation=45)
    plt.tight_layout()

    filename = f"{level.lower()}_{district}_{commodity}"
    if market:
        filename += f"_{market}"

    path = OUT / f"{filename.lower().replace(' ', '_')}.png"
    plt.savefig(path, dpi=300)
    plt.show()
    plt.close()

    print("Saved:", path)
    print("Dates plotted:", len(chart))


# Market-level chart
plot_series("MARKET", "Pune", "Wheat", "Baramati")

# District-level chart
plot_series("DISTRICT", "Pune", "Wheat")

