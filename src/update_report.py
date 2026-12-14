from pathlib import Path
import pandas as pd
import numpy as np
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.chart import BarChart, Reference
from openpyxl.utils import get_column_letter

ROOT = Path.cwd()

CSV = ROOT / "output/integrated_final_test/final_test_predictions.csv"
XLSX = ROOT / "output/manager_comparison/manager_actual_vs_predicted.xlsx"

df = pd.read_csv(CSV, low_memory=False)

models = ["LINEAR_REGRESSION", "NAIVE", "SELECTED_MODEL"]
df = df[df["model"].isin(models)].copy()

summary = (
    df.groupby(["level", "commodity", "model"])
      .agg(
          predictions=("actual", "count"),
          MAE=("absolute_error", "mean"),
          RMSE=("squared_error", lambda x: np.sqrt(x.mean())),
          MAPE=("absolute_percentage_error", "mean")
      )
      .reset_index()
)

wb = load_workbook(XLSX)

sheet_name = "Final_Test_Model_Comparison"

if sheet_name in wb.sheetnames:
    del wb[sheet_name]

ws = wb.create_sheet(sheet_name, 0)

ws["A1"] = "MAHARASHTRA MARKET – FINAL TEST MODEL COMPARISON"
ws["A1"].font = Font(bold=True, size=16, color="FFFFFF")
ws["A1"].fill = PatternFill("solid", fgColor="17365D")
ws.merge_cells("A1:H1")

ws["A2"] = "Out-of-sample evaluation | Errors in INR per quintal | Lower is better"
ws["A2"].font = Font(italic=True, color="666666")

headers = [
    "Level", "Commodity", "Model", "Predictions",
    "MAE", "RMSE", "MAPE (%)", "LR MAE Improvement vs Naive (%)"
]

for col, value in enumerate(headers, 1):
    cell = ws.cell(row=4, column=col, value=value)
    cell.font = Font(bold=True, color="FFFFFF")
    cell.fill = PatternFill("solid", fgColor="305496")
    cell.alignment = Alignment(wrap_text=True, vertical="center")

row = 5

for level in ["MARKET", "DISTRICT"]:
    for commodity in ["WHEAT", "MAIZE"]:
        subset = summary[
            (summary["level"] == level) &
            (summary["commodity"] == commodity)
        ]

        values = {
            r["model"]: r for _, r in subset.iterrows()
        }

        naive_mae = values["NAIVE"]["MAE"]

        for model in models:
            r = values[model]
            improvement = (
                (naive_mae - r["MAE"]) / naive_mae * 100
                if model == "LINEAR_REGRESSION" else None
            )

            data = [
                level,
                commodity,
                model,
                int(r["predictions"]),
                round(r["MAE"], 2),
                round(r["RMSE"], 2),
                round(r["MAPE"], 2),
                round(improvement, 2) if improvement is not None else None
            ]

            for col, value in enumerate(data, 1):
                ws.cell(row=row, column=col, value=value)

            row += 1

# Formatting
ws.freeze_panes = "A5"
ws.auto_filter.ref = f"A4:H{row-1}"
ws.row_dimensions[4].height = 35

widths = [15, 15, 23, 15, 14, 14, 14, 32]
for i, width in enumerate(widths, 1):
    ws.column_dimensions[get_column_letter(i)].width = width

for cells in ws.iter_rows(min_row=5, max_row=row-1, min_col=5, max_col=8):
    for cell in cells:
        cell.number_format = "0.00"

# MAE comparison chart
chart = BarChart()
chart.type = "bar"
chart.style = 10
chart.title = "MAE Comparison – Final Test"
chart.y_axis.title = "Level and Commodity"
chart.x_axis.title = "MAE (INR per quintal)"
chart.height = 9
chart.width = 18
chart.grouping = "clustered"

# Chart uses the first six columns: category + model values
# Create a compact chart data table on the right.
start_col = 10
ws.cell(row=4, column=start_col, value="Category")
for j, model in enumerate(models, start_col + 1):
    ws.cell(row=4, column=j, value=model)

chart_row = 5
for level in ["MARKET", "DISTRICT"]:
    for commodity in ["WHEAT", "MAIZE"]:
        ws.cell(chart_row, start_col, f"{level} {commodity}")

        subset = summary[
            (summary["level"] == level) &
            (summary["commodity"] == commodity)
        ]

        vals = {r["model"]: r["MAE"] for _, r in subset.iterrows()}

        for j, model in enumerate(models, start_col + 1):
            ws.cell(chart_row, j, round(vals[model], 2))

        chart_row += 1

data = Reference(
    ws,
    min_col=start_col + 1,
    max_col=start_col + len(models),
    min_row=4,
    max_row=chart_row - 1
)

cats = Reference(
    ws,
    min_col=start_col,
    min_row=5,
    max_row=chart_row - 1
)

chart.add_data(data, titles_from_data=True)
chart.set_categories(cats)
ws.add_chart(chart, "J11")

# Manager interpretation
note_row = chart_row + 2
ws.cell(note_row, 1, "INTERPRETATION")
ws.cell(note_row, 1).font = Font(bold=True, color="FFFFFF")
ws.cell(note_row, 1).fill = PatternFill("solid", fgColor="17365D")

notes = [
    "Linear Regression has lower aggregate MAE than Naive in all four level-commodity groups.",
    "The largest relative MAE improvement is for District Wheat.",
    "Selected Model uses validation-based per-series model selection; it is not guaranteed to outperform LR on the final test.",
    "These are historical out-of-sample results, not a guarantee of future forecast accuracy.",
    "MAPE is percentage error, not model accuracy."
]

for i, note in enumerate(notes, note_row + 1):
    ws.cell(i, 1, "• " + note)
    ws.merge_cells(start_row=i, start_column=1, end_row=i, end_column=8)
    ws.cell(i, 1).alignment = Alignment(wrap_text=True)

wb.save(XLSX)

print("UPDATED SUCCESSFULLY")
print("Workbook:", XLSX)
print("\nFinal-test comparison:")
print(summary.to_string(index=False))
