import json
import glob
from pathlib import Path
from collections import Counter
from src.extract_live import normalize

files = glob.glob("data/raw/agmarknet_live/2026-12-02/*.json")
total = Counter()
results = []

for file in files:
    p = Path(file)

    with open(p, encoding="utf-8") as f:
        payload = json.load(f)

    market_id = int(p.name.split("_")[1])
    commodity = p.name.split("_")[2]
    commodity_id = 1 if commodity == "WHEAT" else 4

    rows = normalize(
        payload, market_id, "TEST", commodity,
        commodity_id, "TEST_ONLY", p
    )

    total["raw"] += len(payload.get("data", []))
    total["normalized"] += len(rows)
    total["valid"] += sum(r["modal_price"] is not None for r in rows)
    total["missing"] += sum(r["modal_price"] is None for r in rows)
    total["unknown"] += sum(r["variety"] == "Unknown" for r in rows)

    results.append((
        p.name,
        len(payload.get("data", [])),
        len(rows),
        sum(r["modal_price"] is not None for r in rows)
    ))

print("FILES TESTED:", len(files))
print("TOTALS:", dict(total))
print("\nFILE RESULTS:")
for result in results:
    print(result)
