import csv
import tempfile
from pathlib import Path
from unittest.mock import patch
from src import extract_live

sample = {
    "source": "AGMARKNET_LIVE_API",
    "state": "MAHARASHTRA",
    "state_id": 20,
    "market_id": 146,
    "market_name": "Akola",
    "commodity": "WHEAT",
    "commodity_id": 1,
    "variety": "APMC Akola - Sharbati",
    "arrival_date": "2026-11-30",
    "modal_price": 3925.0,
    "price_unit": "INR_PER_QUINTAL",
    "retrieved_at": "2026-12-02T18:00:00+05:30",
    "raw_file": "test.json",
}

with tempfile.TemporaryDirectory() as tmp:
    test_dir = Path(tmp)
    test_file = test_dir / "test.csv"

    with patch.object(extract_live, "OUT_DIR", test_dir), \
         patch.object(extract_live, "OUT_FILE", test_file):

        first = extract_live.append_rows([sample.copy()])
        duplicate = extract_live.append_rows([sample.copy()])

        revised_snapshot = sample.copy()
        revised_snapshot["retrieved_at"] = "2026-12-02T18:05:00+05:30"
        revised_snapshot["modal_price"] = 3950.0

        later = extract_live.append_rows([revised_snapshot])

        with test_file.open(encoding="utf-8", newline="") as f:
            saved = list(csv.DictReader(f))

        print("FIRST INSERT:", first)
        print("EXACT DUPLICATE:", duplicate)
        print("LATER SNAPSHOT:", later)
        print("TOTAL SAVED ROWS:", len(saved))
        print("SAVED PRICES:", [r["modal_price"] for r in saved])
