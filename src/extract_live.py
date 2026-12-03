
"""
Controlled AGMARKNET live price collector.

Separate from the historical Hugging Face pipeline.
Archives raw API responses and preserves variety-level observations.
"""

import argparse
import csv
import json
import logging
import time
from datetime import datetime
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from . import config


BASE_URL = (
    "https://api.agmarknet.gov.in/"
    "v1/prices-and-arrivals/market-price/lastweek"
)

STATE_ID = 20

COMMODITIES = {
    "WHEAT": 1,
    "MAIZE": 4,
}

RAW_DIR = config.RAW_DIR / "agmarknet_live"
OUT_DIR = config.INTERIM_DIR / "agmarknet_live"
OUT_FILE = OUT_DIR / "live_variety_prices.csv"
LOG_FILE = config.LOG_DIR / "extract_live.log"

FIELDS = [
    "source",
    "state",
    "state_id",
    "market_id",
    "market_name",
    "commodity",
    "commodity_id",
    "variety",
    "arrival_date",
    "modal_price",
    "price_unit",
    "retrieved_at",
    "raw_file",
]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
    ],
)

log = logging.getLogger(__name__)


def fetch_json(market_id, commodity_id):
    """Fetch one market-commodity response with limited retries."""

    params = urlencode({
        "marketId": market_id,
        "stateId": STATE_ID,
        "commodityId": commodity_id,
        "includeExcel": "false",
    })

    request = Request(
        BASE_URL + "?" + params,
        headers={
            "User-Agent": "Mozilla/5.0",
            "Accept": "application/json, text/plain, */*",
            "Origin": "https://agmarknet.gov.in",
            "Referer": "https://agmarknet.gov.in/",
        },
    )

    for attempt in range(1, 4):
        try:
            with urlopen(request, timeout=30) as response:
                body = response.read().decode("utf-8")

            return json.loads(body)

        except HTTPError as exc:
            log.warning(
                "HTTP %s for market %s, commodity %s, attempt %s/3",
                exc.code, market_id, commodity_id, attempt
            )

            if exc.code not in (429, 500, 502, 503, 504):
                raise

            if exc.code == 429:
                time.sleep(15 * attempt)
                continue

        except (URLError, TimeoutError, json.JSONDecodeError) as exc:
            log.warning("Request error: %s", exc)

        if attempt < 3:
            time.sleep(5 * attempt)

    raise RuntimeError(
        f"Failed to fetch market {market_id}, commodity {commodity_id}"
    )


def save_raw(payload, market_id, commodity, retrieved_at):
    """Archive the unmodified API response."""

    folder = RAW_DIR / retrieved_at[:10]
    folder.mkdir(parents=True, exist_ok=True)

    safe_time = retrieved_at.replace(":", "-").replace("+", "_")
    path = folder / (
        f"market_{market_id}_{commodity}_{safe_time}.json"
    )

    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    return path



def normalize(
    payload,
    market_id,
    market_name,
    commodity,
    commodity_id,
    retrieved_at,
    raw_path,
):
    """Convert date-column API data into variety-level observations."""

    if not isinstance(payload, dict):
        raise ValueError("API response is not a JSON object.")

    if payload.get("success") is not True:
        raise ValueError(
            f"API did not confirm success: {payload.get('message')}"
        )

    records = payload.get("data")

    if not isinstance(records, list):
        raise ValueError("Expected API field 'data' to be a list.")

    rows = []

    for record in records:
        if not isinstance(record, dict):
            continue

        variety = str(
            record.get("variety")
            or record.get("Variety")
            or "Unknown"
        ).strip()

        raw_unit = str(record.get("unitOfPrice") or "").strip()

        # Skip records explicitly marked as non-reporting.
        if raw_unit.upper() == "NR":
            log.info(
                "Skipping non-reporting record: market=%s, commodity=%s",
                market_id, commodity
            )
            continue

        # Accept only the unit verified in the pilot.
        if raw_unit.lower() != "rs./quintal".lower():
            log.warning(
                "Skipping record with unsupported price unit %r: "
                "market=%s, variety=%s",
                raw_unit, market_id, variety
            )
            continue

        for date, value in record.items():

            try:
                datetime.strptime(str(date), "%Y-%m-%d")
            except ValueError:
                continue

            if value is None or str(value).strip().upper() in (
                "NR", "", "NA", "N/A"
            ):
                price = None
            else:
                try:
                    price = float(
                        str(value).replace(",", "").strip()
                    )

                    if price <= 0:
                        log.warning(
                            "Invalid non-positive price %r on %s "
                            "for market %s",
                            value, date, market_id
                        )
                        price = None

                except (TypeError, ValueError):
                    log.warning(
                        "Unrecognized value %r on %s",
                        value, date
                    )
                    price = None

            rows.append({
                "source": "AGMARKNET_LIVE_API",
                "state": config.STATE,
                "state_id": STATE_ID,
                "market_id": market_id,
                "market_name": market_name,
                "commodity": commodity,
                "commodity_id": commodity_id,
                "variety": variety,
                "arrival_date": date,
                "modal_price": price,
                "price_unit": "INR_PER_QUINTAL",
                "retrieved_at": retrieved_at,
                "raw_file": str(raw_path),
            })

    return rows


def append_rows(rows):
    """
    Append observations.

    A repeated observation from a later retrieval is retained.
    Only an identical market-commodity-variety-date-retrieval
    combination is skipped.
    """

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    existing = set()

    if OUT_FILE.exists():
        with OUT_FILE.open(
            "r", newline="", encoding="utf-8"
        ) as file:
            for row in csv.DictReader(file):
                existing.add((
                    row["market_id"],
                    row["commodity_id"],
                    row["variety"],
                    row["arrival_date"],
                    row["retrieved_at"],
                ))

    new_rows = []

    for row in rows:
        key = (
            str(row["market_id"]),
            str(row["commodity_id"]),
            row["variety"],
            row["arrival_date"],
            row["retrieved_at"],
        )

        if key not in existing:
            new_rows.append(row)
            existing.add(key)

    write_header = not OUT_FILE.exists()

    with OUT_FILE.open(
        "a", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)

        if write_header:
            writer.writeheader()

        writer.writerows(new_rows)

    return len(new_rows)



def collect_market(
    market_id,
    market_name,
    commodities,
    return_details=False,
):
    """Collect selected commodities for one market."""

    total_new = 0
    total_usable = 0

    for index, commodity in enumerate(commodities):

        commodity = commodity.upper()

        if commodity not in COMMODITIES:
            raise ValueError(
                f"Unsupported commodity: {commodity}"
            )

        commodity_id = COMMODITIES[commodity]

        retrieved_at = datetime.now().astimezone().isoformat(
            timespec="microseconds"
        )

        log.info(
            "Fetching %s | %s | market ID %s",
            market_name, commodity, market_id
        )

        payload = fetch_json(market_id, commodity_id)

        raw_path = save_raw(
            payload, market_id, commodity, retrieved_at
        )

        rows = normalize(
            payload,
            market_id,
            market_name,
            commodity,
            commodity_id,
            retrieved_at,
            raw_path,
        )

        usable = sum(
            row["modal_price"] is not None for row in rows
        )

        added = append_rows(rows)

        log.info(
            "%s: %d records, %d usable prices, %d newly saved",
            commodity, len(rows), usable, added
        )

        total_new += added
        total_usable += usable

        if index < len(commodities) - 1:
            time.sleep(2)

    if return_details:
        return {
            "new_rows": total_new,
            "usable_prices": total_usable,
        }

    return total_new


def main():
    parser = argparse.ArgumentParser(
        description="Controlled AGMARKNET live price collector."
    )

    parser.add_argument(
        "--market-id",
        type=int,
        required=True,
    )

    parser.add_argument(
        "--market-name",
        required=True,
    )

    parser.add_argument(
        "--commodities",
        nargs="+",
        choices=["wheat", "maize", "WHEAT", "MAIZE"],
        default=["wheat", "maize"],
    )

    args = parser.parse_args()

    added = collect_market(
        args.market_id,
        args.market_name,
        args.commodities,
    )

    log.info("Collection complete. New rows: %d", added)
    log.info("Normalized output: %s", OUT_FILE)


if __name__ == "__main__":
    main()
