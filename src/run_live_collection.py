import argparse
import csv
import logging
import time
from datetime import datetime
from pathlib import Path

from . import config, extract_live


MARKET_FILE = (
    config.EXTERNAL_DIR /
    "agmarknet_maharashtra_markets.csv"
)

REPORT_DIR = config.LOG_DIR / "live_collection_runs"

FIELDS = [
    "started_at",
    "finished_at",
    "market_id",
    "market_name",
    "commodity",
    "status",
    "new_rows",
    "usable_prices",
    "error",
]

log = logging.getLogger(__name__)


def load_markets():
    """Read and validate the Maharashtra market inventory."""

    markets = {}

    with MARKET_FILE.open(
        "r", newline="", encoding="utf-8-sig"
    ) as file:
        reader = csv.DictReader(file)

        required = {"id", "mkt_name"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(
                f"Market CSV must contain columns: {required}"
            )

        for row in reader:
            try:
                market_id = int(float(row["id"]))
            except (ValueError, TypeError):
                continue

            market_name = (row.get("mkt_name") or "").strip()

            if market_name:
                markets[market_id] = market_name

    return sorted(
        markets.items(),
        key=lambda item: (item[1].lower(), item[0])
    )



def read_completed(*report_files):
    """Read completed tasks from current and legacy reports."""

    completed = set()

    successful_statuses = {
        "SUCCESS",  # Legacy report
        "FETCH_SUCCESS_WITH_PRICES",
        "FETCH_SUCCESS_NO_PRICES",
    }

    for report_file in report_files:
        if not report_file.exists():
            continue

        with report_file.open(
            "r", newline="", encoding="utf-8"
        ) as file:
            for row in csv.DictReader(file):
                if row.get("status") not in successful_statuses:
                    continue

                try:
                    completed.add((
                        int(row["market_id"]),
                        row["commodity"].upper(),
                    ))
                except (ValueError, TypeError, KeyError):
                    continue

    return completed


def write_result(report_file, result):
    """Append one task result immediately for interruption recovery."""

    write_header = not report_file.exists()

    with report_file.open(
        "a", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)

        if write_header:
            writer.writeheader()

        writer.writerow(result)


def main():
    parser = argparse.ArgumentParser(
        description="Controlled Maharashtra AGMARKNET collection scheduler."
    )

    selection = parser.add_mutually_exclusive_group(required=True)

    selection.add_argument(
        "--market-ids",
        nargs="+",
        type=int,
        help="Explicit market IDs to collect."
    )

    selection.add_argument(
        "--limit",
        type=int,
        help="Collect the first N markets from the inventory."
    )

    selection.add_argument(
        "--all-markets",
        action="store_true",
        help="Explicitly select all markets. Use cautiously."
    )

    parser.add_argument(
        "--commodities",
        nargs="+",
        choices=["WHEAT", "MAIZE"],
        default=["WHEAT", "MAIZE"],
    )

    parser.add_argument(
        "--delay-seconds",
        type=float,
        default=5.0,
    )

    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip tasks already successful in today's report."
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Display selected tasks without making API requests."
    )

    args = parser.parse_args()

    if args.delay_seconds < 0:
        parser.error("--delay-seconds cannot be negative.")

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1.")

    markets = load_markets()

    if args.market_ids is not None:
        inventory = dict(markets)
        missing = [
            market_id
            for market_id in args.market_ids
            if market_id not in inventory
        ]

        if missing:
            parser.error(
                f"Market IDs not found in inventory: {missing}"
            )

        selected = [
            (market_id, inventory[market_id])
            for market_id in dict.fromkeys(args.market_ids)
        ]

    elif args.limit is not None:
        selected = markets[:args.limit]

    else:
        selected = markets

    commodities = list(dict.fromkeys(args.commodities))

    tasks = [
        (market_id, market_name, commodity)
        for market_id, market_name in selected
        for commodity in commodities
    ]

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    
    today = datetime.now().astimezone().date().isoformat()

    # Preserve the original report and use a new detailed report.
    legacy_report_file = REPORT_DIR / f"collection_{today}.csv"
    report_file = REPORT_DIR / f"collection_{today}_detailed.csv"

    completed = (
        read_completed(report_file, legacy_report_file)
        if args.resume
        else set()
    )
    
    if args.resume:
        tasks = [
            task for task in tasks
            if (task[0], task[2]) not in completed
        ]

    print(f"Markets selected: {len(selected)}")
    print(f"Commodities selected: {commodities}")
    print(f"Tasks remaining: {len(tasks)}")
    print(f"Delay between requests: {args.delay_seconds} seconds")
    print(f"Run report: {report_file}")

    if args.dry_run:
        print("\nDRY RUN — no API requests will be made.")

        for market_id, market_name, commodity in tasks:
            print(
                f"{market_id} | {market_name} | {commodity}"
            )

        return

    if not tasks:
        print("No tasks remaining.")
        return

    successful = 0
    failed = 0

    for index, (market_id, market_name, commodity) in enumerate(tasks):

        started_at = datetime.now().astimezone().isoformat(
            timespec="seconds"
        )

        print(
            f"\n[{index + 1}/{len(tasks)}] "
            f"{market_name} | {commodity} | ID {market_id}"
        )

        
        result = {
            "started_at": started_at,
            "finished_at": "",
            "market_id": market_id,
            "market_name": market_name,
            "commodity": commodity,
            "status": "",
            "new_rows": 0,
            "usable_prices": 0,
            "error": "",
        }

        try:
            stats = extract_live.collect_market(
                market_id,
                market_name,
                [commodity],
                return_details=True,
            )

            result["new_rows"] = stats["new_rows"]
            result["usable_prices"] = stats["usable_prices"]

            if stats["usable_prices"] > 0:
                result["status"] = "FETCH_SUCCESS_WITH_PRICES"
            else:
                result["status"] = "FETCH_SUCCESS_NO_PRICES"

            successful += 1

        except Exception as exc:
            result["status"] = "FETCH_FAILED"
            result["error"] = str(exc)
            failed += 1

            log.exception(
                "Collection failed: market %s, commodity %s",
                market_id,
                commodity,
            )


        result["finished_at"] = (
            datetime.now().astimezone().isoformat(
                timespec="seconds"
            )
        )

        write_result(report_file, result)

        print(
            f"Status: {result['status']} | "
            f"New rows: {result['new_rows']} | "
            f"Usable prices: {result['usable_prices']}"
        )

        if result["error"]:
            print(f"Error: {result['error']}")

        if index < len(tasks) - 1:
            time.sleep(args.delay_seconds)

    print("\nCOLLECTION SUMMARY")
    print(f"Successful tasks: {successful}")
    print(f"Failed tasks: {failed}")
    print(f"Report: {report_file}")


if __name__ == "__main__":
    main()
