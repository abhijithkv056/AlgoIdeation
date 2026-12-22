"""CLI to download NSE Bhavcopy archives (2007-2026), ingest delisted equities, and build PIT snapshots."""

from __future__ import annotations

import argparse
from datetime import date

from common.config import load_settings
from common.logger import get_logger
from data.nse_bhavcopy_fetcher import build_pit_cache_from_bhavcopy, fetch_bhavcopy_range
from data.pit_universe import build_pit_snapshots, load_pit_daily_candles, save_pit_snapshots


def main() -> None:
    parser = argparse.ArgumentParser(description="Backfill survivorship-free NSE Bhavcopy 1D history & build PIT snapshots.")
    parser.add_argument("--start-date", default="2007-09-17", help="Start YYYY-MM-DD (default 2007-09-17).")
    parser.add_argument("--end-date", default="2026-12-11", help="End YYYY-MM-DD (default 2026-12-11).")
    parser.add_argument("--sleep", type=float, default=0.6, help="Delay between NSE archive HTTP requests (sec).")
    parser.add_argument("--snapshots-only", action="store_true", help="Skip HTTP fetch; rebuild PIT snapshots from cached candles.")
    args = parser.parse_args()

    settings = load_settings()
    logger = get_logger("bhavcopy_pit", settings.log_dir)

    if args.snapshots_only:
        candles = load_pit_daily_candles(settings.data_dir)
        snaps = build_pit_snapshots(candles)
        path = save_pit_snapshots(settings.data_dir, snaps)
        print(f"Rebuilt PIT snapshots ({len(snaps)} rows) -> {path}")
        return

    sd = date.fromisoformat(args.start_date)
    ed = date.fromisoformat(args.end_date)
    fetch_stats = fetch_bhavcopy_range(settings.data_dir, start_date=sd, end_date=ed, sleep_sec=args.sleep, logger=logger)
    print("Fetch stats:", fetch_stats)
    build_stats = build_pit_cache_from_bhavcopy(settings.data_dir, logger=logger)
    print("PIT build stats:", build_stats)


if __name__ == "__main__":
    main()
