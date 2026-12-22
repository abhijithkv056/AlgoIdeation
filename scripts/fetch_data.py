"""CLI to fetch historical candles via FYERS or generate synthetic local data."""

from __future__ import annotations

import argparse
from datetime import date, timedelta

from common.config import load_settings
from common.logger import get_logger
from data.cache import ParquetCandleCache
from data.fyers_fetcher import FyersHistoricalFetcher
from data.sample_generator import generate_synthetic_intraday
from data.universe import ALL_INDEX_SYMBOLS, NIFTY50_INDEX_SYMBOL, download_nse500_csv, load_nse500_universe
from data.yfinance_fetcher import YFinanceFetcher
from live.auth import authenticate_fyers


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch NSE 500 historical data or generate sample data.")
    parser.add_argument("--source", choices=["fyers", "yfinance", "sample"], default="yfinance")
    parser.add_argument("--days", type=int, default=60, help="Number of days to fetch/generate.")
    parser.add_argument("--period", default=None, help="Optional yfinance period override (e.g. 5y, 10y, 60d).")
    parser.add_argument("--resolution", default="5", help="Candle resolution (e.g. 1, 5, 1d).")
    parser.add_argument("--refresh-universe", action="store_true", help="Download latest Nifty 500 CSV first.")
    parser.add_argument("--no-skip", action="store_true", help="Re-download even if already cached.")
    args = parser.parse_args()

    settings = load_settings()
    logger = get_logger("fetch_data", settings.log_dir)
    cache = ParquetCandleCache(settings.data_dir)
    nse500_csv = settings.data_dir / "nse500.csv"
    if args.refresh_universe or not nse500_csv.exists():
        logger.info("Downloading official Nifty 500 constituent list to %s...", nse500_csv)
        download_nse500_csv(nse500_csv)
    symbols = load_nse500_universe(nse500_csv)

    if args.source == "sample":
        logger.info("Generating %d days of synthetic 5-min data for %d symbols...", args.days, len(symbols))
        generate_synthetic_intraday(symbols=symbols, num_days=args.days, cache=cache)
        logger.info("Sample data saved to %s", settings.data_dir / "candles" / "5m")
        return

    if args.source == "yfinance":
        interval = f"{args.resolution}m" if args.resolution.isdigit() else args.resolution
        if args.period:
            period = args.period
        elif interval == "1d":
            period = "5y" if args.days >= 365 else f"{args.days}d"
        else:
            period = f"{min(args.days, 60)}d"
        logger.info("Fetching %s (%s) via Yahoo Finance for %d symbols + Nifty 50...", period, interval, len(symbols))
        yf_fetcher = YFinanceFetcher(cache, logger=logger)
        fetch_targets = [*symbols, *(ALL_INDEX_SYMBOLS if interval == "1d" else (NIFTY50_INDEX_SYMBOL,))]
        fetched = yf_fetcher.fetch_many(
            fetch_targets,
            period=period,
            interval=interval,
            sleep_sec=0.05 if interval == "1d" else 0.15,
            skip_existing=not args.no_skip,
        )
        logger.info("Yahoo Finance fetch complete: %d symbols cached.", len(fetched))
        return

    client = authenticate_fyers(settings, logger=logger)
    fetcher = FyersHistoricalFetcher(client, cache, logger=logger)
    end_d = date.today()
    start_d = end_d - timedelta(days=args.days)

    for sym in [*symbols, NIFTY50_INDEX_SYMBOL]:
        logger.info("Fetching %s (%sm) from %s to %s...", sym, args.resolution, start_d, end_d)
        fetcher.fetch_candles(sym, args.resolution, start_d, end_d)

    logger.info("Historical fetch complete.")


if __name__ == "__main__":
    main()
