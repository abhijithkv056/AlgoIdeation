"""CLI to import ~5 years of 1-min NSE data from Hugging Face, resample to 5m, and merge."""

from __future__ import annotations

import argparse

from common.config import load_settings
from common.logger import get_logger
from data.cache import ParquetCandleCache
from data.hf_importer import HF_MINUTE_SHARDS, import_hf_minute_dataset
from data.universe import NIFTY50_INDEX_SYMBOL, load_universe_symbols


def main() -> None:
    parser = argparse.ArgumentParser(description="Import 5-year NSE 1m->5m data from Hugging Face.")
    parser.add_argument(
        "--start-shard",
        type=int,
        default=1,
        help="1-based start shard index (default 1).",
    )
    parser.add_argument(
        "--shards",
        type=int,
        default=10,
        help="End shard index (1-10, default 10 for full dataset).",
    )
    parser.add_argument(
        "--missing-only",
        action="store_true",
        help="Only backfill symbols missing 5m history or starting >= 2026.",
    )
    args = parser.parse_args()

    settings = load_settings()
    logger = get_logger("import_hf", settings.log_dir)
    cache = ParquetCandleCache(settings.data_dir)
    symbols = load_universe_symbols(settings.data_dir, universe_name=None, limit=None)
    targets = [*symbols, NIFTY50_INDEX_SYMBOL]
    if args.missing_only:
        filtered = []
        for sym in targets:
            df = cache.load(sym, "5m")
            if df is None or df.empty or df["timestamp"].min().year >= 2026:
                filtered.append(sym)
        targets = filtered

    start_idx = max(1, min(10, args.start_shard)) - 1
    end_idx = max(start_idx + 1, min(10, args.shards))
    selected_shards = HF_MINUTE_SHARDS[start_idx:end_idx]
    logger.info("Importing %d HF shards for %d symbols...", len(selected_shards), len(targets))
    count = import_hf_minute_dataset(targets, cache=cache, shards=selected_shards, logger=logger)
    logger.info("Import complete! %d symbols updated in %s", count, settings.data_dir / "candles" / "5m")


if __name__ == "__main__":
    main()
