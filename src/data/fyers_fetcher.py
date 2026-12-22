"""FYERS API v3 historical candle downloader with rate-limit chunking."""

from __future__ import annotations

import logging
import time
from datetime import date, timedelta

import pandas as pd

from common.time_utils import IST
from data.cache import ParquetCandleCache


class FyersHistoricalFetcher:
    """Download 1-min / 5-min / daily OHLCV candles via fyers-apiv3 and cache to Parquet."""

    def __init__(self, fyers_client: object, cache: ParquetCandleCache, logger: logging.Logger | None = None) -> None:
        self.client = fyers_client
        self.cache = cache
        self.logger = logger or logging.getLogger(__name__)

    def fetch_candles(
        self,
        symbol: str,
        resolution: str,
        start_date: date,
        end_date: date,
        chunk_days: int = 90,
        sleep_sec: float = 0.25,
    ) -> pd.DataFrame:
        """Fetch historical candles in chunks (FYERS caps intraday range per request)."""
        frames: list[pd.DataFrame] = []
        cursor = start_date

        while cursor <= end_date:
            chunk_end = min(cursor + timedelta(days=chunk_days - 1), end_date)
            payload = {
                "symbol": symbol,
                "resolution": resolution,
                "date_format": "1",
                "range_from": cursor.strftime("%Y-%m-%d"),
                "range_to": chunk_end.strftime("%Y-%m-%d"),
                "cont_flag": "1",
            }
            resp = self.client.history(data=payload)
            if resp.get("s") == "ok" and resp.get("candles"):
                df = pd.DataFrame(
                    resp["candles"],
                    columns=["epoch", "open", "high", "low", "close", "volume"],
                )
                df["timestamp"] = pd.to_datetime(df["epoch"], unit="s", utc=True).dt.tz_convert(IST)
                df = df[["timestamp", "open", "high", "low", "close", "volume"]]
                frames.append(df)
            else:
                self.logger.warning("Empty/error history response for %s (%s..%s): %s", symbol, cursor, chunk_end, resp)

            cursor = chunk_end + timedelta(days=1)
            if sleep_sec > 0:
                time.sleep(sleep_sec)

        if not frames:
            return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])

        combined = pd.concat(frames, ignore_index=True)
        combined = combined.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
        self.cache.save(symbol, f"{resolution}m" if resolution.isdigit() else resolution, combined)
        return combined
