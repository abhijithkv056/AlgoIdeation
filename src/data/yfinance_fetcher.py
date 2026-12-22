"""Yahoo Finance (yfinance) 5-minute NSE historical downloader (last 60 days, zero auth)."""

from __future__ import annotations

import logging
import time

import pandas as pd

from common.time_utils import IST
from data.cache import ParquetCandleCache
from data.universe import (
    NIFTY50_INDEX_SYMBOL,
    NIFTY500_INDEX_SYMBOL,
    NIFTY_SMALLCAP250_INDEX_SYMBOL,
)

INDEX_YAHOO_MAP: dict[str, str] = {
    NIFTY50_INDEX_SYMBOL: "^NSEI",
    NIFTY_SMALLCAP250_INDEX_SYMBOL: "NIFTYSMLCAP250.NS",
    NIFTY500_INDEX_SYMBOL: "^CRSLDX",
}


def fyers_to_yahoo_symbol(fyers_symbol: str) -> str:
    """Convert 'NSE:RELIANCE-EQ' -> 'RELIANCE.NS' and NSE index symbols to Yahoo Finance tickers."""
    if fyers_symbol in INDEX_YAHOO_MAP:
        return INDEX_YAHOO_MAP[fyers_symbol]
    clean = fyers_symbol.replace("NSE:", "").replace("-EQ", "")
    return f"{clean}.NS"


def resample_5m_to_daily(df: pd.DataFrame) -> pd.DataFrame:
    """Resample cached 5-minute IST bars into 1-day OHLCV bars."""
    if df.empty:
        return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])
    work = df.copy()
    ts = pd.to_datetime(work["timestamp"])
    if ts.dt.tz is None:
        ts = ts.dt.tz_localize(IST)
    else:
        ts = ts.dt.tz_convert(IST)
    work["_date"] = ts.dt.date
    daily = (
        work.sort_values("timestamp")
        .groupby("_date", as_index=False)
        .agg(
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            volume=("volume", "sum"),
        )
    )
    daily["timestamp"] = pd.to_datetime(daily["_date"]).dt.tz_localize(IST)
    daily = daily[["timestamp", "open", "high", "low", "close", "volume"]].copy()
    for col in ("open", "high", "low", "close"):
        daily[col] = daily[col].astype(float).round(2)
    daily["volume"] = daily["volume"].fillna(0).astype(int)
    return daily


class YFinanceFetcher:
    """Download NSE intraday (up to 60d 5m) or multi-year daily (5y/10y 1d) candles via Yahoo Finance."""

    def __init__(self, cache: ParquetCandleCache, logger: logging.Logger | None = None) -> None:
        self.cache = cache
        self.logger = logger or logging.getLogger(__name__)

    def fetch_symbol(
        self,
        fyers_symbol: str,
        period: str = "60d",
        interval: str = "5m",
        auto_adjust: bool | None = None,
    ) -> pd.DataFrame:
        import yfinance as yf

        yf_sym = fyers_to_yahoo_symbol(fyers_symbol)
        adjust = (interval == "1d") if auto_adjust is None else auto_adjust
        df = yf.download(yf_sym, period=period, interval=interval, progress=False, auto_adjust=adjust)
        if df is None or df.empty:
            self.logger.warning("No yfinance data returned for %s (%s)", fyers_symbol, yf_sym)
            return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])

        # Handle MultiIndex columns returned by newer yfinance versions
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [col[0] for col in df.columns]

        df = df.reset_index()
        ts_col = "Datetime" if "Datetime" in df.columns else "Date"
        ts_series = pd.to_datetime(df[ts_col])
        if ts_series.dt.tz is None:
            ts_series = ts_series.dt.tz_localize(IST)
        else:
            ts_series = ts_series.dt.tz_convert(IST)

        out = pd.DataFrame(
            {
                "timestamp": ts_series,
                "open": df["Open"].astype(float).round(2),
                "high": df["High"].astype(float).round(2),
                "low": df["Low"].astype(float).round(2),
                "close": df["Close"].astype(float).round(2),
                "volume": df["Volume"].fillna(0).astype(int),
            }
        )
        out = out.dropna(subset=["open", "high", "low", "close"]).reset_index(drop=True)
        if not out.empty:
            existing = self.cache.load(fyers_symbol, interval)
            if existing is not None and not existing.empty:
                merged = pd.concat([existing, out], ignore_index=True)
                merged["timestamp"] = pd.to_datetime(merged["timestamp"], utc=True).dt.tz_convert(IST)
                out = (
                    merged.drop_duplicates(subset=["timestamp"], keep="last")
                    .sort_values("timestamp")
                    .reset_index(drop=True)
                )
            self.cache.save(fyers_symbol, interval, out)
        return out

    def fetch_many(
        self,
        fyers_symbols: list[str],
        period: str = "60d",
        interval: str = "5m",
        sleep_sec: float = 0.15,
        skip_existing: bool = True,
        auto_adjust: bool | None = None,
    ) -> dict[str, pd.DataFrame]:
        results: dict[str, pd.DataFrame] = {}
        total = len(fyers_symbols)
        for idx, sym in enumerate(fyers_symbols, start=1):
            if skip_existing:
                cached = self.cache.load(sym, interval)
                if cached is not None and not cached.empty:
                    results[sym] = cached
                    continue
            try:
                df = self.fetch_symbol(sym, period=period, interval=interval, auto_adjust=auto_adjust)
                if not df.empty:
                    results[sym] = df
            except Exception as exc:
                self.logger.warning("Failed yfinance download for %s: %s", sym, exc)
            if idx % 25 == 0 or idx == total:
                self.logger.info("Progress: %d/%d symbols processed (%d cached).", idx, total, len(results))
            if sleep_sec > 0:
                time.sleep(sleep_sec)
        return results
