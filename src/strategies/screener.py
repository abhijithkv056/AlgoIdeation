"""Scheduled 09:30 AM IST NSE 500 screener producing Long & Short shortlists."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, time

import pandas as pd


@dataclass(frozen=True)
class ScreenerCandidate:
    """Shortlisted stock with opening metrics."""

    symbol: str
    side: str  # "LONG" | "SHORT"
    rvol: float
    gap_pct: float
    orb_volume: float
    last_close: float
    vwap: float


def run_opening_screener(
    candles_by_symbol: dict[str, pd.DataFrame],
    trade_date: date,
    mis_eligible: set[str] | None = None,
    min_rvol: float = 1.5,
    max_gap_pct: float = 4.5,
    max_per_side: int = 12,
    lookback_days: int = 20,
) -> tuple[list[ScreenerCandidate], list[ScreenerCandidate]]:
    """Rank NSE 500 candidates at 09:30 AM IST into (long_list, short_list)."""
    longs: list[ScreenerCandidate] = []
    shorts: list[ScreenerCandidate] = []

    for symbol, df in candles_by_symbol.items():
        if df.empty:
            continue
        if "_date" in df.columns and "_time" in df.columns:
            df_dates = df["_date"]
            df_times = df["_time"]
        else:
            ts = pd.to_datetime(df["timestamp"])
            df_dates = ts.dt.date
            df_times = ts.dt.time

        today_orb = df[(df_dates == trade_date) & (df_times < time(9, 30))]
        if today_orb.empty:
            continue

        # Previous day's close for gap % calculation
        prev_days = df[df_dates < trade_date]
        if prev_days.empty:
            continue
        prev_close = float(prev_days.iloc[-1]["close"])
        if prev_close <= 0:
            continue

        open_price = float(today_orb.iloc[0]["open"])
        last_close = float(today_orb.iloc[-1]["close"])
        gap_pct = ((open_price - prev_close) / prev_close) * 100.0
        if abs(gap_pct) > max_gap_pct:
            continue

        # Compute RVOL against trailing `lookback_days` opening 15-min volumes
        orb_vol = float(today_orb["volume"].sum())
        prev_times = prev_days["_time"] if "_time" in prev_days.columns else pd.to_datetime(prev_days["timestamp"]).dt.time
        prev_dates = prev_days["_date"] if "_date" in prev_days.columns else pd.to_datetime(prev_days["timestamp"]).dt.date
        hist_orb = prev_days[prev_times < time(9, 30)]
        if not hist_orb.empty:
            hist_daily_orb_vol = (
                hist_orb.groupby(prev_dates.loc[hist_orb.index])["volume"]
                .sum()
                .tail(lookback_days)
            )
            avg_orb_vol = float(hist_daily_orb_vol.mean()) if not hist_daily_orb_vol.empty else orb_vol
        else:
            avg_orb_vol = orb_vol

        rvol = orb_vol / avg_orb_vol if avg_orb_vol > 0 else 0.0
        if rvol < min_rvol:
            continue

        vwap = float(today_orb["vwap"].iloc[-1]) if "vwap" in today_orb.columns else last_close

        # Classify bias
        if last_close > vwap and last_close >= open_price:
            longs.append(ScreenerCandidate(symbol, "LONG", rvol, gap_pct, orb_vol, last_close, vwap))
        elif last_close < vwap and last_close <= open_price:
            if mis_eligible is None or symbol in mis_eligible:
                shorts.append(ScreenerCandidate(symbol, "SHORT", rvol, gap_pct, orb_vol, last_close, vwap))

    longs.sort(key=lambda c: c.rvol, reverse=True)
    shorts.sort(key=lambda c: c.rvol, reverse=True)
    return longs[:max_per_side], shorts[:max_per_side]
