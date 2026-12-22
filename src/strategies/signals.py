"""Dual-side (Long & Short) intraday signal generation: ORB+VWAP & VWAP Pullback."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import pandas as pd

from strategies.indicators import (
    compute_opening_range,
    is_bearish_confirmation,
    is_bullish_confirmation,
)


@dataclass(frozen=True)
class TradeSignal:
    """Actionable intraday trade setup produced by shared strategy logic."""

    symbol: str
    direction: str  # "LONG" | "SHORT"
    strategy: str  # "ORB_VWAP" | "VWAP_PULLBACK"
    timestamp: datetime
    entry_price: float
    stop_loss: float
    target_price: float
    orb_range_pct: float = 0.0
    vwap_dist_pct: float = 0.0
    breakout_vol_ratio: float = 1.0


def check_nifty_regime(nifty_day_df: pd.DataFrame | None, current_time: datetime, direction: str) -> bool:
    """Align trade direction with Nifty 50 vs its VWAP. Returns True if Nifty data unavailable."""
    if nifty_day_df is None or nifty_day_df.empty:
        return True
    ts = pd.to_datetime(nifty_day_df["timestamp"])
    sub = nifty_day_df[ts <= current_time]
    if sub.empty:
        return True
    last = sub.iloc[-1]
    if "vwap" not in sub.columns:
        return True
    if direction == "LONG":
        return float(last["close"]) >= float(last["vwap"]) * 0.9985
    return float(last["close"]) <= float(last["vwap"]) * 1.0015


def evaluate_symbol_bars(
    symbol: str,
    day_df: pd.DataFrame,
    bar_idx: int,
    allowed_side: str,
    min_rr: float = 2.0,
    min_sl_pct: float = 0.008,
    enable_vwap_pullback: bool = True,
    min_breakout_vol_ratio: float = 1.0,
    max_orb_range_pct: float = 5.0,
) -> TradeSignal | None:
    """Evaluate bar `bar_idx` (after 09:30 AM) for ORB+VWAP or VWAP Pullback setups."""
    if bar_idx < 3 or bar_idx >= len(day_df):
        return None

    orb = compute_opening_range(day_df)
    if orb is None:
        return None
    orh, orl, or_mid = orb
    orb_range_pct = ((orh - orl) / or_mid) * 100.0 if or_mid > 0 else 0.0
    if orb_range_pct > max_orb_range_pct:
        return None

    bar = day_df.iloc[bar_idx]
    prev_bar = day_df.iloc[bar_idx - 1]
    ts = pd.to_datetime(bar["timestamp"]).to_pydatetime()
    close_p = float(bar["close"])
    vwap = float(bar["vwap"])
    vwap_dist_pct = ((close_p - vwap) / vwap) * 100.0 if vwap > 0 else 0.0

    prior_vol_mean = float(day_df.iloc[:bar_idx]["volume"].mean())
    bar_vol = float(bar["volume"])
    vol_ratio = (bar_vol / prior_vol_mean) if prior_vol_mean > 0 else 1.0

    # --- Strategy 1: 15-min ORB + VWAP Filter ---
    if allowed_side == "LONG":
        # Fresh breakout above ORH while strictly above VWAP with volume confirmation
        if close_p > orh and float(prev_bar["close"]) <= orh and close_p > vwap and vol_ratio >= min_breakout_vol_ratio:
            sl = min(max(or_mid, vwap * 0.998), close_p * (1.0 - min_sl_pct))
            if sl < close_p:
                risk = close_p - sl
                return TradeSignal(
                    symbol=symbol,
                    direction="LONG",
                    strategy="ORB_VWAP",
                    timestamp=ts,
                    entry_price=close_p,
                    stop_loss=round(sl, 2),
                    target_price=round(close_p + risk * min_rr, 2),
                    orb_range_pct=round(orb_range_pct, 2),
                    vwap_dist_pct=round(vwap_dist_pct, 2),
                    breakout_vol_ratio=round(vol_ratio, 2),
                )

        # --- Strategy 2: VWAP Pullback Continuation (Long) ---
        if enable_vwap_pullback:
            prior_bars = day_df.iloc[:bar_idx]
            broke_orh = bool((prior_bars["close"] > orh).any())
            near_vwap = float(bar["low"]) <= vwap * 1.002 and close_p > vwap
            if broke_orh and near_vwap and is_bullish_confirmation(bar, prev_bar):
                sl = min(min(float(bar["low"]), vwap) * 0.9985, close_p * (1.0 - min_sl_pct))
                if sl < close_p:
                    risk = close_p - sl
                    return TradeSignal(
                        symbol=symbol,
                        direction="LONG",
                        strategy="VWAP_PULLBACK",
                        timestamp=ts,
                        entry_price=close_p,
                        stop_loss=round(sl, 2),
                        target_price=round(close_p + risk * max(min_rr, 2.5), 2),
                        orb_range_pct=round(orb_range_pct, 2),
                        vwap_dist_pct=round(vwap_dist_pct, 2),
                        breakout_vol_ratio=round(vol_ratio, 2),
                    )

    elif allowed_side == "SHORT":
        # Fresh breakdown below ORL while strictly below VWAP with volume confirmation
        if close_p < orl and float(prev_bar["close"]) >= orl and close_p < vwap and vol_ratio >= min_breakout_vol_ratio:
            sl = max(min(or_mid, vwap * 1.002), close_p * (1.0 + min_sl_pct))
            if sl > close_p:
                risk = sl - close_p
                return TradeSignal(
                    symbol=symbol,
                    direction="SHORT",
                    strategy="ORB_VWAP",
                    timestamp=ts,
                    entry_price=close_p,
                    stop_loss=round(sl, 2),
                    target_price=round(close_p - risk * min_rr, 2),
                    orb_range_pct=round(orb_range_pct, 2),
                    vwap_dist_pct=round(vwap_dist_pct, 2),
                    breakout_vol_ratio=round(vol_ratio, 2),
                )

        # --- Strategy 2: VWAP Pullback Continuation (Short) ---
        if enable_vwap_pullback:
            prior_bars = day_df.iloc[:bar_idx]
            broke_orl = bool((prior_bars["close"] < orl).any())
            near_vwap = float(bar["high"]) >= vwap * 0.998 and close_p < vwap
            if broke_orl and near_vwap and is_bearish_confirmation(bar, prev_bar):
                sl = max(max(float(bar["high"]), vwap) * 1.0015, close_p * (1.0 + min_sl_pct))
                if sl > close_p:
                    risk = sl - close_p
                    return TradeSignal(
                        symbol=symbol,
                        direction="SHORT",
                        strategy="VWAP_PULLBACK",
                        timestamp=ts,
                        entry_price=close_p,
                        stop_loss=round(sl, 2),
                        target_price=round(close_p - risk * max(min_rr, 2.5), 2),
                        orb_range_pct=round(orb_range_pct, 2),
                        vwap_dist_pct=round(vwap_dist_pct, 2),
                        breakout_vol_ratio=round(vol_ratio, 2),
                    )

    return None
