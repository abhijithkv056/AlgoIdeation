"""Built-in plug-and-play execution strategies (each with its own structural SL)."""

from __future__ import annotations

from datetime import time
from typing import Any

import pandas as pd

from screeners.base import ParamSpec
from strategies.base import BaseStrategy, TradeSignal, register_strategy
from strategies.indicators import (
    compute_opening_range,
    is_bearish_confirmation,
    is_bullish_confirmation,
)


def _passes_optional_entry_guards(
    day_df: pd.DataFrame,
    bar_idx: int,
    orb_range_pct: float,
    vol_ratio: float,
    optional_guards: dict[str, Any] | None,
) -> bool:
    guards = optional_guards or {}
    if guards.get("max_orb_range_enabled", False):
        if orb_range_pct > float(guards.get("max_orb_range_pct", 2.5)):
            return False
    if guards.get("breakout_vol_filter_enabled", False):
        if vol_ratio < float(guards.get("min_breakout_vol_ratio", 1.2)):
            return False
    return True



def _bar_context(day_df: pd.DataFrame, bar_idx: int) -> tuple[float, float, float, float, float, float, float] | None:
    if bar_idx < 3 or bar_idx >= len(day_df):
        return None
    orb = compute_opening_range(day_df)
    if orb is None:
        return None
    orh, orl, or_mid = orb
    orb_range_pct = ((orh - orl) / or_mid) * 100.0 if or_mid > 0 else 0.0

    bar = day_df.iloc[bar_idx]
    close_p = float(bar["close"])
    vwap = float(bar["vwap"])
    vwap_dist_pct = ((close_p - vwap) / vwap) * 100.0 if vwap > 0 else 0.0

    prior_vol_mean = float(day_df.iloc[:bar_idx]["volume"].mean())
    vol_ratio = (float(bar["volume"]) / prior_vol_mean) if prior_vol_mean > 0 else 1.0
    return orh, orl, or_mid, orb_range_pct, close_p, vwap, vwap_dist_pct if False else vol_ratio


@register_strategy
class OrbVwapBreakoutStrategy(BaseStrategy):
    """15-min Opening Range Breakout aligned with VWAP and structural SL."""

    id = "orb_vwap_breakout"
    name = "15-Min ORB + VWAP Breakout"
    description = "Enters on 5-min close beyond 15-min ORH/ORL aligned with VWAP; structural OR/VWAP SL."

    @classmethod
    def param_schema(cls) -> dict[str, ParamSpec]:
        return {
            "rr_ratio": ParamSpec("Risk:Reward Target", "number", 1.5, min=1.0, max=10.0, step=0.5),
        }

    def evaluate_entry(
        self,
        symbol: str,
        day_df: pd.DataFrame,
        bar_idx: int,
        allowed_side: str,
        params: dict[str, Any],
        optional_guards: dict[str, Any] | None = None,
    ) -> TradeSignal | None:
        if bar_idx < 3 or bar_idx >= len(day_df):
            return None
        orb = compute_opening_range(day_df)
        if orb is None:
            return None
        orh, orl, or_mid = orb
        orb_range_pct = ((orh - orl) / or_mid) * 100.0 if or_mid > 0 else 0.0

        bar = day_df.iloc[bar_idx]
        prev_bar = day_df.iloc[bar_idx - 1]
        ts = pd.to_datetime(bar["timestamp"]).to_pydatetime()
        close_p = float(bar["close"])
        vwap = float(bar["vwap"])
        vwap_dist_pct = ((close_p - vwap) / vwap) * 100.0 if vwap > 0 else 0.0
        prior_vol_mean = float(day_df.iloc[:bar_idx]["volume"].mean())
        vol_ratio = (float(bar["volume"]) / prior_vol_mean) if prior_vol_mean > 0 else 1.0

        if not _passes_optional_entry_guards(day_df, bar_idx, orb_range_pct, vol_ratio, optional_guards):
            return None

        rr = float(params.get("rr_ratio", 2.0))

        if allowed_side == "LONG":
            if close_p > orh and float(prev_bar["close"]) <= orh and close_p > vwap:
                sl = max(or_mid, vwap * 0.998)
                if sl < close_p:
                    risk = close_p - sl
                    return TradeSignal(
                        symbol=symbol,
                        direction="LONG",
                        strategy=self.id,
                        timestamp=ts,
                        entry_price=close_p,
                        stop_loss=round(sl, 2),
                        target_price=round(close_p + risk * rr, 2),
                        orb_range_pct=round(orb_range_pct, 2),
                        vwap_dist_pct=round(vwap_dist_pct, 2),
                        breakout_vol_ratio=round(vol_ratio, 2),
                    )
        elif allowed_side == "SHORT":
            if close_p < orl and float(prev_bar["close"]) >= orl and close_p < vwap:
                sl = min(or_mid, vwap * 1.002)
                if sl > close_p:
                    risk = sl - close_p
                    return TradeSignal(
                        symbol=symbol,
                        direction="SHORT",
                        strategy=self.id,
                        timestamp=ts,
                        entry_price=close_p,
                        stop_loss=round(sl, 2),
                        target_price=round(close_p - risk * rr, 2),
                        orb_range_pct=round(orb_range_pct, 2),
                        vwap_dist_pct=round(vwap_dist_pct, 2),
                        breakout_vol_ratio=round(vol_ratio, 2),
                    )
        return None


@register_strategy
class VwapPullbackStrategy(BaseStrategy):
    """Waits for ORB breakout + pullback to VWAP with price-action confirmation candle."""

    id = "vwap_pullback"
    name = "VWAP Pullback Continuation"
    description = "Enters after post-ORB retest of VWAP with hammer/engulfing confirmation; tight candle SL."

    @classmethod
    def param_schema(cls) -> dict[str, ParamSpec]:
        return {
            "rr_ratio": ParamSpec("Risk:Reward Target", "number", 1.5, min=1.0, max=10.0, step=0.5),
        }

    def evaluate_entry(
        self,
        symbol: str,
        day_df: pd.DataFrame,
        bar_idx: int,
        allowed_side: str,
        params: dict[str, Any],
        optional_guards: dict[str, Any] | None = None,
    ) -> TradeSignal | None:
        if bar_idx < 3 or bar_idx >= len(day_df):
            return None
        orb = compute_opening_range(day_df)
        if orb is None:
            return None
        orh, orl, or_mid = orb
        orb_range_pct = ((orh - orl) / or_mid) * 100.0 if or_mid > 0 else 0.0

        bar = day_df.iloc[bar_idx]
        prev_bar = day_df.iloc[bar_idx - 1]
        ts = pd.to_datetime(bar["timestamp"]).to_pydatetime()
        close_p = float(bar["close"])
        vwap = float(bar["vwap"])
        vwap_dist_pct = ((close_p - vwap) / vwap) * 100.0 if vwap > 0 else 0.0
        prior_vol_mean = float(day_df.iloc[:bar_idx]["volume"].mean())
        vol_ratio = (float(bar["volume"]) / prior_vol_mean) if prior_vol_mean > 0 else 1.0

        if not _passes_optional_entry_guards(day_df, bar_idx, orb_range_pct, vol_ratio, optional_guards):
            return None

        rr = float(params.get("rr_ratio", 2.5))
        prior_bars = day_df.iloc[:bar_idx]

        if allowed_side == "LONG":
            broke_orh = bool((prior_bars["close"] > orh).any())
            near_vwap = float(bar["low"]) <= vwap * 1.002 and close_p > vwap
            if broke_orh and near_vwap and is_bullish_confirmation(bar, prev_bar):
                sl = min(float(bar["low"]), vwap) * 0.9985
                if sl < close_p:
                    risk = close_p - sl
                    return TradeSignal(
                        symbol=symbol,
                        direction="LONG",
                        strategy=self.id,
                        timestamp=ts,
                        entry_price=close_p,
                        stop_loss=round(sl, 2),
                        target_price=round(close_p + risk * rr, 2),
                        orb_range_pct=round(orb_range_pct, 2),
                        vwap_dist_pct=round(vwap_dist_pct, 2),
                        breakout_vol_ratio=round(vol_ratio, 2),
                    )
        elif allowed_side == "SHORT":
            broke_orl = bool((prior_bars["close"] < orl).any())
            near_vwap = float(bar["high"]) >= vwap * 0.998 and close_p < vwap
            if broke_orl and near_vwap and is_bearish_confirmation(bar, prev_bar):
                sl = max(float(bar["high"]), vwap) * 1.0015
                if sl > close_p:
                    risk = sl - close_p
                    return TradeSignal(
                        symbol=symbol,
                        direction="SHORT",
                        strategy=self.id,
                        timestamp=ts,
                        entry_price=close_p,
                        stop_loss=round(sl, 2),
                        target_price=round(close_p - risk * rr, 2),
                        orb_range_pct=round(orb_range_pct, 2),
                        vwap_dist_pct=round(vwap_dist_pct, 2),
                        breakout_vol_ratio=round(vol_ratio, 2),
                    )
        return None


@register_strategy
class OrbAtrBreakoutStrategy(BaseStrategy):
    """15-min ORB + VWAP breakout using volatility-scaled ATR stop-loss."""

    id = "orb_atr_breakout"
    name = "ORB + ATR Dynamic Stop"
    description = "ORB+VWAP breakout with volatility-scaled ATR stop (adapts SL to each stock's noise)."

    @classmethod
    def param_schema(cls) -> dict[str, ParamSpec]:
        return {
            "rr_ratio": ParamSpec("Risk:Reward Target", "number", 2.0, min=1.0, max=10.0, step=0.5),
            "atr_mult": ParamSpec("ATR SL Multiplier", "number", 2.0, min=0.5, max=6.0, step=0.25),
        }

    def evaluate_entry(
        self,
        symbol: str,
        day_df: pd.DataFrame,
        bar_idx: int,
        allowed_side: str,
        params: dict[str, Any],
        optional_guards: dict[str, Any] | None = None,
    ) -> TradeSignal | None:
        if bar_idx < 3 or bar_idx >= len(day_df):
            return None
        orb = compute_opening_range(day_df)
        if orb is None:
            return None
        orh, orl, or_mid = orb
        orb_range_pct = ((orh - orl) / or_mid) * 100.0 if or_mid > 0 else 0.0

        bar = day_df.iloc[bar_idx]
        prev_bar = day_df.iloc[bar_idx - 1]
        ts = pd.to_datetime(bar["timestamp"]).to_pydatetime()
        close_p = float(bar["close"])
        vwap = float(bar["vwap"])
        atr = float(bar["atr"]) if "atr" in day_df.columns else max(0.01, float(bar["high"] - bar["low"]))
        vwap_dist_pct = ((close_p - vwap) / vwap) * 100.0 if vwap > 0 else 0.0
        prior_vol_mean = float(day_df.iloc[:bar_idx]["volume"].mean())
        vol_ratio = (float(bar["volume"]) / prior_vol_mean) if prior_vol_mean > 0 else 1.0

        if not _passes_optional_entry_guards(day_df, bar_idx, orb_range_pct, vol_ratio, optional_guards):
            return None

        rr = float(params.get("rr_ratio", 2.0))
        atr_mult = float(params.get("atr_mult", 2.0))
        sl_dist = max(0.05, atr * atr_mult)

        if allowed_side == "LONG" and close_p > orh and float(prev_bar["close"]) <= orh and close_p > vwap:
            sl = close_p - sl_dist
            if sl < close_p:
                risk = close_p - sl
                return TradeSignal(
                    symbol=symbol,
                    direction="LONG",
                    strategy=self.id,
                    timestamp=ts,
                    entry_price=close_p,
                    stop_loss=round(sl, 2),
                    target_price=round(close_p + risk * rr, 2),
                    orb_range_pct=round(orb_range_pct, 2),
                    vwap_dist_pct=round(vwap_dist_pct, 2),
                    breakout_vol_ratio=round(vol_ratio, 2),
                )
        elif allowed_side == "SHORT" and close_p < orl and float(prev_bar["close"]) >= orl and close_p < vwap:
            sl = close_p + sl_dist
            if sl > close_p:
                risk = sl - close_p
                return TradeSignal(
                    symbol=symbol,
                    direction="SHORT",
                    strategy=self.id,
                    timestamp=ts,
                    entry_price=close_p,
                    stop_loss=round(sl, 2),
                    target_price=round(close_p - risk * rr, 2),
                    orb_range_pct=round(orb_range_pct, 2),
                    vwap_dist_pct=round(vwap_dist_pct, 2),
                    breakout_vol_ratio=round(vol_ratio, 2),
                )
        return None


@register_strategy
class Nr7PrevDayBreakoutStrategy(BaseStrategy):
    """NR7 breakout above Previous Day High (PDH) or below Previous Day Low (PDL) + VWAP."""

    id = "nr7_prevday_breakout"
    name = "NR7 Prev-Day High/Low Breakout"
    description = "Enters on 5-min close breaking Yesterday High/Low aligned with VWAP (best paired with nr7_compression)."

    @classmethod
    def param_schema(cls) -> dict[str, ParamSpec]:
        return {
            "rr_ratio": ParamSpec("Risk:Reward Target", "number", 2.0, min=1.0, max=10.0, step=0.5),
        }

    def evaluate_entry(
        self,
        symbol: str,
        day_df: pd.DataFrame,
        bar_idx: int,
        allowed_side: str,
        params: dict[str, Any],
        optional_guards: dict[str, Any] | None = None,
    ) -> TradeSignal | None:
        if bar_idx < 3 or bar_idx >= len(day_df) or "pdh" not in day_df.columns:
            return None
        bar = day_df.iloc[bar_idx]
        prev_bar = day_df.iloc[bar_idx - 1]
        pdh = float(bar["pdh"]) if pd.notna(bar["pdh"]) else None
        pdl = float(bar["pdl"]) if pd.notna(bar["pdl"]) else None
        if pdh is None or pdl is None:
            return None

        ts = pd.to_datetime(bar["timestamp"]).to_pydatetime()
        close_p = float(bar["close"])
        vwap = float(bar["vwap"])
        atr = float(bar["atr"]) if "atr" in day_df.columns else max(0.05, float(bar["high"] - bar["low"]))
        prior_vol_mean = float(day_df.iloc[:bar_idx]["volume"].mean())
        vol_ratio = (float(bar["volume"]) / prior_vol_mean) if prior_vol_mean > 0 else 1.0
        orb = compute_opening_range(day_df)
        orb_range_pct = (((orb[0] - orb[1]) / orb[2]) * 100.0) if orb and orb[2] > 0 else 0.0

        if not _passes_optional_entry_guards(day_df, bar_idx, orb_range_pct, vol_ratio, optional_guards):
            return None

        rr = float(params.get("rr_ratio", 2.0))
        if allowed_side == "LONG" and close_p > pdh and float(prev_bar["close"]) <= pdh and close_p > vwap:
            sl = min(vwap, pdh - atr)
            if sl < close_p:
                risk = close_p - sl
                return TradeSignal(
                    symbol=symbol,
                    direction="LONG",
                    strategy=self.id,
                    timestamp=ts,
                    entry_price=close_p,
                    stop_loss=round(sl, 2),
                    target_price=round(close_p + risk * rr, 2),
                    orb_range_pct=round(orb_range_pct, 2),
                    vwap_dist_pct=round(((close_p - vwap) / vwap) * 100.0, 2) if vwap > 0 else 0.0,
                    breakout_vol_ratio=round(vol_ratio, 2),
                )
        elif allowed_side == "SHORT" and close_p < pdl and float(prev_bar["close"]) >= pdl and close_p < vwap:
            sl = max(vwap, pdl + atr)
            if sl > close_p:
                risk = sl - close_p
                return TradeSignal(
                    symbol=symbol,
                    direction="SHORT",
                    strategy=self.id,
                    timestamp=ts,
                    entry_price=close_p,
                    stop_loss=round(sl, 2),
                    target_price=round(close_p - risk * rr, 2),
                    orb_range_pct=round(orb_range_pct, 2),
                    vwap_dist_pct=round(((close_p - vwap) / vwap) * 100.0, 2) if vwap > 0 else 0.0,
                    breakout_vol_ratio=round(vol_ratio, 2),
                )
        return None


@register_strategy
class SupertrendAdxInsideBarStrategy(BaseStrategy):
    """ADX(14) > 22 + Supertrend(10,3) + Inside Bar Breakout (coiled trend continuation)."""

    id = "supertrend_adx_inside_bar"
    name = "Supertrend + ADX + Inside Bar"
    description = "Trend continuation: enters on Inside Bar breakout aligned with Supertrend(10,3), VWAP, and ADX(14)."

    @classmethod
    def param_schema(cls) -> dict[str, ParamSpec]:
        return {
            "min_adx": ParamSpec("Min ADX(14)", "number", 22.0, min=10.0, max=45.0, step=2.0),
            "rr_ratio": ParamSpec("Risk:Reward Target", "number", 2.5, min=1.0, max=10.0, step=0.5),
        }

    def evaluate_entry(
        self,
        symbol: str,
        day_df: pd.DataFrame,
        bar_idx: int,
        allowed_side: str,
        params: dict[str, Any],
        optional_guards: dict[str, Any] | None = None,
    ) -> TradeSignal | None:
        if bar_idx < 4 or bar_idx >= len(day_df) or "adx_14" not in day_df.columns:
            return None
        bar = day_df.iloc[bar_idx]
        inside = day_df.iloc[bar_idx - 1]
        mother = day_df.iloc[bar_idx - 2]

        is_inside = float(inside["high"]) <= float(mother["high"]) and float(inside["low"]) >= float(mother["low"])
        if not is_inside:
            return None

        min_adx = float(params.get("min_adx", 22.0))
        rr = float(params.get("rr_ratio", 2.5))
        adx = float(bar["adx_14"])
        st_dir = int(bar["supertrend_dir"])
        if adx < min_adx:
            return None

        ts = pd.to_datetime(bar["timestamp"]).to_pydatetime()
        close_p = float(bar["close"])
        vwap = float(bar["vwap"])
        atr = float(bar["atr"]) if "atr" in day_df.columns else max(0.05, float(bar["high"] - bar["low"]))
        orb = compute_opening_range(day_df)
        orb_range_pct = (((orb[0] - orb[1]) / orb[2]) * 100.0) if orb and orb[2] > 0 else 0.0
        prior_vol_mean = float(day_df.iloc[:bar_idx]["volume"].mean())
        vol_ratio = (float(bar["volume"]) / prior_vol_mean) if prior_vol_mean > 0 else 1.0

        if not _passes_optional_entry_guards(day_df, bar_idx, orb_range_pct, vol_ratio, optional_guards):
            return None

        if allowed_side == "LONG" and st_dir == 1 and close_p > vwap and close_p > float(mother["high"]):
            sl = float(mother["low"]) - 0.2 * atr
            if sl < close_p:
                risk = close_p - sl
                return TradeSignal(
                    symbol=symbol,
                    direction="LONG",
                    strategy=self.id,
                    timestamp=ts,
                    entry_price=close_p,
                    stop_loss=round(sl, 2),
                    target_price=round(close_p + risk * rr, 2),
                    orb_range_pct=round(orb_range_pct, 2),
                    vwap_dist_pct=round(((close_p - vwap) / vwap) * 100.0, 2) if vwap > 0 else 0.0,
                    breakout_vol_ratio=round(vol_ratio, 2),
                )
        elif allowed_side == "SHORT" and st_dir == -1 and close_p < vwap and close_p < float(mother["low"]):
            sl = float(mother["high"]) + 0.2 * atr
            if sl > close_p:
                risk = sl - close_p
                return TradeSignal(
                    symbol=symbol,
                    direction="SHORT",
                    strategy=self.id,
                    timestamp=ts,
                    entry_price=close_p,
                    stop_loss=round(sl, 2),
                    target_price=round(close_p - risk * rr, 2),
                    orb_range_pct=round(orb_range_pct, 2),
                    vwap_dist_pct=round(((close_p - vwap) / vwap) * 100.0, 2) if vwap > 0 else 0.0,
                    breakout_vol_ratio=round(vol_ratio, 2),
                )
        return None


class SupertrendAdxTrendStrategy(BaseStrategy):
    """Enters on Supertrend(10,3) alignment + ADX(14) >= 22 + VWAP, using Supertrend SL."""

    id = "supertrend_adx_trend"
    name = "Supertrend + ADX Trend Rider"
    description = "Enters when Supertrend flips or crosses VWAP with ADX >= 22; SL placed on Supertrend band."

    @classmethod
    def param_schema(cls) -> dict[str, ParamSpec]:
        return {
            "min_adx": ParamSpec("Min ADX(14)", "number", 22.0, min=10.0, max=45.0, step=2.0),
            "rr_ratio": ParamSpec("Risk:Reward Target", "number", 3.0, min=1.0, max=10.0, step=0.5),
        }

    def evaluate_entry(
        self,
        symbol: str,
        day_df: pd.DataFrame,
        bar_idx: int,
        allowed_side: str,
        params: dict[str, Any],
        optional_guards: dict[str, Any] | None = None,
    ) -> TradeSignal | None:
        if bar_idx < 4 or bar_idx >= len(day_df) or "adx_14" not in day_df.columns:
            return None
        bar = day_df.iloc[bar_idx]
        prev_bar = day_df.iloc[bar_idx - 1]
        min_adx = float(params.get("min_adx", 22.0))
        rr = float(params.get("rr_ratio", 3.0))

        adx = float(bar["adx_14"])
        st_dir = int(bar["supertrend_dir"])
        prev_st_dir = int(prev_bar["supertrend_dir"])
        st_line = float(bar["supertrend_line"])
        if adx < min_adx:
            return None

        ts = pd.to_datetime(bar["timestamp"]).to_pydatetime()
        close_p = float(bar["close"])
        vwap = float(bar["vwap"])
        orb = compute_opening_range(day_df)
        orb_range_pct = (((orb[0] - orb[1]) / orb[2]) * 100.0) if orb and orb[2] > 0 else 0.0
        prior_vol_mean = float(day_df.iloc[:bar_idx]["volume"].mean())
        vol_ratio = (float(bar["volume"]) / prior_vol_mean) if prior_vol_mean > 0 else 1.0

        if not _passes_optional_entry_guards(day_df, bar_idx, orb_range_pct, vol_ratio, optional_guards):
            return None

        if allowed_side == "LONG" and st_dir == 1 and close_p > vwap and (prev_st_dir == -1 or float(prev_bar["close"]) <= vwap):
            sl = st_line
            if sl < close_p:
                risk = close_p - sl
                return TradeSignal(
                    symbol=symbol,
                    direction="LONG",
                    strategy=self.id,
                    timestamp=ts,
                    entry_price=close_p,
                    stop_loss=round(sl, 2),
                    target_price=round(close_p + risk * rr, 2),
                    orb_range_pct=round(orb_range_pct, 2),
                    vwap_dist_pct=round(((close_p - vwap) / vwap) * 100.0, 2) if vwap > 0 else 0.0,
                    breakout_vol_ratio=round(vol_ratio, 2),
                )
        elif allowed_side == "SHORT" and st_dir == -1 and close_p < vwap and (prev_st_dir == 1 or float(prev_bar["close"]) >= vwap):
            sl = st_line
            if sl > close_p:
                risk = sl - close_p
                return TradeSignal(
                    symbol=symbol,
                    direction="SHORT",
                    strategy=self.id,
                    timestamp=ts,
                    entry_price=close_p,
                    stop_loss=round(sl, 2),
                    target_price=round(close_p - risk * rr, 2),
                    orb_range_pct=round(orb_range_pct, 2),
                    vwap_dist_pct=round(((close_p - vwap) / vwap) * 100.0, 2) if vwap > 0 else 0.0,
                    breakout_vol_ratio=round(vol_ratio, 2),
                )
        return None


@register_strategy
class OrbRetestStrategy(BaseStrategy):
    """30-min / 60-min ORB Breakout-Retest strategy (avoids initial opening fakeouts)."""

    id = "orb_retest"
    name = "30m/60m ORB + Boundary Retest"
    description = "Waits for 30m/60m ORB breakout, pullback retest of ORH/ORL, and enters on resumption close."

    @classmethod
    def param_schema(cls) -> dict[str, ParamSpec]:
        return {
            "orb_minutes": ParamSpec("ORB Window (min)", "select", "30", options=["15", "30", "60"]),
            "rr_ratio": ParamSpec("Risk:Reward Target", "number", 2.0, min=1.0, max=10.0, step=0.5),
        }

    def evaluate_entry(
        self,
        symbol: str,
        day_df: pd.DataFrame,
        bar_idx: int,
        allowed_side: str,
        params: dict[str, Any],
        optional_guards: dict[str, Any] | None = None,
    ) -> TradeSignal | None:
        from datetime import time as dtime

        orb_mins = int(params.get("orb_minutes", 30))
        cutoff_hour = 9 + (15 + orb_mins) // 60
        cutoff_min = (15 + orb_mins) % 60
        orb_end_t = dtime(cutoff_hour, cutoff_min)

        ts_col = pd.to_datetime(day_df["timestamp"])
        orb_bars = day_df[ts_col.dt.time < orb_end_t]
        if orb_bars.empty or bar_idx <= len(orb_bars) + 1 or bar_idx >= len(day_df):
            return None

        orh = float(orb_bars["high"].max())
        orl = float(orb_bars["low"].min())
        or_mid = (orh + orl) / 2.0
        orb_range_pct = ((orh - orl) / or_mid) * 100.0 if or_mid > 0 else 0.0

        bar = day_df.iloc[bar_idx]
        prev_bar = day_df.iloc[bar_idx - 1]
        ts = pd.to_datetime(bar["timestamp"]).to_pydatetime()
        close_p = float(bar["close"])
        vwap = float(bar["vwap"])
        atr = float(bar["atr"]) if "atr" in day_df.columns else max(0.05, float(bar["high"] - bar["low"]))
        prior_vol_mean = float(day_df.iloc[:bar_idx]["volume"].mean())
        vol_ratio = (float(bar["volume"]) / prior_vol_mean) if prior_vol_mean > 0 else 1.0

        if not _passes_optional_entry_guards(day_df, bar_idx, orb_range_pct, vol_ratio, optional_guards):
            return None

        rr = float(params.get("rr_ratio", 2.0))
        post_orb = day_df.iloc[len(orb_bars) : bar_idx]

        if allowed_side == "LONG":
            broke_before = bool((post_orb["close"] > orh).any())
            retested = float(prev_bar["low"]) <= orh * 1.002 or float(bar["low"]) <= orh * 1.002
            resumed = close_p > orh and close_p > float(bar["open"]) and close_p > vwap
            if broke_before and retested and resumed:
                sl = min(float(bar["low"]), orh) - 0.3 * atr
                if sl < close_p:
                    risk = close_p - sl
                    return TradeSignal(
                        symbol=symbol,
                        direction="LONG",
                        strategy=self.id,
                        timestamp=ts,
                        entry_price=close_p,
                        stop_loss=round(sl, 2),
                        target_price=round(close_p + risk * rr, 2),
                        orb_range_pct=round(orb_range_pct, 2),
                        vwap_dist_pct=round(((close_p - vwap) / vwap) * 100.0, 2) if vwap > 0 else 0.0,
                        breakout_vol_ratio=round(vol_ratio, 2),
                    )
        elif allowed_side == "SHORT":
            broke_before = bool((post_orb["close"] < orl).any())
            retested = float(prev_bar["high"]) >= orl * 0.998 or float(bar["high"]) >= orl * 0.998
            resumed = close_p < orl and close_p < float(bar["open"]) and close_p < vwap
            if broke_before and retested and resumed:
                sl = max(float(bar["high"]), orl) + 0.3 * atr
                if sl > close_p:
                    risk = sl - close_p
                    return TradeSignal(
                        symbol=symbol,
                        direction="SHORT",
                        strategy=self.id,
                        timestamp=ts,
                        entry_price=close_p,
                        stop_loss=round(sl, 2),
                        target_price=round(close_p - risk * rr, 2),
                        orb_range_pct=round(orb_range_pct, 2),
                        vwap_dist_pct=round(((close_p - vwap) / vwap) * 100.0, 2) if vwap > 0 else 0.0,
                        breakout_vol_ratio=round(vol_ratio, 2),
                    )
        return None


@register_strategy
class VwapRsiConfluenceStrategy(BaseStrategy):
    """VWAP + EMA(9/20) + RSI(14) pullback-resumption confluence strategy."""

    id = "vwap_rsi_confluence"
    name = "VWAP + EMA + RSI(14) Confluence"
    description = "Trend pullback: enters when price aligns with VWAP & 9/20 EMA and RSI(14) hooks back across 50."

    @classmethod
    def param_schema(cls) -> dict[str, ParamSpec]:
        return {
            "rr_ratio": ParamSpec("Risk:Reward Target", "number", 2.0, min=1.0, max=10.0, step=0.5),
            "rsi_trigger": ParamSpec("RSI Hook Threshold", "number", 50.0, min=40.0, max=60.0, step=2.0),
        }

    def evaluate_entry(
        self,
        symbol: str,
        day_df: pd.DataFrame,
        bar_idx: int,
        allowed_side: str,
        params: dict[str, Any],
        optional_guards: dict[str, Any] | None = None,
    ) -> TradeSignal | None:
        if bar_idx < 4 or bar_idx >= len(day_df) or "rsi_14" not in day_df.columns:
            return None
        bar = day_df.iloc[bar_idx]
        prev_bar = day_df.iloc[bar_idx - 1]
        ts = pd.to_datetime(bar["timestamp"]).to_pydatetime()
        close_p = float(bar["close"])
        vwap = float(bar["vwap"])
        ema9 = float(bar["ema_9"])
        ema20 = float(bar["ema_20"])
        rsi = float(bar["rsi_14"])
        prev_rsi = float(prev_bar["rsi_14"])
        atr = float(bar["atr"]) if "atr" in day_df.columns else max(0.05, float(bar["high"] - bar["low"]))

        orb = compute_opening_range(day_df)
        orb_range_pct = (((orb[0] - orb[1]) / orb[2]) * 100.0) if orb and orb[2] > 0 else 0.0
        prior_vol_mean = float(day_df.iloc[:bar_idx]["volume"].mean())
        vol_ratio = (float(bar["volume"]) / prior_vol_mean) if prior_vol_mean > 0 else 1.0

        if not _passes_optional_entry_guards(day_df, bar_idx, orb_range_pct, vol_ratio, optional_guards):
            return None

        rr = float(params.get("rr_ratio", 2.0))
        rsi_trig = float(params.get("rsi_trigger", 50.0))

        if allowed_side == "LONG":
            trend_ok = close_p > vwap and ema9 > ema20
            rsi_hook = prev_rsi <= rsi_trig and rsi > rsi_trig
            if trend_ok and rsi_hook:
                sl = min(float(bar["swing_low"]), ema20) - 0.3 * atr
                if sl < close_p:
                    risk = close_p - sl
                    return TradeSignal(
                        symbol=symbol,
                        direction="LONG",
                        strategy=self.id,
                        timestamp=ts,
                        entry_price=close_p,
                        stop_loss=round(sl, 2),
                        target_price=round(close_p + risk * rr, 2),
                        orb_range_pct=round(orb_range_pct, 2),
                        vwap_dist_pct=round(((close_p - vwap) / vwap) * 100.0, 2) if vwap > 0 else 0.0,
                        breakout_vol_ratio=round(vol_ratio, 2),
                    )
        elif allowed_side == "SHORT":
            trend_ok = close_p < vwap and ema9 < ema20
            rsi_hook = prev_rsi >= (100.0 - rsi_trig) and rsi < (100.0 - rsi_trig)
            if trend_ok and rsi_hook:
                sl = max(float(bar["swing_high"]), ema20) + 0.3 * atr
                if sl > close_p:
                    risk = sl - close_p
                    return TradeSignal(
                        symbol=symbol,
                        direction="SHORT",
                        strategy=self.id,
                        timestamp=ts,
                        entry_price=close_p,
                        stop_loss=round(sl, 2),
                        target_price=round(close_p - risk * rr, 2),
                        orb_range_pct=round(orb_range_pct, 2),
                        vwap_dist_pct=round(((close_p - vwap) / vwap) * 100.0, 2) if vwap > 0 else 0.0,
                        breakout_vol_ratio=round(vol_ratio, 2),
                    )
        return None


class BollingerRsiReversionStrategy(BaseStrategy):
    """Bollinger Band(20,2) + RSI(14) Mean Reversion with hard outer-band stop-loss."""

    id = "bb_rsi_reversion"
    name = "Bollinger + RSI Mean Reversion"
    description = "Fades outer Bollinger Band + extreme RSI(30/70) snap-backs with strict hard SL outside the band."

    @classmethod
    def param_schema(cls) -> dict[str, ParamSpec]:
        return {
            "rsi_low": ParamSpec("Oversold RSI (<)", "number", 32.0, min=15.0, max=45.0, step=2.0),
            "rsi_high": ParamSpec("Overbought RSI (>)", "number", 68.0, min=55.0, max=85.0, step=2.0),
            "rr_ratio": ParamSpec("Risk:Reward Target", "number", 1.5, min=1.0, max=5.0, step=0.25),
        }

    def evaluate_entry(
        self,
        symbol: str,
        day_df: pd.DataFrame,
        bar_idx: int,
        allowed_side: str,
        params: dict[str, Any],
        optional_guards: dict[str, Any] | None = None,
    ) -> TradeSignal | None:
        if bar_idx < 5 or bar_idx >= len(day_df) or "bb_lower" not in day_df.columns:
            return None
        bar = day_df.iloc[bar_idx]
        prev_bar = day_df.iloc[bar_idx - 1]
        ts = pd.to_datetime(bar["timestamp"]).to_pydatetime()
        close_p = float(bar["close"])
        vwap = float(bar["vwap"])
        atr = float(bar["atr"]) if "atr" in day_df.columns else max(0.05, float(bar["high"] - bar["low"]))

        rsi_low = float(params.get("rsi_low", 32.0))
        rsi_high = float(params.get("rsi_high", 68.0))
        rr = float(params.get("rr_ratio", 1.5))

        orb = compute_opening_range(day_df)
        orb_range_pct = (((orb[0] - orb[1]) / orb[2]) * 100.0) if orb and orb[2] > 0 else 0.0
        prior_vol_mean = float(day_df.iloc[:bar_idx]["volume"].mean())
        vol_ratio = (float(bar["volume"]) / prior_vol_mean) if prior_vol_mean > 0 else 1.0

        if not _passes_optional_entry_guards(day_df, bar_idx, orb_range_pct, vol_ratio, optional_guards):
            return None

        if allowed_side == "LONG":
            pierced = float(prev_bar["low"]) <= float(prev_bar["bb_lower"]) and float(prev_bar["rsi_14"]) <= rsi_low
            reversing = close_p > float(bar["open"]) and close_p > float(prev_bar["close"])
            if pierced and reversing:
                sl = min(float(prev_bar["low"]), float(bar["low"])) - 0.4 * atr
                if sl < close_p:
                    risk = close_p - sl
                    return TradeSignal(
                        symbol=symbol,
                        direction="LONG",
                        strategy=self.id,
                        timestamp=ts,
                        entry_price=close_p,
                        stop_loss=round(sl, 2),
                        target_price=round(close_p + risk * rr, 2),
                        orb_range_pct=round(orb_range_pct, 2),
                        vwap_dist_pct=round(((close_p - vwap) / vwap) * 100.0, 2) if vwap > 0 else 0.0,
                        breakout_vol_ratio=round(vol_ratio, 2),
                    )
        elif allowed_side == "SHORT":
            pierced = float(prev_bar["high"]) >= float(prev_bar["bb_upper"]) and float(prev_bar["rsi_14"]) >= rsi_high
            reversing = close_p < float(bar["open"]) and close_p < float(prev_bar["close"])
            if pierced and reversing:
                sl = max(float(prev_bar["high"]), float(bar["high"])) + 0.4 * atr
                if sl > close_p:
                    risk = sl - close_p
                    return TradeSignal(
                        symbol=symbol,
                        direction="SHORT",
                        strategy=self.id,
                        timestamp=ts,
                        entry_price=close_p,
                        stop_loss=round(sl, 2),
                        target_price=round(close_p - risk * rr, 2),
                        orb_range_pct=round(orb_range_pct, 2),
                        vwap_dist_pct=round(((close_p - vwap) / vwap) * 100.0, 2) if vwap > 0 else 0.0,
                        breakout_vol_ratio=round(vol_ratio, 2),
                    )
        return None


def _passes_intraday_nifty_mode(bar: pd.Series, nifty_mode: str) -> bool:
    """Evaluate intraday Nifty 50 condition for Long entries."""
    if nifty_mode == "off":
        return True
    nc = bar.get("nifty_close")
    nv = bar.get("nifty_vwap")
    if nc is None or nv is None or pd.isna(nc) or pd.isna(nv):
        return True
    close_n = float(nc)
    vwap_n = float(nv)
    if nifty_mode == "gt_vwap":
        return close_n >= vwap_n * 0.9985
    if nifty_mode == "green_open":
        no = bar.get("nifty_day_open")
        return True if (no is None or pd.isna(no)) else close_n > float(no)
    if nifty_mode == "gt_prev_close":
        npc = bar.get("nifty_prev_close")
        return True if (npc is None or pd.isna(npc)) else close_n > float(npc)
    if nifty_mode == "bull_vwap_ema50":
        ne50 = bar.get("nifty_ema_50")
        ema_ok = True if (ne50 is None or pd.isna(ne50)) else close_n > float(ne50)
        return close_n > vwap_n and ema_ok
    return True


def _parse_hhmm_int(val: Any, fallback: time) -> time:
    try:
        iv = int(val)
        hh, mm = divmod(iv, 100)
        if 0 <= hh <= 23 and 0 <= mm <= 59:
            return time(hh, mm)
    except (TypeError, ValueError):
        pass
    return fallback


@register_strategy
class BaseOverBaseVwapBreakoutStrategy(BaseStrategy):
    """Long-only Base-over-Base VWAP + 50 EMA demand breakout targeting >= 1:3 RR."""

    id = "base_over_base_vwap"
    name = "Base over Base VWAP Breakout (1:3 RR)"
    description = (
        "Enters Long on volume-backed reclaim/breakout after morning spike and Base-2 consolidation "
        "near converged VWAP + 50 EMA; structural base SL targeting >= 1:3 RR."
    )

    @classmethod
    def param_schema(cls) -> dict[str, ParamSpec]:
        return {
            "rr_ratio": ParamSpec("Risk:Reward Target", "number", 3.0, min=1.5, max=10.0, step=0.5),
            "entry_mode": ParamSpec(
                "Entry Trigger Mode",
                "select",
                "vwap_ema50_squeeze",
                options=["vwap_ema50_squeeze", "tight_base_break", "two_dip_reclaim", "dip_reclaim"],
            ),
            "nifty_mode": ParamSpec(
                "Nifty Intraday Condition",
                "select",
                "bull_vwap_ema50",
                options=["bull_vwap_ema50", "green_open", "gt_prev_close", "gt_vwap", "off"],
            ),
            "min_vol_surge": ParamSpec("Min Breakout Vol Surge (x)", "number", 1.25, min=0.8, max=5.0, step=0.1),
            "max_vwap_ema50_spread_pct": ParamSpec("Max VWAP-50EMA Spread % (0=Off)", "number", 0.7, min=0.0, max=3.0, step=0.1),
            "min_sl_pct": ParamSpec("Min Structural SL %", "number", 0.5, min=0.2, max=1.5, step=0.1),
            "max_sl_pct": ParamSpec("Max Structural SL %", "number", 1.4, min=0.5, max=3.0, step=0.1),
            "entry_start_hhmm": ParamSpec("Entry Start (HHMM)", "integer", 1115, min=930, max=1400, step=15),
            "entry_end_hhmm": ParamSpec("Entry Cutoff (HHMM)", "integer", 1400, min=1130, max=1500, step=15),
        }

    def evaluate_entry(
        self,
        symbol: str,
        day_df: pd.DataFrame,
        bar_idx: int,
        allowed_side: str,
        params: dict[str, Any],
        optional_guards: dict[str, Any] | None = None,
    ) -> TradeSignal | None:
        if allowed_side != "LONG" or bar_idx < 18 or bar_idx >= len(day_df):
            return None

        bar = day_df.iloc[bar_idx]
        prev_bar = day_df.iloc[bar_idx - 1]
        ts = pd.to_datetime(bar["timestamp"]).to_pydatetime()
        bar_t = bar["_time"] if "_time" in day_df.columns else ts.time()

        start_t = _parse_hhmm_int(params.get("entry_start_hhmm", 1115), time(11, 15))
        end_t = _parse_hhmm_int(params.get("entry_end_hhmm", 1400), time(14, 0))
        if bar_t < start_t or bar_t > end_t:
            return None

        nifty_mode = str(params.get("nifty_mode", "bull_vwap_ema50"))
        if not _passes_intraday_nifty_mode(bar, nifty_mode):
            return None

        close_p = float(bar["close"])
        open_p = float(bar["open"])
        low_p = float(bar["low"])
        high_p = float(bar["high"])
        vwap = float(bar["vwap"]) if "vwap" in day_df.columns else close_p
        ema50 = float(bar["ema_50"]) if "ema_50" in day_df.columns else vwap

        # Strong bullish trigger bar (close > open, close in upper 45% of candle)
        bar_rng = max(0.01, high_p - low_p)
        if close_p <= open_p or (close_p - low_p) / bar_rng < 0.55:
            return None

        # Morning leg reference (09:15 - 10:45)
        prior = day_df.iloc[:bar_idx]
        prior_times = prior["_time"] if "_time" in prior.columns else pd.to_datetime(prior["timestamp"]).dt.time
        morn = prior[prior_times <= time(10, 45)]
        if len(morn) < 8:
            return None
        mh_pos = int(morn["high"].to_numpy().argmax())
        morn_high = float(morn["high"].iloc[mh_pos])
        post_start = mh_pos + 1
        if bar_idx - post_start < 4:
            return None

        # Volume dry-up in Base 2 followed by breakout surge on trigger bar
        morn_avg_vol = float(morn["volume"].mean())
        base_vols = day_df["volume"].iloc[max(post_start, bar_idx - 8) : bar_idx]
        if len(base_vols) < 4:
            return None
        base_avg_vol = float(base_vols.mean())
        if morn_avg_vol > 0 and base_avg_vol > morn_avg_vol * 0.85:
            return None
        vol_ratio = float(bar["volume"]) / max(1.0, base_avg_vol)
        min_vol_surge = float(params.get("min_vol_surge", 1.25))
        if vol_ratio < min_vol_surge:
            return None

        orb = compute_opening_range(day_df)
        orb_range_pct = (((orb[0] - orb[1]) / orb[2]) * 100.0) if (orb is not None and orb[2] > 0) else 0.0
        if not _passes_optional_entry_guards(day_df, bar_idx, orb_range_pct, vol_ratio, optional_guards):
            return None

        entry_mode = str(params.get("entry_mode", "vwap_ema50_squeeze"))
        lb_low = float(day_df["low"].iloc[max(post_start, bar_idx - 6) : bar_idx + 1].min())
        prev_high = float(prev_bar["high"])

        if entry_mode == "vwap_ema50_squeeze":
            max_spread = float(params.get("max_vwap_ema50_spread_pct", 0.7))
            if max_spread > 0 and vwap > 0 and ema50 > 0:
                if abs(vwap - ema50) / vwap * 100.0 > max_spread:
                    return None
            if lb_low > max(vwap, ema50) * 1.003:
                return None
            if close_p <= max(vwap, ema50) or close_p <= prev_high:
                return None
            raw_sl = min(lb_low, vwap, ema50) * 0.9985
        elif entry_mode == "tight_base_break":
            box = day_df.iloc[max(0, bar_idx - 6) : bar_idx]
            box_hi = float(box["high"].max())
            box_lo = float(box["low"].min())
            if (box_hi - box_lo) / close_p * 100.0 > 1.2:
                return None
            if close_p <= box_hi or close_p <= vwap or close_p < ema50 * 0.998:
                return None
            raw_sl = box_lo * 0.9985
        elif entry_mode == "two_dip_reclaim":
            post_len = bar_idx - mh_pos
            if post_len < 8:
                return None
            mid = post_start + post_len // 2
            d1 = float(day_df["low"].iloc[post_start:mid].min())
            d2 = float(day_df["low"].iloc[mid : bar_idx + 1].min())
            if d2 < d1 * 0.997 or d2 > max(vwap, ema50) * 1.004:
                return None
            if close_p <= vwap or close_p < ema50 * 0.999 or close_p <= prev_high:
                return None
            if vwap > 0 and ((close_p - vwap) / vwap * 100.0) > 1.0:
                return None
            raw_sl = d2 * 0.9985
        else:  # dip_reclaim
            if lb_low > max(vwap, ema50) * 1.003:
                return None
            if close_p <= vwap or close_p <= ema50 or close_p <= prev_high:
                return None
            if close_p > morn_high * 1.003:
                return None
            raw_sl = lb_low * 0.9985

        min_sl_pct = float(params.get("min_sl_pct", 0.5)) / 100.0
        max_sl_pct = float(params.get("max_sl_pct", 1.4)) / 100.0
        sl = min(raw_sl, close_p * (1.0 - min_sl_pct))
        sl = max(sl, close_p * (1.0 - max_sl_pct))
        sl = sl
        if sl >= close_p:
            return None

        risk = close_p - sl
        rr = float(params.get("rr_ratio", 3.0))
        vwap_dist_pct = ((close_p - vwap) / vwap) * 100.0 if vwap > 0 else 0.0
        return TradeSignal(
            symbol=symbol,
            direction="LONG",
            strategy=self.id,
            timestamp=ts,
            entry_price=close_p,
            stop_loss=round(sl, 2),
            target_price=round(close_p + risk * rr, 2),
            orb_range_pct=round(orb_range_pct, 2),
            vwap_dist_pct=round(vwap_dist_pct, 2),
            breakout_vol_ratio=round(vol_ratio, 2),
        )


@register_strategy
class SustainStrategy(BaseStrategy):
    """Simple Long-only afternoon entry (>12 PM) after pullback sustain; SL at lowest low post daily high."""

    id = "sustain"
    name = "Sustain"
    description = (
        "Buys Long after Entry Start (default 12:00) on stocks sustaining between the 5-min opening "
        "candle and daily high; places SL at the lowest point created after the daily high."
    )

    @classmethod
    def param_schema(cls) -> dict[str, ParamSpec]:
        return {
            "rr_ratio": ParamSpec("Risk:Reward Target", "number", 2.0, min=1.0, max=10.0, step=0.5),
            "entry_start_hhmm": ParamSpec("Entry Start (HHMM)", "integer", 1200, min=930, max=1445, step=15),
            "entry_end_hhmm": ParamSpec("Entry Cut Off (HHMM)", "integer", 1430, min=1200, max=1510, step=15),
        }

    def evaluate_entry(
        self,
        symbol: str,
        day_df: pd.DataFrame,
        bar_idx: int,
        allowed_side: str,
        params: dict[str, Any],
        optional_guards: dict[str, Any] | None = None,
    ) -> TradeSignal | None:
        if allowed_side != "LONG" or bar_idx < 12 or bar_idx >= len(day_df):
            return None

        bar = day_df.iloc[bar_idx]
        ts = pd.to_datetime(bar["timestamp"]).to_pydatetime()
        bar_t = bar["_time"] if "_time" in day_df.columns else ts.time()

        start_t = _parse_hhmm_int(params.get("entry_start_hhmm", 1200), time(12, 0))
        end_t = _parse_hhmm_int(params.get("entry_end_hhmm", 1430), time(14, 30))
        if bar_t < start_t or bar_t > end_t:
            return None

        close_p = float(bar["close"])
        open_p = float(bar["open"])
        if close_p <= open_p:
            return None

        prior_highs = day_df["high"].iloc[:bar_idx].to_numpy()
        dh_pos = int(prior_highs.argmax())
        if dh_pos < 1 or (bar_idx - dh_pos) < 2:
            return None

        daily_high = float(prior_highs[dh_pos])
        open_5m_low = float(day_df["low"].iloc[0])
        lowest_after_high = float(day_df["low"].iloc[dh_pos + 1 : bar_idx + 1].min())
        if lowest_after_high < open_5m_low or close_p < open_5m_low or close_p > daily_high:
            return None

        orb = compute_opening_range(day_df)
        orb_range_pct = (((orb[0] - orb[1]) / orb[2]) * 100.0) if (orb is not None and orb[2] > 0) else 0.0
        prior_vol_mean = float(day_df.iloc[:bar_idx]["volume"].mean())
        vol_ratio = (float(bar["volume"]) / prior_vol_mean) if prior_vol_mean > 0 else 1.0
        if not _passes_optional_entry_guards(day_df, bar_idx, orb_range_pct, vol_ratio, optional_guards):
            return None

        sl = lowest_after_high
        if sl >= close_p:
            return None

        risk = close_p - sl
        rr = float(params.get("rr_ratio", 2.0))
        vwap = float(bar["vwap"]) if "vwap" in day_df.columns else close_p
        vwap_dist_pct = ((close_p - vwap) / vwap) * 100.0 if vwap > 0 else 0.0
        return TradeSignal(
            symbol=symbol,
            direction="LONG",
            strategy=self.id,
            timestamp=ts,
            entry_price=close_p,
            stop_loss=round(sl, 2),
            target_price=round(close_p + risk * rr, 2),
            orb_range_pct=round(orb_range_pct, 2),
            vwap_dist_pct=round(vwap_dist_pct, 2),
            breakout_vol_ratio=round(vol_ratio, 2),
        )


@register_strategy
class Ema950CrossStrategy(BaseStrategy):
    """Two-sided 9 EMA / 50 EMA crossover & reversal strategy with pre-square-off exit."""

    id = "ema_9_50_cross"
    name = "9 / 50 EMA Crossover (Reversal)"
    supports_sl_method = False
    description = (
        "Buys when 9 EMA crosses above 50 EMA, sells/reverses when 9 EMA crosses below 50 EMA, "
        "and exits all positions before daily square-off (default 15:05 IST)."
    )

    @classmethod
    def param_schema(cls) -> dict[str, ParamSpec]:
        return {
            "pre_squareoff_hhmm": ParamSpec("Exit Before Square-Off (HHMM)", "integer", 1505, min=1430, max=1505, step=5),
        }

    def evaluate_entry(
        self,
        symbol: str,
        day_df: pd.DataFrame,
        bar_idx: int,
        allowed_side: str,
        params: dict[str, Any],
        optional_guards: dict[str, Any] | None = None,
    ) -> TradeSignal | None:
        if bar_idx < 1 or bar_idx >= len(day_df) or "ema_9" not in day_df.columns or "ema_50" not in day_df.columns:
            return None

        bar = day_df.iloc[bar_idx]
        prev_bar = day_df.iloc[bar_idx - 1]
        ts = pd.to_datetime(bar["timestamp"]).to_pydatetime()
        bar_t = bar["_time"] if "_time" in day_df.columns else ts.time()
        exit_t = _parse_hhmm_int(params.get("pre_squareoff_hhmm", 1505), time(15, 5))
        if bar_t >= exit_t:
            return None

        e9 = float(bar["ema_9"])
        e50 = float(bar["ema_50"])
        pe9 = float(prev_bar["ema_9"])
        pe50 = float(prev_bar["ema_50"])

        bull_cross = pe9 <= pe50 and e9 > e50
        bear_cross = pe9 >= pe50 and e9 < e50
        if allowed_side == "LONG" and not bull_cross:
            return None
        if allowed_side == "SHORT" and not bear_cross:
            return None
        if allowed_side not in {"LONG", "SHORT"}:
            return None

        close_p = float(bar["close"])
        atr = float(bar["atr"]) if "atr" in day_df.columns else max(0.05, float(bar["high"] - bar["low"]))
        orb = compute_opening_range(day_df)
        orb_range_pct = (((orb[0] - orb[1]) / orb[2]) * 100.0) if (orb is not None and orb[2] > 0) else 0.0
        prior_vol_mean = float(day_df.iloc[:bar_idx]["volume"].mean())
        vol_ratio = (float(bar["volume"]) / prior_vol_mean) if prior_vol_mean > 0 else 1.0
        if not _passes_optional_entry_guards(day_df, bar_idx, orb_range_pct, vol_ratio, optional_guards):
            return None

        vwap = float(bar["vwap"]) if "vwap" in day_df.columns else close_p
        vwap_dist_pct = ((close_p - vwap) / vwap) * 100.0 if vwap > 0 else 0.0

        if allowed_side == "LONG":
            sl = min(float(bar["low"]), float(prev_bar["low"]), e50) - 0.2 * atr
            if sl >= close_p:
                sl = close_p - max(0.05, atr)
            risk = close_p - sl
            target = 0.0
        else:
            sl = max(float(bar["high"]), float(prev_bar["high"]), e50) + 0.2 * atr
            if sl <= close_p:
                sl = close_p + max(0.05, atr)
            risk = sl - close_p
            target = 0.0

        if risk <= 0:
            return None

        return TradeSignal(
            symbol=symbol,
            direction=allowed_side,
            strategy=self.id,
            timestamp=ts,
            entry_price=close_p,
            stop_loss=round(sl, 2),
            target_price=round(target, 2),
            orb_range_pct=round(orb_range_pct, 2),
            vwap_dist_pct=round(vwap_dist_pct, 2),
            breakout_vol_ratio=round(vol_ratio, 2),
        )

    def evaluate_exit(
        self,
        symbol: str,
        df: pd.DataFrame,
        bar_idx: int,
        direction: str,
        entry_price: float,
        params: dict[str, Any],
    ) -> str | None:
        if bar_idx < 1 or bar_idx >= len(df):
            return None
        bar = df.iloc[bar_idx]
        ts = pd.to_datetime(bar["timestamp"]).to_pydatetime()
        bar_t = bar["_time"] if "_time" in df.columns else ts.time()
        exit_t = _parse_hhmm_int(params.get("pre_squareoff_hhmm", 1505), time(15, 5))
        if bar_t >= exit_t:
            return "PRE_SQUARE_OFF"

        if "ema_9" not in df.columns or "ema_50" not in df.columns:
            return None
        prev_bar = df.iloc[bar_idx - 1]
        e9, e50 = float(bar["ema_9"]), float(bar["ema_50"])
        pe9, pe50 = float(prev_bar["ema_9"]), float(prev_bar["ema_50"])

        if direction == "LONG" and pe9 >= pe50 and e9 < e50:
            return "EMA_CROSS_EXIT"
        if direction == "SHORT" and pe9 <= pe50 and e9 > e50:
            return "EMA_CROSS_EXIT"
        return None


@register_strategy
class SwingMorningTopGainerHoldStrategy(BaseStrategy):
    """Intraday entry for a multi-day long hold with a fixed day-low stop."""

    id = "swing_morning_top_gainer_hold"
    name = "12 PM Top-Gainer Hold (2-Day Exit)"
    description = (
        "Enters Long at the next 5-minute bar after the 12:00 scan, fixes SL at the entry-time day low, "
        "and exits after two later trading sessions at 14:00."
    )
    mode = "swing"
    engine_kind = "intraday_swing"

    @classmethod
    def param_schema(cls) -> dict[str, ParamSpec]:
        return {
            "entry_time_hhmm": ParamSpec("Entry Time (HHMM)", "integer", 1205, min=915, max=1500, step=5),
            "exit_after_sessions": ParamSpec("Exit After Later Sessions", "integer", 2, min=1, max=10, step=1),
            "exit_time_hhmm": ParamSpec("Exit Time (HHMM)", "integer", 1400, min=915, max=1515, step=5),
        }

    def evaluate_entry(
        self,
        symbol: str,
        day_df: pd.DataFrame,
        bar_idx: int,
        allowed_side: str,
        params: dict[str, Any],
        optional_guards: dict[str, Any] | None = None,
    ) -> TradeSignal | None:
        if allowed_side != "LONG" or bar_idx < 1 or bar_idx >= len(day_df):
            return None

        bar = day_df.iloc[bar_idx]
        ts = pd.to_datetime(bar["timestamp"]).to_pydatetime()
        bar_t = bar["_time"] if "_time" in day_df.columns else ts.time()
        entry_t = _parse_hhmm_int(params.get("entry_time_hhmm", 1205), time(12, 5))
        if bar_t != entry_t:
            return None

        entry_price = float(bar["open"])
        day_low = float(day_df["low"].iloc[:bar_idx].min())
        if entry_price <= day_low:
            return None

        return TradeSignal(
            symbol=symbol,
            direction="LONG",
            strategy=self.id,
            timestamp=ts,
            entry_price=round(entry_price, 2),
            stop_loss=round(day_low, 2),
            target_price=round(entry_price, 2),
        )
