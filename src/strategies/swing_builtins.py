"""Built-in NSE Daily (1D) Long-Only Swing Execution Strategies."""

from __future__ import annotations

from typing import Any

import pandas as pd

from screeners.base import ParamSpec
from strategies.base import BaseStrategy, TradeSignal, register_strategy


@register_strategy
class Swing20dBreakoutStrategy(BaseStrategy):
    """Long-Only 20-Day Donchian High Breakout with RVOL Confirmation."""

    id = "swing_20d_breakout"
    name = "20-Day High Breakout (CNC)"
    description = "Enters Long when daily close breaks above the prior 20-day high with optional volume expansion."
    mode = "swing"
    engine_kind = "daily_swing"

    @classmethod
    def param_schema(cls) -> dict[str, ParamSpec]:
        return {
            "rr_ratio": ParamSpec("Risk:Reward Target", "number", 2.5, 1.0, 6.0, 0.25),
            "atr_sl_mult": ParamSpec("Native ATR SL Mult", "number", 2.0, 0.75, 4.0, 0.25),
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
        if allowed_side != "LONG" or bar_idx < 21 or bar_idx >= len(day_df):
            return None

        bar = day_df.iloc[bar_idx]
        close = float(bar["close"])
        donchian_h = float(bar.get("donchian_high_20", 0.0))
        donchian_l = float(bar.get("donchian_low_10", float(bar["low"])))
        atr = float(bar.get("atr", close * 0.02))
        rvol = float(bar.get("rvol_20d", 1.0))

        if pd.isna(donchian_h) or donchian_h <= 0 or close <= donchian_h:
            return None

        guards = optional_guards or {}
        if guards.get("breakout_vol_filter_enabled", False):
            min_vol = float(guards.get("min_breakout_vol_ratio", 1.2))
            if rvol < min_vol:
                return None

        atr_sl_mult = float(params.get("atr_sl_mult", 2.0))
        rr = float(params.get("rr_ratio", 2.5))
        sl = round(max(donchian_l, close - atr_sl_mult * atr), 2)
        if sl >= close:
            sl = round(close - atr_sl_mult * atr, 2)
        risk = close - sl
        if risk <= 0:
            return None

        return TradeSignal(
            symbol=symbol,
            direction="LONG",
            strategy=self.id,
            timestamp=pd.to_datetime(bar["timestamp"]).to_pydatetime(),
            entry_price=round(close, 2),
            stop_loss=sl,
            target_price=round(close + risk * rr, 2),
            breakout_vol_ratio=round(rvol, 2),
        )


@register_strategy
class SwingRsi2ReversionStrategy(BaseStrategy):
    """Connors 2-Period RSI Pullback Mean Reversion (Long-Only, Close > 5-SMA Exit)."""

    id = "swing_rsi2_reversion"
    name = "RSI(2) Uptrend Pullback (CNC)"
    description = "Buys oversold RSI(2) dips above 200 SMA; exits when Close recovers above 5-SMA or SL/Target."
    mode = "swing"
    engine_kind = "daily_swing"

    @classmethod
    def param_schema(cls) -> dict[str, ParamSpec]:
        return {
            "rsi2_entry": ParamSpec("Max RSI(2) Entry", "number", 15.0, 2.0, 35.0, 1.0),
            "rr_ratio": ParamSpec("Risk:Reward Target", "number", 2.0, 1.0, 5.0, 0.25),
            "atr_sl_mult": ParamSpec("ATR Protective SL Mult", "number", 2.5, 1.0, 5.0, 0.25),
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
        if allowed_side != "LONG" or bar_idx < 20 or bar_idx >= len(day_df):
            return None

        bar = day_df.iloc[bar_idx]
        close = float(bar["close"])
        sma200 = float(bar.get("sma_200", close))
        rsi2 = float(bar.get("rsi_2", 50.0))
        atr = float(bar.get("atr", close * 0.02))
        rvol = float(bar.get("rvol_20d", 1.0))

        rsi2_max = float(params.get("rsi2_entry", 15.0))
        if close <= sma200 or rsi2 > rsi2_max:
            return None

        atr_mult = float(params.get("atr_sl_mult", 2.5))
        rr = float(params.get("rr_ratio", 2.0))
        sl = round(close - atr_mult * atr, 2)
        risk = close - sl
        if risk <= 0:
            return None

        return TradeSignal(
            symbol=symbol,
            direction="LONG",
            strategy=self.id,
            timestamp=pd.to_datetime(bar["timestamp"]).to_pydatetime(),
            entry_price=round(close, 2),
            stop_loss=sl,
            target_price=round(close + risk * rr, 2),
            breakout_vol_ratio=round(rvol, 2),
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
        if direction != "LONG" or bar_idx >= len(df):
            return None
        bar = df.iloc[bar_idx]
        close = float(bar["close"])
        sma5 = float(bar.get("sma_5", 0.0))
        if sma5 > 0 and close > sma5:
            return "SIGNAL_SMA5"
        return None


@register_strategy
class SwingEmaPullbackStrategy(BaseStrategy):
    """20/50 EMA Swing Pullback Bounce (Long-Only)."""

    id = "swing_ema_pullback"
    name = "20-EMA Trend Pullback Bounce (CNC)"
    description = "Enters Long in a 20>50 EMA uptrend when price tests 20 EMA and prints a bullish close above 20 EMA."
    mode = "swing"
    engine_kind = "daily_swing"

    @classmethod
    def param_schema(cls) -> dict[str, ParamSpec]:
        return {
            "rr_ratio": ParamSpec("Risk:Reward Target", "number", 1.5, 1.0, 5.0, 0.25),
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
        if allowed_side != "LONG" or bar_idx < 50 or bar_idx >= len(day_df):
            return None

        bar = day_df.iloc[bar_idx]
        prev = day_df.iloc[bar_idx - 1]
        close = float(bar["close"])
        open_p = float(bar["open"])
        low = float(bar["low"])
        ema20 = float(bar.get("ema_20", close))
        ema50 = float(bar.get("ema_50", close))
        atr = float(bar.get("atr", close * 0.02))
        rvol = float(bar.get("rvol_20d", 1.0))

        tested_ema20 = (low <= ema20 * 1.005) or (float(prev["low"]) <= float(prev.get("ema_20", ema20)) * 1.005)
        if not (ema20 > ema50 and tested_ema20 and close > ema20 and close > open_p):
            return None

        sl = round(min(low, float(prev["low"])) - 0.30 * atr, 2)
        risk = close - sl
        if risk <= 0:
            return None

        rr = float(params.get("rr_ratio", 2.5))
        return TradeSignal(
            symbol=symbol,
            direction="LONG",
            strategy=self.id,
            timestamp=pd.to_datetime(bar["timestamp"]).to_pydatetime(),
            entry_price=round(close, 2),
            stop_loss=sl,
            target_price=round(close + risk * rr, 2),
            breakout_vol_ratio=round(rvol, 2),
        )


@register_strategy
class SwingSupertrendAdxStrategy(BaseStrategy):
    """Daily Supertrend(10,3) Flip + ADX(14) Trend Continuation (Long-Only)."""

    id = "swing_supertrend_adx"
    name = "Daily Supertrend + ADX (CNC)"
    description = "Enters Long on Daily Supertrend bullish flip when ADX(14) confirms trend strength; exits on flip."
    mode = "swing"
    engine_kind = "daily_swing"

    @classmethod
    def param_schema(cls) -> dict[str, ParamSpec]:
        return {
            "min_adx": ParamSpec("Min ADX(14)", "number", 20.0, 10.0, 40.0, 1.0),
            "rr_ratio": ParamSpec("Risk:Reward Target", "number", 3.0, 1.5, 6.0, 0.25),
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
        if allowed_side != "LONG" or bar_idx < 25 or bar_idx >= len(day_df):
            return None

        bar = day_df.iloc[bar_idx]
        prev = day_df.iloc[bar_idx - 1]
        close = float(bar["close"])
        st_dir = int(bar.get("supertrend_dir", 0))
        prev_st_dir = int(prev.get("supertrend_dir", 0))
        adx = float(bar.get("adx_14", 0.0))
        st_line = float(bar.get("supertrend_line", close * 0.95))
        rvol = float(bar.get("rvol_20d", 1.0))

        min_adx = float(params.get("min_adx", 20.0))
        fresh_flip = st_dir == 1 and prev_st_dir == -1
        if not (fresh_flip and adx >= min_adx and close > st_line):
            return None

        sl = round(st_line, 2)
        risk = close - sl
        if risk <= 0:
            return None

        rr = float(params.get("rr_ratio", 3.0))
        return TradeSignal(
            symbol=symbol,
            direction="LONG",
            strategy=self.id,
            timestamp=pd.to_datetime(bar["timestamp"]).to_pydatetime(),
            entry_price=round(close, 2),
            stop_loss=sl,
            target_price=round(close + risk * rr, 2),
            breakout_vol_ratio=round(rvol, 2),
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
        if direction != "LONG" or bar_idx >= len(df):
            return None
        bar = df.iloc[bar_idx]
        if int(bar.get("supertrend_dir", 1)) == -1:
            return "SIGNAL_SUPERTREND"
        return None


@register_strategy
class SwingVcpContractionStrategy(BaseStrategy):
    """Multi-Wave VCP Contraction + Demand-Zone Tightening Breakout (Long-Only CNC)."""

    id = "swing_vcp_contraction"
    name = "VCP Tightening Contraction Breakout (CNC)"
    description = (
        "Enters Long on breakout from a multi-wave contraction: left uptrend -> "
        "T1 pullback to demand zone -> smaller higher-low T2 -> tight T3 pivot coil."
    )
    mode = "swing"
    engine_kind = "daily_swing"

    @classmethod
    def param_schema(cls) -> dict[str, ParamSpec]:
        return {
            "rr_ratio": ParamSpec("Risk:Reward Target", "number", 2.0, 1.0, 6.0, 0.25),
            "min_uptrend_pct": ParamSpec("Min Prior Uptrend % (0=Off)", "number", 12.0, 0.0, 60.0, 2.0),
            "contraction_ratio": ParamSpec("Max T2 / T1 Range Ratio", "number", 0.90, 0.4, 1.5, 0.05),
            "max_tight_pct": ParamSpec("Max Tight Coil Range (%)", "number", 8.5, 2.0, 15.0, 0.5),
            "require_contraction": ParamSpec("Require T2 < T1 Contraction", "boolean", True),
            "require_vol_dryup": ParamSpec("Require T3 Volume Dry-Up", "boolean", False),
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
        if allowed_side != "LONG" or bar_idx < 60 or bar_idx >= len(day_df):
            return None

        bar = day_df.iloc[bar_idx]
        close = float(bar["close"])
        open_p = float(bar["open"])
        sma50 = float(bar.get("sma_50", close))
        atr = float(bar.get("atr", close * 0.02))
        vol_sma20 = float(bar.get("vol_sma_20", 0.0))
        rvol = float(bar.get("rvol_20d", 1.0))

        if close <= open_p or close <= sma50 or close <= 0:
            return None

        min_uptrend = float(params.get("min_uptrend_pct", 12.0)) / 100.0
        contraction_ratio = float(params.get("contraction_ratio", 0.90))
        max_tight = float(params.get("max_tight_pct", 8.5)) / 100.0
        require_contraction = bool(params.get("require_contraction", True))
        require_vol_dryup = bool(params.get("require_vol_dryup", False))

        guards = optional_guards or {}
        if guards.get("breakout_vol_filter_enabled", False):
            min_rvol = float(guards.get("min_breakout_vol_ratio", 1.2))
            if rvol < min_rvol:
                return None

        highs = day_df["high"].to_numpy(dtype=float)
        lows = day_df["low"].to_numpy(dtype=float)
        vols = day_df["volume"].to_numpy(dtype=float)

        # 1. Left-side uptrend into a swing peak (0% disables)
        if min_uptrend > 0:
            low_60 = float(lows[bar_idx - 60 : bar_idx - 15].min())
            peak_left = float(highs[bar_idx - 60 : bar_idx - 15].max())
            if low_60 <= 0 or (peak_left - low_60) / low_60 < min_uptrend:
                return None

        # 2. Wave 1 contraction (T1: bars [t-35 : t-15]) down to demand zone
        high_t1 = float(highs[bar_idx - 35 : bar_idx - 15].max())
        low_t1 = float(lows[bar_idx - 35 : bar_idx - 15].min())
        if high_t1 <= 0:
            return None
        range_t1 = (high_t1 - low_t1) / high_t1
        if not (0.05 <= range_t1 <= 0.40):
            return None

        # 3. Optional Wave 2 contraction (T2: bars [t-15 : t-4]) smaller range & holds demand zone
        if require_contraction:
            high_t2 = float(highs[bar_idx - 15 : bar_idx - 4].max())
            low_t2 = float(lows[bar_idx - 15 : bar_idx - 4].min())
            if high_t2 <= 0:
                return None
            range_t2 = (high_t2 - low_t2) / high_t2
            if low_t2 < low_t1 * 0.97 or range_t2 > range_t1 * contraction_ratio:
                return None

        # 4. Final tightening coil (T3: last 5 bars [t-5 : t]) + optional volume dry-up
        high_t3 = float(highs[bar_idx - 5 : bar_idx].max())
        low_t3 = float(lows[bar_idx - 5 : bar_idx].min())
        range_t3 = (high_t3 - low_t3) / close
        if range_t3 > max_tight:
            return None

        if require_vol_dryup and pd.notna(vol_sma20) and vol_sma20 > 0:
            avg_vol_t3 = float(vols[bar_idx - 5 : bar_idx].mean())
            if avg_vol_t3 > vol_sma20 * 1.05:
                return None

        # 5. Breakout above tight coil ceiling
        if close <= high_t3:
            return None

        # 6. Native structural SL right below T3 tight low (floored >= 1.0*ATR)
        sl = round(min(low_t3 - 0.25 * atr, close - 1.0 * atr), 2)
        risk = close - sl
        if risk <= 0:
            return None

        rr = float(params.get("rr_ratio", 2.0))
        return TradeSignal(
            symbol=symbol,
            direction="LONG",
            strategy=self.id,
            timestamp=pd.to_datetime(bar["timestamp"]).to_pydatetime(),
            entry_price=round(close, 2),
            stop_loss=sl,
            target_price=round(close + risk * rr, 2),
            breakout_vol_ratio=round(rvol, 2),
        )


@register_strategy
class SwingVcpV2Strategy(BaseStrategy):
    """VCP Version 2: Multi-wave VCP breakout with upper-wick exhaustion & climax-volume guards."""

    id = "swing_vcp_v2"
    name = "VCP Version 2 (CNC)"
    description = (
        "Optimized VCP breakout filtering out upper-wick exhaustion candles (>35%) "
        "and climax blow-off volume spikes (>6x RVOL) identified from v0225 forensics."
    )
    mode = "swing"
    engine_kind = "daily_swing"

    @classmethod
    def param_schema(cls) -> dict[str, ParamSpec]:
        return {
            "rr_ratio": ParamSpec("Risk:Reward Target", "number", 2.5, 1.0, 6.0, 0.25),
            "min_uptrend_pct": ParamSpec("Min Prior Uptrend % (0=Off)", "number", 0.0, 0.0, 60.0, 2.0),
            "contraction_ratio": ParamSpec("Max T2 / T1 Range Ratio", "number", 0.90, 0.4, 1.5, 0.05),
            "max_tight_pct": ParamSpec("Max Tight Coil Range (%)", "number", 15.0, 2.0, 20.0, 0.5),
            "max_upper_wick_pct": ParamSpec("Max Upper Wick % (100=Off)", "number", 30.0, 10.0, 100.0, 5.0),
            "max_breakout_rvol": ParamSpec("Max Breakout RVOL (0=Off)", "number", 6.0, 0.0, 15.0, 0.5),
            "require_contraction": ParamSpec("Require T2 < T1 Contraction", "boolean", True),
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
        if allowed_side != "LONG" or bar_idx < 60 or bar_idx >= len(day_df):
            return None

        bar = day_df.iloc[bar_idx]
        close = float(bar["close"])
        open_p = float(bar["open"])
        high_p = float(bar["high"])
        low_p = float(bar["low"])
        sma50 = float(bar.get("sma_50", close))
        atr = float(bar.get("atr", close * 0.02))
        rvol = float(bar.get("rvol_20d", 1.0))

        if close <= open_p or close <= sma50 or close <= 0:
            return None

        # V2 Forensic Filter 1: Reject upper-wick exhaustion candles (sellers dumping into breakout)
        max_wick = float(params.get("max_upper_wick_pct", 30.0)) / 100.0
        bar_rng = high_p - low_p
        if bar_rng > 0 and max_wick < 1.0:
            upper_wick = (high_p - close) / bar_rng
            if upper_wick > max_wick:
                return None

        # V2 Forensic Filter 2: Reject climax blow-off volume spikes (>6x RVOL)
        max_rvol = float(params.get("max_breakout_rvol", 6.0))
        if max_rvol > 0 and rvol > max_rvol:
            return None

        guards = optional_guards or {}
        if guards.get("breakout_vol_filter_enabled", False):
            min_rvol = float(guards.get("min_breakout_vol_ratio", 1.2))
            if rvol < min_rvol:
                return None

        min_uptrend = float(params.get("min_uptrend_pct", 0.0)) / 100.0
        contraction_ratio = float(params.get("contraction_ratio", 0.90))
        max_tight = float(params.get("max_tight_pct", 15.0)) / 100.0
        require_contraction = bool(params.get("require_contraction", True))

        highs = day_df["high"].to_numpy(dtype=float)
        lows = day_df["low"].to_numpy(dtype=float)

        if min_uptrend > 0:
            low_60 = float(lows[bar_idx - 60 : bar_idx - 15].min())
            peak_left = float(highs[bar_idx - 60 : bar_idx - 15].max())
            if low_60 <= 0 or (peak_left - low_60) / low_60 < min_uptrend:
                return None

        high_t1 = float(highs[bar_idx - 35 : bar_idx - 15].max())
        low_t1 = float(lows[bar_idx - 35 : bar_idx - 15].min())
        if high_t1 <= 0:
            return None
        range_t1 = (high_t1 - low_t1) / high_t1
        if not (0.05 <= range_t1 <= 0.40):
            return None

        if require_contraction:
            high_t2 = float(highs[bar_idx - 15 : bar_idx - 4].max())
            low_t2 = float(lows[bar_idx - 15 : bar_idx - 4].min())
            if high_t2 <= 0:
                return None
            range_t2 = (high_t2 - low_t2) / high_t2
            if low_t2 < low_t1 * 0.97 or range_t2 > range_t1 * contraction_ratio:
                return None

        high_t3 = float(highs[bar_idx - 5 : bar_idx].max())
        low_t3 = float(lows[bar_idx - 5 : bar_idx].min())
        range_t3 = (high_t3 - low_t3) / close
        if range_t3 > max_tight or close <= high_t3:
            return None

        sl = round(min(low_t3 - 0.25 * atr, close - 1.0 * atr), 2)
        risk = close - sl
        if risk <= 0:
            return None

        rr = float(params.get("rr_ratio", 2.5))
        return TradeSignal(
            symbol=symbol,
            direction="LONG",
            strategy=self.id,
            timestamp=pd.to_datetime(bar["timestamp"]).to_pydatetime(),
            entry_price=round(close, 2),
            stop_loss=sl,
            target_price=round(close + risk * rr, 2),
            breakout_vol_ratio=round(rvol, 2),
        )


@register_strategy
class SwingVcpV3Strategy(BaseStrategy):
    """VCP Version 3: VCP V2 + Nifty 50-SMA alignment, 5D index momentum & 50-SMA extension cap."""

    id = "swing_vcp_v3"
    name = "VCP Version 3 (CNC)"
    description = (
        "Built from v0317 forensics: VCP V2 breakout + requires Nifty >= 50-SMA, "
        "Nifty 5D return >= -1.5%, and avoids >25% extension above 50-SMA."
    )
    mode = "swing"
    engine_kind = "daily_swing"

    @classmethod
    def param_schema(cls) -> dict[str, ParamSpec]:
        return {
            "rr_ratio": ParamSpec("Risk:Reward Target", "number", 1.75, 1.0, 6.0, 0.25),
            "min_uptrend_pct": ParamSpec("Min Prior Uptrend % (0=Off)", "number", 0.0, 0.0, 60.0, 2.0),
            "contraction_ratio": ParamSpec("Max T2 / T1 Range Ratio", "number", 0.90, 0.4, 1.5, 0.05),
            "max_tight_pct": ParamSpec("Max Tight Coil Range (%)", "number", 15.0, 2.0, 20.0, 0.5),
            "max_upper_wick_pct": ParamSpec("Max Upper Wick % (100=Off)", "number", 30.0, 10.0, 100.0, 5.0),
            "max_breakout_rvol": ParamSpec("Max Breakout RVOL (0=Off)", "number", 6.0, 0.0, 15.0, 0.5),
            "max_ext_sma50_pct": ParamSpec("Max Ext Above 50 SMA % (0=Off)", "number", 25.0, 0.0, 60.0, 2.5),
            "min_nifty_5d_ret": ParamSpec("Min Nifty 5D Ret % (-100=Off)", "number", -1.5, -100.0, 5.0, 0.5),
            "require_nifty_50sma": ParamSpec("Require Nifty >= 50 SMA", "boolean", True),
            "require_contraction": ParamSpec("Require T2 < T1 Contraction", "boolean", True),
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
        if allowed_side != "LONG" or bar_idx < 60 or bar_idx >= len(day_df):
            return None

        guards = optional_guards or {}
        if bool(params.get("require_nifty_50sma", True)) and not bool(guards.get("_nifty_gt_sma50", True)):
            return None

        min_nf5 = float(params.get("min_nifty_5d_ret", -1.5))
        if min_nf5 > -99.0 and float(guards.get("_nifty_ret_5d", 0.0)) < min_nf5:
            return None

        bar = day_df.iloc[bar_idx]
        close = float(bar["close"])
        open_p = float(bar["open"])
        high_p = float(bar["high"])
        low_p = float(bar["low"])
        sma50 = float(bar.get("sma_50", close))
        atr = float(bar.get("atr", close * 0.02))
        rvol = float(bar.get("rvol_20d", 1.0))

        if close <= open_p or close <= sma50 or close <= 0:
            return None

        max_ext50 = float(params.get("max_ext_sma50_pct", 25.0))
        if max_ext50 > 0 and sma50 > 0:
            if ((close - sma50) / sma50) * 100.0 > max_ext50:
                return None

        max_wick = float(params.get("max_upper_wick_pct", 30.0)) / 100.0
        bar_rng = high_p - low_p
        if bar_rng > 0 and max_wick < 1.0:
            if (high_p - close) / bar_rng > max_wick:
                return None

        max_rvol = float(params.get("max_breakout_rvol", 6.0))
        if max_rvol > 0 and rvol > max_rvol:
            return None

        if guards.get("breakout_vol_filter_enabled", False):
            min_rvol = float(guards.get("min_breakout_vol_ratio", 1.2))
            if rvol < min_rvol:
                return None

        min_uptrend = float(params.get("min_uptrend_pct", 0.0)) / 100.0
        contraction_ratio = float(params.get("contraction_ratio", 0.90))
        max_tight = float(params.get("max_tight_pct", 15.0)) / 100.0
        require_contraction = bool(params.get("require_contraction", True))

        highs = day_df["high"].to_numpy(dtype=float)
        lows = day_df["low"].to_numpy(dtype=float)

        if min_uptrend > 0:
            low_60 = float(lows[bar_idx - 60 : bar_idx - 15].min())
            peak_left = float(highs[bar_idx - 60 : bar_idx - 15].max())
            if low_60 <= 0 or (peak_left - low_60) / low_60 < min_uptrend:
                return None

        high_t1 = float(highs[bar_idx - 35 : bar_idx - 15].max())
        low_t1 = float(lows[bar_idx - 35 : bar_idx - 15].min())
        if high_t1 <= 0:
            return None
        range_t1 = (high_t1 - low_t1) / high_t1
        if not (0.05 <= range_t1 <= 0.40):
            return None

        if require_contraction:
            high_t2 = float(highs[bar_idx - 15 : bar_idx - 4].max())
            low_t2 = float(lows[bar_idx - 15 : bar_idx - 4].min())
            if high_t2 <= 0:
                return None
            range_t2 = (high_t2 - low_t2) / high_t2
            if low_t2 < low_t1 * 0.97 or range_t2 > range_t1 * contraction_ratio:
                return None

        high_t3 = float(highs[bar_idx - 5 : bar_idx].max())
        low_t3 = float(lows[bar_idx - 5 : bar_idx].min())
        range_t3 = (high_t3 - low_t3) / close
        if range_t3 > max_tight or close <= high_t3:
            return None

        sl = round(min(low_t3 - 0.25 * atr, close - 1.0 * atr), 2)
        risk = close - sl
        if risk <= 0:
            return None

        rr = float(params.get("rr_ratio", 1.75))
        return TradeSignal(
            symbol=symbol,
            direction="LONG",
            strategy=self.id,
            timestamp=pd.to_datetime(bar["timestamp"]).to_pydatetime(),
            entry_price=round(close, 2),
            stop_loss=sl,
            target_price=round(close + risk * rr, 2),
            breakout_vol_ratio=round(rvol, 2),
        )


@register_strategy
class SwingVcpV4DualStrategy(BaseStrategy):
    """VCP + Pullback Dual Engine V4: VCP V2 Breakout OR Stage-2 RSI(2)<=15 Rebound (CNC)."""

    id = "swing_vcp_v4"
    name = "VCP + Pullback Dual Engine V4 (CNC)"
    description = (
        "Dual-trigger Stage-2 strategy combining VCP tight-coil breakouts with RSI(2)<=15 "
        "green rebounds to raise win rate (~60% with Profit-Lock trail) while keeping ~0.5+ trades/day."
    )
    mode = "swing"
    engine_kind = "daily_swing"

    @classmethod
    def param_schema(cls) -> dict[str, ParamSpec]:
        return {
            "rr_ratio": ParamSpec("Risk:Reward Target", "number", 1.5, 1.0, 6.0, 0.25),
            "enable_vcp": ParamSpec("Enable VCP Breakout Trigger", "boolean", True),
            "enable_rsi2_rebound": ParamSpec("Enable RSI(2) Pullback Trigger", "boolean", True),
            "max_rsi2_pullback": ParamSpec("Max Prior RSI(2) for Pullback", "number", 15.0, 5.0, 35.0, 1.0),
            "min_nifty_5d_ret": ParamSpec("Min Nifty 5D Ret % (-100=Off)", "number", -2.0, -100.0, 5.0, 0.5),
            "contraction_ratio": ParamSpec("Max T2 / T1 Range Ratio", "number", 0.90, 0.4, 1.5, 0.05),
            "max_tight_pct": ParamSpec("Max Tight Coil Range (%)", "number", 15.0, 2.0, 20.0, 0.5),
            "max_upper_wick_pct": ParamSpec("Max Upper Wick % (100=Off)", "number", 30.0, 10.0, 100.0, 5.0),
            "max_breakout_rvol": ParamSpec("Max Breakout RVOL (0=Off)", "number", 6.0, 0.0, 15.0, 0.5),
            "require_contraction": ParamSpec("Require T2 < T1 Contraction", "boolean", True),
        }

    def _build_signal(
        self, symbol: str, bar: pd.Series, close: float, sl: float, rr: float, rvol: float
    ) -> TradeSignal | None:
        risk = close - sl
        if risk <= 0:
            return None
        return TradeSignal(
            symbol=symbol,
            direction="LONG",
            strategy=self.id,
            timestamp=pd.to_datetime(bar["timestamp"]).to_pydatetime(),
            entry_price=round(close, 2),
            stop_loss=round(sl, 2),
            target_price=round(close + risk * rr, 2),
            breakout_vol_ratio=round(rvol, 2),
        )

    def evaluate_entry(
        self,
        symbol: str,
        day_df: pd.DataFrame,
        bar_idx: int,
        allowed_side: str,
        params: dict[str, Any],
        optional_guards: dict[str, Any] | None = None,
    ) -> TradeSignal | None:
        if allowed_side != "LONG" or bar_idx < 60 or bar_idx >= len(day_df):
            return None

        guards = optional_guards or {}
        min_nf5 = float(params.get("min_nifty_5d_ret", -2.0))
        if min_nf5 > -99.0 and float(guards.get("_nifty_ret_5d", 0.0)) < min_nf5:
            return None

        bar = day_df.iloc[bar_idx]
        prev = day_df.iloc[bar_idx - 1]
        close = float(bar["close"])
        open_p = float(bar["open"])
        high_p = float(bar["high"])
        low_p = float(bar["low"])
        sma50 = float(bar.get("sma_50", close))
        atr = float(bar.get("atr", close * 0.02))
        rvol = float(bar.get("rvol_20d", 1.0))
        rr = float(params.get("rr_ratio", 1.5))

        if close <= open_p or close <= sma50 or close <= 0:
            return None

        bar_rng = high_p - low_p
        wick_ratio = ((high_p - close) / bar_rng) if bar_rng > 0 else 0.0
        max_wick = float(params.get("max_upper_wick_pct", 30.0)) / 100.0
        max_rvol = float(params.get("max_breakout_rvol", 6.0))

        # Trigger 1: VCP V2 Tight-Coil Breakout
        if bool(params.get("enable_vcp", True)):
            vcp_ok = True
            if max_wick < 1.0 and wick_ratio > max_wick:
                vcp_ok = False
            if vcp_ok and max_rvol > 0 and rvol > max_rvol:
                vcp_ok = False
            if vcp_ok and guards.get("breakout_vol_filter_enabled", False):
                if rvol < float(guards.get("min_breakout_vol_ratio", 1.2)):
                    vcp_ok = False

            if vcp_ok:
                highs = day_df["high"].to_numpy(dtype=float)
                lows = day_df["low"].to_numpy(dtype=float)
                high_t1 = float(highs[bar_idx - 35 : bar_idx - 15].max())
                low_t1 = float(lows[bar_idx - 35 : bar_idx - 15].min())
                range_t1 = ((high_t1 - low_t1) / high_t1) if high_t1 > 0 else 0.0
                if 0.05 <= range_t1 <= 0.40:
                    contr_ok = True
                    if bool(params.get("require_contraction", True)):
                        high_t2 = float(highs[bar_idx - 15 : bar_idx - 4].max())
                        low_t2 = float(lows[bar_idx - 15 : bar_idx - 4].min())
                        range_t2 = ((high_t2 - low_t2) / high_t2) if high_t2 > 0 else 1.0
                        contr_ratio = float(params.get("contraction_ratio", 0.90))
                        if high_t2 <= 0 or low_t2 < low_t1 * 0.97 or range_t2 > range_t1 * contr_ratio:
                            contr_ok = False
                    if contr_ok:
                        high_t3 = float(highs[bar_idx - 5 : bar_idx].max())
                        low_t3 = float(lows[bar_idx - 5 : bar_idx].min())
                        max_tight = float(params.get("max_tight_pct", 15.0)) / 100.0
                        if (high_t3 - low_t3) / close <= max_tight and close > high_t3:
                            sl = min(low_t3 - 0.25 * atr, close - 1.0 * atr)
                            return self._build_signal(symbol, bar, close, sl, rr, rvol)

        # Trigger 2: Stage-2 RSI(2) Pullback Green Rebound
        if bool(params.get("enable_rsi2_rebound", True)):
            prev_rsi2 = float(prev.get("rsi_2", 50.0))
            max_rsi2 = float(params.get("max_rsi2_pullback", 15.0))
            if prev_rsi2 <= max_rsi2 and close > float(prev["close"]) and wick_ratio <= 0.35:
                sl = close - 2.5 * atr
                return self._build_signal(symbol, bar, close, sl, rr, rvol)

        return None


@register_strategy
class SwingVcpV5Strategy(SwingVcpV4DualStrategy):
    """VCP V5: Dual-Engine V4 + OBV accumulation, Higher-Low structure, and optional anti-chase / ATR% floors."""

    id = "swing_vcp_v5"
    name = "VCP V5 (OBV + Structure Dual Engine)"
    description = (
        "Extends Dual-Engine V4 with OBV > 10-SMA accumulation, 10D>20D Higher-Low structure, "
        "and optional Pre-2D anti-chase / min ATR% velocity filters derived from 1Y SL forensics."
    )
    mode = "swing"
    engine_kind = "daily_swing"

    @classmethod
    def param_schema(cls) -> dict[str, ParamSpec]:
        return {
            **SwingVcpV4DualStrategy.param_schema(),
            "require_obv_gt_10": ParamSpec("Require OBV > 10-SMA", "boolean", True),
            "require_higher_low": ParamSpec("Require Higher Low (10D>20D)", "boolean", True),
            "max_pre2d_ret_pct": ParamSpec("Max Pre-2D Gain % (0=Off)", "number", 0.0, 0.0, 20.0, 0.5),
            "min_atr_pct": ParamSpec("Min Daily ATR % (0=Off)", "number", 0.0, 0.0, 8.0, 0.2),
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
        if allowed_side != "LONG" or bar_idx < 60 or bar_idx >= len(day_df):
            return None

        bar = day_df.iloc[bar_idx]
        close = float(bar["close"])
        if close <= 0:
            return None

        if bool(params.get("require_obv_gt_10", True)) and not bool(bar.get("obv_gt_10", True)):
            return None

        if bool(params.get("require_higher_low", True)) and not bool(bar.get("higher_low_10v20", True)):
            return None

        max_pre2d = float(params.get("max_pre2d_ret_pct", 0.0))
        if max_pre2d > 0 and bar_idx >= 3:
            c1 = float(day_df.iloc[bar_idx - 1]["close"])
            c3 = float(day_df.iloc[bar_idx - 3]["close"])
            if c3 > 0 and ((c1 - c3) / c3) * 100.0 > max_pre2d:
                return None

        min_atr_pct = float(params.get("min_atr_pct", 0.0))
        if min_atr_pct > 0:
            atr = float(bar.get("atr", close * 0.02))
            if (atr / close) * 100.0 < min_atr_pct:
                return None

        return super().evaluate_entry(symbol, day_df, bar_idx, allowed_side, params, optional_guards)


@register_strategy
class SwingEma50CrossStrategy(BaseStrategy):
    """Long-Only 50 EMA Crossover: buys on close crossing above 50 EMA, sells on close below 50 EMA."""

    id = "swing_ema50_cross"
    name = "50 EMA Crossover (CNC)"
    description = "Buys when daily close crosses above 50 EMA and sells (takes profit) when close drops below 50 EMA."
    mode = "swing"
    engine_kind = "daily_swing"

    @classmethod
    def param_schema(cls) -> dict[str, ParamSpec]:
        return {}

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
        if "ema_50" not in day_df.columns:
            return None

        bar = day_df.iloc[bar_idx]
        prev_bar = day_df.iloc[bar_idx - 1]
        close = float(bar["close"])
        ema50 = float(bar["ema_50"])
        prev_close = float(prev_bar["close"])
        prev_ema50 = float(prev_bar["ema_50"])

        if pd.isna(ema50) or pd.isna(prev_ema50) or ema50 <= 0 or prev_ema50 <= 0:
            return None
        if not (prev_close <= prev_ema50 and close > ema50):
            return None

        atr = float(bar.get("atr", close * 0.02))
        if pd.isna(atr) or atr <= 0:
            atr = close * 0.02
        sl = round(min(float(bar["low"]), ema50) - 0.5 * atr, 2)
        if sl >= close:
            sl = round(close - max(0.05, atr), 2)
        if close - sl <= 0:
            return None

        return TradeSignal(
            symbol=symbol,
            direction="LONG",
            strategy=self.id,
            timestamp=pd.to_datetime(bar["timestamp"]).to_pydatetime(),
            entry_price=round(close, 2),
            stop_loss=sl,
            target_price=0.0,
            breakout_vol_ratio=round(float(bar.get("rvol_20d", 1.0)), 2),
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
        if direction != "LONG" or bar_idx < 0 or bar_idx >= len(df) or "ema_50" not in df.columns:
            return None
        bar = df.iloc[bar_idx]
        close = float(bar["close"])
        ema50 = float(bar["ema_50"])
        if pd.notna(ema50) and ema50 > 0 and close < ema50:
            return "EMA50_CROSS_EXIT"
        return None
