"""Built-in NSE Daily (1D) Swing Screeners (Long-Only CNC Delivery)."""

from __future__ import annotations

from datetime import date, time
from typing import Any

import pandas as pd

from screeners.base import (
    BaseScreener,
    ParamSpec,
    ScreenerCandidate,
    ScreenerSchedule,
    register_screener,
)


_DAILY_ROW_CACHE: dict[int, dict[date, dict[str, Any]]] = {}


def register_daily_row_cache(df: pd.DataFrame, by_date: dict[date, dict[str, Any]]) -> None:
    """Register O(1) date->row dict outside df.attrs to avoid pandas deepcopy overhead."""
    import weakref

    obj_id = id(df)
    _DAILY_ROW_CACHE[obj_id] = by_date
    weakref.finalize(df, _DAILY_ROW_CACHE.pop, obj_id, None)


def _row_on_date(df: pd.DataFrame, trade_date: date) -> dict[str, Any] | pd.Series | None:
    cached = _DAILY_ROW_CACHE.get(id(df))
    if cached is not None:
        return cached.get(trade_date)
    if "_date" in df.columns:
        sub = df[df["_date"] == trade_date]
        return sub.iloc[-1] if not sub.empty else None
    ts = pd.to_datetime(df["timestamp"]).dt.date
    sub = df[ts == trade_date]
    return sub.iloc[-1] if not sub.empty else None


@register_screener
class SwingTrendTemplateScreener(BaseScreener):
    """Minervini Stage-2 Uptrend Template + Nifty Relative Strength (Long-Only)."""

    id = "swing_trend_template"
    name = "Stage-2 Trend Template (Minervini + RS)"
    description = "Finds NSE leaders in Stage-2 uptrends (Close > 50 > 150 > 200 SMA, near 52W High, beating Nifty)."
    mode = "swing"
    engine_kind = "daily_swing"
    default_schedule = ScreenerSchedule(run_time="15:30", frequency="once_daily")

    @classmethod
    def param_schema(cls) -> dict[str, ParamSpec]:
        return {
            "max_dist_52w_pct": ParamSpec("Max Dist Below 52W High (%)", "number", 15.0, 5.0, 50.0, 2.5),
            "min_rs_nifty": ParamSpec("Min 63D RS vs Nifty (%)", "number", 3.0, -10.0, 40.0, 1.0),
            "max_per_side": ParamSpec("Top Candidates (0=All)", "integer", 15, 0, None, 1),
        }

    def screen(
        self,
        candles_by_symbol: dict[str, pd.DataFrame],
        trade_date: date,
        as_of_time: time,
        mis_eligible: set[str] | None,
        params: dict[str, Any],
    ) -> tuple[list[ScreenerCandidate], list[ScreenerCandidate]]:
        max_dist = float(params.get("max_dist_52w_pct", 20.0)) / 100.0
        min_rs = float(params.get("min_rs_nifty", 0.0))
        max_cand = int(params.get("max_per_side", 15))

        ranked: list[tuple[float, ScreenerCandidate]] = []
        for sym, df in candles_by_symbol.items():
            row = _row_on_date(df, trade_date)
            if row is None:
                continue
            close = float(row["close"])
            sma50 = float(row.get("sma_50", close))
            sma150 = float(row.get("sma_150", close))
            sma200 = float(row.get("sma_200", close))
            sma200_slope = float(row.get("sma_200_slope_20d", 0.0))
            high52 = float(row.get("high_52w", close))
            rs = float(row.get("rs_nifty_63d", 0.0))
            rvol = float(row.get("rvol_20d", 1.0))

            if close < 50.0 or high52 <= 0:
                continue
            if not (close > sma50 > sma150 > sma200 and sma200_slope > 0):
                continue
            if close < high52 * (1.0 - max_dist):
                continue
            if rs < min_rs:
                continue

            ranked.append(
                (
                    rs,
                    ScreenerCandidate(
                        symbol=sym,
                        side="LONG",
                        rvol=round(rvol, 2),
                        gap_pct=round(rs, 2),
                        orb_volume=float(row.get("volume", 0.0)),
                        last_close=close,
                        vwap=round(sma50, 2),
                    ),
                )
            )

        ranked.sort(key=lambda x: x[0], reverse=True)
        selected = ranked[:max_cand] if max_cand > 0 else ranked
        return [c for _, c in selected], []


@register_screener
class SwingUptrendOversoldScreener(BaseScreener):
    """200-SMA Uptrend + Short-Term Oversold RSI(2) Pullback Screener (Long-Only)."""

    id = "swing_uptrend_oversold"
    name = "Uptrend + Oversold Pullback (RSI 2)"
    description = "Screens liquid NSE stocks above 200 SMA experiencing deep short-term RSI(2) pullbacks."
    mode = "swing"
    engine_kind = "daily_swing"
    default_schedule = ScreenerSchedule(run_time="15:30", frequency="once_daily")

    @classmethod
    def param_schema(cls) -> dict[str, ParamSpec]:
        return {
            "max_rsi2": ParamSpec("Max RSI(2)", "number", 20.0, 5.0, 45.0, 2.5),
            "min_rs_nifty": ParamSpec("Min 63D RS vs Nifty (%)", "number", -5.0, -25.0, 30.0, 1.0),
            "max_per_side": ParamSpec("Top Candidates (0=All)", "integer", 15, 0, None, 1),
        }

    def screen(
        self,
        candles_by_symbol: dict[str, pd.DataFrame],
        trade_date: date,
        as_of_time: time,
        mis_eligible: set[str] | None,
        params: dict[str, Any],
    ) -> tuple[list[ScreenerCandidate], list[ScreenerCandidate]]:
        max_rsi2 = float(params.get("max_rsi2", 20.0))
        min_rs = float(params.get("min_rs_nifty", -5.0))
        max_cand = int(params.get("max_per_side", 15))

        ranked: list[tuple[float, ScreenerCandidate]] = []
        for sym, df in candles_by_symbol.items():
            row = _row_on_date(df, trade_date)
            if row is None:
                continue
            close = float(row["close"])
            sma200 = float(row.get("sma_200", close))
            rsi2 = float(row.get("rsi_2", 50.0))
            rs = float(row.get("rs_nifty_63d", 0.0))
            rvol = float(row.get("rvol_20d", 1.0))

            if close < 50.0 or close <= sma200 or rsi2 > max_rsi2 or rs < min_rs:
                continue

            # Rank most oversold (lowest RSI2) first
            ranked.append(
                (
                    -rsi2,
                    ScreenerCandidate(
                        symbol=sym,
                        side="LONG",
                        rvol=round(rvol, 2),
                        gap_pct=round(rs, 2),
                        orb_volume=float(row.get("volume", 0.0)),
                        last_close=close,
                        vwap=round(sma200, 2),
                    ),
                )
            )

        ranked.sort(key=lambda x: x[0], reverse=True)
        selected = ranked[:max_cand] if max_cand > 0 else ranked
        return [c for _, c in selected], []


@register_screener
class SwingEmaTrendScreener(BaseScreener):
    """20/50 EMA Aligned Swing Pullback Watchlist (Long-Only)."""

    id = "swing_ema_trend"
    name = "20/50 EMA Swing Trend Watchlist"
    description = "Selects NSE stocks with 20 EMA > 50 EMA pulling back near the rising 20 EMA support zone."
    mode = "swing"
    engine_kind = "daily_swing"
    default_schedule = ScreenerSchedule(run_time="15:30", frequency="once_daily")

    @classmethod
    def param_schema(cls) -> dict[str, ParamSpec]:
        return {
            "ema_band_pct": ParamSpec("20 EMA Proximity Band (%)", "number", 2.0, 0.5, 6.0, 0.5),
            "max_per_side": ParamSpec("Top Candidates (0=All)", "integer", 15, 0, None, 1),
        }

    def screen(
        self,
        candles_by_symbol: dict[str, pd.DataFrame],
        trade_date: date,
        as_of_time: time,
        mis_eligible: set[str] | None,
        params: dict[str, Any],
    ) -> tuple[list[ScreenerCandidate], list[ScreenerCandidate]]:
        band = float(params.get("ema_band_pct", 2.0)) / 100.0
        max_cand = int(params.get("max_per_side", 15))

        ranked: list[tuple[float, ScreenerCandidate]] = []
        for sym, df in candles_by_symbol.items():
            row = _row_on_date(df, trade_date)
            if row is None:
                continue
            close = float(row["close"])
            low = float(row["low"])
            ema20 = float(row.get("ema_20", close))
            ema50 = float(row.get("ema_50", close))
            rs = float(row.get("rs_nifty_63d", 0.0))
            rvol = float(row.get("rvol_20d", 1.0))

            if close < 50.0 or ema20 <= ema50 or close < ema50:
                continue
            if low > ema20 * (1.0 + band) or close < ema20 * 0.97:
                continue

            ranked.append(
                (
                    rs,
                    ScreenerCandidate(
                        symbol=sym,
                        side="LONG",
                        rvol=round(rvol, 2),
                        gap_pct=round(rs, 2),
                        orb_volume=float(row.get("volume", 0.0)),
                        last_close=close,
                        vwap=round(ema20, 2),
                    ),
                )
            )

        ranked.sort(key=lambda x: x[0], reverse=True)
        selected = ranked[:max_cand] if max_cand > 0 else ranked
        return [c for _, c in selected], []


@register_screener
class SwingMomentumLeadersScreener(BaseScreener):
    """High-RS + ADX + Volume Expansion Daily Swing Leaders (Long-Only)."""

    id = "swing_momentum_leaders"
    name = "Daily Momentum Leaders (RS + ADX + RVOL)"
    description = "Finds trending NSE stocks above 50 SMA with ADX strength and expanding daily volume."
    mode = "swing"
    engine_kind = "daily_swing"
    default_schedule = ScreenerSchedule(run_time="15:30", frequency="once_daily")

    @classmethod
    def param_schema(cls) -> dict[str, ParamSpec]:
        return {
            "min_adx": ParamSpec("Min Daily ADX(14)", "number", 18.0, 10.0, 40.0, 1.0),
            "min_rvol": ParamSpec("Min 20D RVOL", "number", 1.0, 0.5, 4.0, 0.1),
            "min_rs_nifty": ParamSpec("Min 63D RS vs Nifty (%)", "number", 2.0, -10.0, 40.0, 1.0),
            "max_per_side": ParamSpec("Top Candidates (0=All)", "integer", 15, 0, None, 1),
        }

    def screen(
        self,
        candles_by_symbol: dict[str, pd.DataFrame],
        trade_date: date,
        as_of_time: time,
        mis_eligible: set[str] | None,
        params: dict[str, Any],
    ) -> tuple[list[ScreenerCandidate], list[ScreenerCandidate]]:
        min_adx = float(params.get("min_adx", 18.0))
        min_rvol = float(params.get("min_rvol", 1.0))
        min_rs = float(params.get("min_rs_nifty", 2.0))
        max_cand = int(params.get("max_per_side", 15))

        ranked: list[tuple[float, ScreenerCandidate]] = []
        for sym, df in candles_by_symbol.items():
            row = _row_on_date(df, trade_date)
            if row is None:
                continue
            close = float(row["close"])
            sma50 = float(row.get("sma_50", close))
            adx = float(row.get("adx_14", 0.0))
            rvol = float(row.get("rvol_20d", 1.0))
            rs = float(row.get("rs_nifty_63d", 0.0))

            if close < 50.0 or close <= sma50 or adx < min_adx or rvol < min_rvol or rs < min_rs:
                continue

            score = rs * min(rvol, 3.0)
            ranked.append(
                (
                    score,
                    ScreenerCandidate(
                        symbol=sym,
                        side="LONG",
                        rvol=round(rvol, 2),
                        gap_pct=round(rs, 2),
                        orb_volume=float(row.get("volume", 0.0)),
                        last_close=close,
                        vwap=round(sma50, 2),
                    ),
                )
            )

        ranked.sort(key=lambda x: x[0], reverse=True)
        selected = ranked[:max_cand] if max_cand > 0 else ranked
        return [c for _, c in selected], []


@register_screener
class SwingEma200StrengthScreener(BaseScreener):
    """Long-Only Swing Screener: stocks trading above 200 EMA for the last 3 months."""

    id = "swing_ema200_strength"
    name = "200 EMA Strength"
    description = "Screens stocks trading continuously above their 200 EMA for the last 3 months (~63 trading days)."
    mode = "swing"
    engine_kind = "daily_swing"
    default_schedule = ScreenerSchedule(run_time="15:30", frequency="once_daily")

    @classmethod
    def param_schema(cls) -> dict[str, ParamSpec]:
        return {
            "min_above_ema200_days": ParamSpec("Min Days Above 200 EMA", "integer", 120, 10, 250, 5),
            "max_per_side": ParamSpec("Top Candidates (0=All)", "integer", 0, 0, None, 1),
        }

    def screen(
        self,
        candles_by_symbol: dict[str, pd.DataFrame],
        trade_date: date,
        as_of_time: time,
        mis_eligible: set[str] | None,
        params: dict[str, Any],
    ) -> tuple[list[ScreenerCandidate], list[ScreenerCandidate]]:
        min_days = int(params.get("min_above_ema200_days", 63))
        max_cand = int(params.get("max_per_side", 0))

        ranked: list[tuple[float, ScreenerCandidate]] = []
        for sym, df in candles_by_symbol.items():
            row = _row_on_date(df, trade_date)
            if row is None:
                continue
            close = float(row["close"])
            ema200 = float(row.get("ema_200", 0.0))
            above_days = int(row.get("above_ema200_days", 0))
            rvol = float(row.get("rvol_20d", 1.0))

            if close <= 0 or ema200 <= 0 or above_days < min_days:
                continue

            dist_pct = ((close - ema200) / ema200) * 100.0
            ranked.append(
                (
                    dist_pct,
                    ScreenerCandidate(
                        symbol=sym,
                        side="LONG",
                        rvol=round(rvol, 2),
                        gap_pct=round(dist_pct, 2),
                        orb_volume=float(row.get("volume", 0.0)),
                        last_close=close,
                        vwap=round(ema200, 2),
                    ),
                )
            )

        ranked.sort(key=lambda x: x[0], reverse=True)
        selected = ranked[:max_cand] if max_cand > 0 else ranked
        return [c for _, c in selected], []


@register_screener
class SwingEma200StrengthV2Screener(BaseScreener):
    """Forensics-optimized 200 EMA Strength V2: filters low-RVOL/over-extended whipsaws & ranks by RS+RVOL."""

    id = "swing_ema200_strength_v2"
    name = "200 EMA Strength V2"
    description = (
        "Optimized 200 EMA Strength screener: requires sustained trend above rising 200 EMA, "
        "volume expansion (RVOL), OBV accumulation, 52W-high proximity, and caps over-extension/ATR noise."
    )
    mode = "swing"
    engine_kind = "daily_swing"
    default_schedule = ScreenerSchedule(run_time="15:30", frequency="once_daily")

    @classmethod
    def param_schema(cls) -> dict[str, ParamSpec]:
        return {
            "min_above_ema200_days": ParamSpec("Min Days Above 200 EMA", "integer", 90, 20, 250, 5),
            "max_dist_ema200_pct": ParamSpec("Max Dist Above 200 EMA % (0=Off)", "number", 35.0, 0.0, 100.0, 5.0),
            "max_dist_52w_pct": ParamSpec("Max Dist Below 52W High % (0=Off)", "number", 20.0, 0.0, 60.0, 2.5),
            "min_rvol": ParamSpec("Min 20D RVOL (0=Off)", "number", 1.15, 0.0, 5.0, 0.05),
            "max_atr_pct": ParamSpec("Max Daily ATR % (0=Off)", "number", 6.0, 0.0, 15.0, 0.5),
            "require_obv_gt_10": ParamSpec("Require OBV > 10D SMA (1=On)", "integer", 1, 0, 1, 1),
            "max_per_side": ParamSpec("Top Candidates (0=All)", "integer", 0, 0, None, 1),
        }

    def screen(
        self,
        candles_by_symbol: dict[str, pd.DataFrame],
        trade_date: date,
        as_of_time: time,
        mis_eligible: set[str] | None,
        params: dict[str, Any],
    ) -> tuple[list[ScreenerCandidate], list[ScreenerCandidate]]:
        min_days = int(params.get("min_above_ema200_days", 90))
        max_ext = float(params.get("max_dist_ema200_pct", 35.0))
        max_52w = float(params.get("max_dist_52w_pct", 20.0))
        min_rvol = float(params.get("min_rvol", 1.15))
        max_atr = float(params.get("max_atr_pct", 6.0))
        req_obv = bool(int(params.get("require_obv_gt_10", 1)))
        max_cand = int(params.get("max_per_side", 0))

        ranked: list[tuple[float, ScreenerCandidate]] = []
        for sym, df in candles_by_symbol.items():
            row = _row_on_date(df, trade_date)
            if row is None:
                continue
            close = float(row["close"])
            ema200 = float(row.get("ema_200", 0.0))
            ema50 = float(row.get("ema_50", 0.0))
            ema200_slope = float(row.get("ema_200_slope_20d", 0.0))
            above_days = int(row.get("above_ema200_days", 0))
            rvol = float(row.get("rvol_20d", 1.0))
            high52 = float(row.get("high_52w", close))
            atr_pct = float(row.get("atr_pct", 0.0))
            rs = float(row.get("rs_nifty_63d", 0.0))

            if close <= 0 or ema200 <= 0 or above_days < min_days:
                continue
            if ema50 <= ema200 or ema200_slope <= 0:
                continue

            dist_ema200 = ((close - ema200) / ema200) * 100.0
            if max_ext > 0 and dist_ema200 > max_ext:
                continue
            if max_52w > 0 and high52 > 0:
                dist_52w = ((high52 - close) / high52) * 100.0
                if dist_52w > max_52w:
                    continue
            if min_rvol > 0 and rvol < min_rvol:
                continue
            if max_atr > 0 and atr_pct > max_atr:
                continue
            if req_obv and not bool(row.get("obv_gt_10", True)):
                continue

            # Rank by Relative Strength + RVOL conviction, favoring fresh ~15% 200-EMA distance
            score = rs + 8.0 * min(rvol, 3.0) - 0.25 * abs(dist_ema200 - 15.0)
            ranked.append(
                (
                    score,
                    ScreenerCandidate(
                        symbol=sym,
                        side="LONG",
                        rvol=round(rvol, 2),
                        gap_pct=round(dist_ema200, 2),
                        orb_volume=float(row.get("volume", 0.0)),
                        last_close=close,
                        vwap=round(ema200, 2),
                    ),
                )
            )

        ranked.sort(key=lambda x: x[0], reverse=True)
        selected = ranked[:max_cand] if max_cand > 0 else ranked
        return [c for _, c in selected], []
