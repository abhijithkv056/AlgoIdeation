"""Built-in plug-and-play NSE screeners."""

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


def _split_day_and_prev(df: pd.DataFrame, trade_date: date) -> tuple[pd.DataFrame, pd.DataFrame]:
    if "_date" in df.columns:
        df_dates = df["_date"]
    else:
        df_dates = pd.to_datetime(df["timestamp"]).dt.date
    return df[df_dates == trade_date], df[df_dates < trade_date]


def _bar_times(df: pd.DataFrame) -> pd.Series:
    return df["_time"] if "_time" in df.columns else pd.to_datetime(df["timestamp"]).dt.time


@register_screener
class OpeningRvolVwapScreener(BaseScreener):
    """Runs once at 09:30 AM IST; ranks stocks by opening 15-min RVOL + VWAP bias."""

    id = "opening_rvol_vwap"
    name = "Opening RVOL + VWAP (09:30)"
    description = "Runs once at 09:30 AM IST. Filters by opening RVOL, gap %, and VWAP direction."
    default_schedule = ScreenerSchedule(run_time="09:30", frequency="once_daily")

    @classmethod
    def param_schema(cls) -> dict[str, ParamSpec]:
        return {
            "min_rvol": ParamSpec("Min Opening RVOL", "number", 2.0, min=0.5, max=10.0, step=0.1),
            "max_gap_pct": ParamSpec("Max Opening Gap (%)", "number", 4.0, min=0.5, max=20.0, step=0.5),
            "max_per_side": ParamSpec("Max Stocks / Side", "integer", 10, min=1, max=50, step=1),
            "lookback_days": ParamSpec("RVOL Lookback Days", "integer", 20, min=5, max=60, step=1),
        }

    def screen(
        self,
        candles_by_symbol: dict[str, pd.DataFrame],
        trade_date: date,
        as_of_time: time,
        mis_eligible: set[str] | None,
        params: dict[str, Any],
    ) -> tuple[list[ScreenerCandidate], list[ScreenerCandidate]]:
        min_rvol = float(params.get("min_rvol", 1.5))
        max_gap_pct = float(params.get("max_gap_pct", 4.5))
        max_per_side = int(params.get("max_per_side", 12))
        lookback_days = int(params.get("lookback_days", 20))

        longs: list[ScreenerCandidate] = []
        shorts: list[ScreenerCandidate] = []

        for symbol, df in candles_by_symbol.items():
            if df.empty:
                continue
            today_df, prev_days = _split_day_and_prev(df, trade_date)
            if today_df.empty or prev_days.empty:
                continue

            today_orb = today_df[_bar_times(today_df) < as_of_time]
            if today_orb.empty:
                continue

            prev_close = float(prev_days.iloc[-1]["close"])
            if prev_close <= 0:
                continue

            open_price = float(today_orb.iloc[0]["open"])
            last_close = float(today_orb.iloc[-1]["close"])
            gap_pct = ((open_price - prev_close) / prev_close) * 100.0
            if abs(gap_pct) > max_gap_pct:
                continue

            orb_vol = float(today_orb["volume"].sum())
            prev_dates = prev_days["_date"] if "_date" in prev_days.columns else pd.to_datetime(prev_days["timestamp"]).dt.date
            hist_orb = prev_days[_bar_times(prev_days) < as_of_time]
            if not hist_orb.empty:
                avg_orb_vol = float(
                    hist_orb.groupby(prev_dates.loc[hist_orb.index])["volume"].sum().tail(lookback_days).mean()
                )
            else:
                avg_orb_vol = orb_vol

            rvol = orb_vol / avg_orb_vol if avg_orb_vol > 0 else 0.0
            if rvol < min_rvol:
                continue

            vwap = float(today_orb["vwap"].iloc[-1]) if "vwap" in today_orb.columns else last_close
            if last_close > vwap and last_close >= open_price:
                longs.append(ScreenerCandidate(symbol, "LONG", rvol, gap_pct, orb_vol, last_close, vwap))
            elif last_close < vwap and last_close <= open_price:
                if mis_eligible is None or symbol in mis_eligible:
                    shorts.append(ScreenerCandidate(symbol, "SHORT", rvol, gap_pct, orb_vol, last_close, vwap))

        longs.sort(key=lambda c: c.rvol, reverse=True)
        shorts.sort(key=lambda c: c.rvol, reverse=True)
        return longs[:max_per_side], shorts[:max_per_side]


@register_screener
class TopGapMoversScreener(BaseScreener):
    """Runs once at 09:30 AM; picks strongest gap-up/gap-down movers within band."""

    id = "top_gap_movers"
    name = "Top Gap Movers (09:30)"
    description = "Runs once at 09:30 AM IST. Ranks stocks purely by opening gap % within min/max band."
    default_schedule = ScreenerSchedule(run_time="09:30", frequency="once_daily")

    @classmethod
    def param_schema(cls) -> dict[str, ParamSpec]:
        return {
            "min_gap_pct": ParamSpec("Min Gap (%)", "number", 0.7, min=0.1, max=10.0, step=0.1),
            "max_gap_pct": ParamSpec("Max Gap (%)", "number", 4.0, min=0.5, max=20.0, step=0.5),
            "max_per_side": ParamSpec("Max Stocks / Side", "integer", 10, min=1, max=50, step=1),
        }

    def screen(
        self,
        candles_by_symbol: dict[str, pd.DataFrame],
        trade_date: date,
        as_of_time: time,
        mis_eligible: set[str] | None,
        params: dict[str, Any],
    ) -> tuple[list[ScreenerCandidate], list[ScreenerCandidate]]:
        min_gap_pct = float(params.get("min_gap_pct", 0.7))
        max_gap_pct = float(params.get("max_gap_pct", 4.0))
        max_per_side = int(params.get("max_per_side", 10))

        longs: list[ScreenerCandidate] = []
        shorts: list[ScreenerCandidate] = []

        for symbol, df in candles_by_symbol.items():
            if df.empty:
                continue
            today_df, prev_days = _split_day_and_prev(df, trade_date)
            if today_df.empty or prev_days.empty:
                continue
            today_orb = today_df[_bar_times(today_df) < as_of_time]
            if today_orb.empty:
                continue

            prev_close = float(prev_days.iloc[-1]["close"])
            if prev_close <= 0:
                continue
            open_price = float(today_orb.iloc[0]["open"])
            last_close = float(today_orb.iloc[-1]["close"])
            gap_pct = ((open_price - prev_close) / prev_close) * 100.0
            if not (min_gap_pct <= abs(gap_pct) <= max_gap_pct):
                continue

            orb_vol = float(today_orb["volume"].sum())
            vwap = float(today_orb["vwap"].iloc[-1]) if "vwap" in today_orb.columns else last_close
            if gap_pct > 0 and last_close > vwap:
                longs.append(ScreenerCandidate(symbol, "LONG", 1.0, gap_pct, orb_vol, last_close, vwap))
            elif gap_pct < 0 and last_close < vwap:
                if mis_eligible is None or symbol in mis_eligible:
                    shorts.append(ScreenerCandidate(symbol, "SHORT", 1.0, gap_pct, orb_vol, last_close, vwap))

        longs.sort(key=lambda c: abs(c.gap_pct), reverse=True)
        shorts.sort(key=lambda c: abs(c.gap_pct), reverse=True)
        return longs[:max_per_side], shorts[:max_per_side]


@register_screener
class PeriodicMomentumScreener(BaseScreener):
    """Runs every 30 minutes (09:30-13:00 IST) to refresh shortlist with active momentum."""

    id = "periodic_momentum"
    name = "Periodic Momentum (Every 30m)"
    description = "Re-scans every 30 minutes (09:30–13:00 IST) for surging intraday RVOL + VWAP alignment."
    default_schedule = ScreenerSchedule(
        run_time="09:30",
        frequency="interval",
        interval_minutes=30,
        end_time="13:00",
    )

    @classmethod
    def param_schema(cls) -> dict[str, ParamSpec]:
        return {
            "min_rvol": ParamSpec("Min Cumulative RVOL", "number", 1.4, min=0.5, max=10.0, step=0.1),
            "max_per_side": ParamSpec("Max Stocks / Side", "integer", 10, min=1, max=50, step=1),
            "lookback_days": ParamSpec("RVOL Lookback Days", "integer", 20, min=5, max=60, step=1),
        }

    def screen(
        self,
        candles_by_symbol: dict[str, pd.DataFrame],
        trade_date: date,
        as_of_time: time,
        mis_eligible: set[str] | None,
        params: dict[str, Any],
    ) -> tuple[list[ScreenerCandidate], list[ScreenerCandidate]]:
        min_rvol = float(params.get("min_rvol", 1.4))
        max_per_side = int(params.get("max_per_side", 10))
        lookback_days = int(params.get("lookback_days", 20))

        longs: list[ScreenerCandidate] = []
        shorts: list[ScreenerCandidate] = []

        for symbol, df in candles_by_symbol.items():
            if df.empty:
                continue
            today_df, prev_days = _split_day_and_prev(df, trade_date)
            if today_df.empty or prev_days.empty:
                continue

            today_so_far = today_df[_bar_times(today_df) <= as_of_time]
            if today_so_far.empty:
                continue

            prev_close = float(prev_days.iloc[-1]["close"])
            if prev_close <= 0:
                continue

            open_price = float(today_so_far.iloc[0]["open"])
            last_close = float(today_so_far.iloc[-1]["close"])
            gap_pct = ((open_price - prev_close) / prev_close) * 100.0
            cum_vol = float(today_so_far["volume"].sum())

            prev_dates = prev_days["_date"] if "_date" in prev_days.columns else pd.to_datetime(prev_days["timestamp"]).dt.date
            hist_same_time = prev_days[_bar_times(prev_days) <= as_of_time]
            if not hist_same_time.empty:
                avg_vol = float(
                    hist_same_time.groupby(prev_dates.loc[hist_same_time.index])["volume"]
                    .sum()
                    .tail(lookback_days)
                    .mean()
                )
            else:
                avg_vol = cum_vol

            rvol = cum_vol / avg_vol if avg_vol > 0 else 0.0
            if rvol < min_rvol:
                continue

            vwap = float(today_so_far["vwap"].iloc[-1]) if "vwap" in today_so_far.columns else last_close
            if last_close > vwap:
                longs.append(ScreenerCandidate(symbol, "LONG", rvol, gap_pct, cum_vol, last_close, vwap))
            elif last_close < vwap and (mis_eligible is None or symbol in mis_eligible):
                shorts.append(ScreenerCandidate(symbol, "SHORT", rvol, gap_pct, cum_vol, last_close, vwap))

        longs.sort(key=lambda c: c.rvol, reverse=True)
        shorts.sort(key=lambda c: c.rvol, reverse=True)
        return longs[:max_per_side], shorts[:max_per_side]


@register_screener
class Nr7CompressionScreener(BaseScreener):
    """Finds NR7 volatility-compressed stocks (narrowest range of last 7 days) at 09:30 AM."""

    id = "nr7_compression"
    name = "NR7 Volatility Compression (09:30)"
    description = "Runs @ 09:30 AM. Selects stocks whose yesterday range was the narrowest of the last 7 days + RVOL expansion."
    default_schedule = ScreenerSchedule(run_time="09:30", frequency="once_daily")

    @classmethod
    def param_schema(cls) -> dict[str, ParamSpec]:
        return {
            "min_rvol": ParamSpec("Min Opening RVOL", "number", 1.3, min=0.5, max=10.0, step=0.1),
            "nr_days": ParamSpec("NR Lookback Days", "integer", 7, min=4, max=14, step=1),
            "max_per_side": ParamSpec("Max Stocks / Side", "integer", 10, min=1, max=50, step=1),
        }

    def screen(
        self,
        candles_by_symbol: dict[str, pd.DataFrame],
        trade_date: date,
        as_of_time: time,
        mis_eligible: set[str] | None,
        params: dict[str, Any],
    ) -> tuple[list[ScreenerCandidate], list[ScreenerCandidate]]:
        min_rvol = float(params.get("min_rvol", 1.3))
        nr_days = int(params.get("nr_days", 7))
        max_per_side = int(params.get("max_per_side", 10))

        longs: list[ScreenerCandidate] = []
        shorts: list[ScreenerCandidate] = []

        for symbol, df in candles_by_symbol.items():
            if df.empty:
                continue
            today_df, prev_days = _split_day_and_prev(df, trade_date)
            if today_df.empty or prev_days.empty:
                continue
            today_orb = today_df[_bar_times(today_df) < as_of_time]
            if today_orb.empty:
                continue

            prev_dates = prev_days["_date"] if "_date" in prev_days.columns else pd.to_datetime(prev_days["timestamp"]).dt.date
            daily_stats = prev_days.groupby(prev_dates).agg(
                d_high=("high", "max"), d_low=("low", "min"), d_close=("close", "last")
            ).tail(nr_days)
            if len(daily_stats) < nr_days:
                continue

            ranges = (daily_stats["d_high"] - daily_stats["d_low"]) / daily_stats["d_close"].replace(0, 1)
            if float(ranges.iloc[-1]) > float(ranges.min()) * 1.0001:
                continue

            prev_close = float(daily_stats["d_close"].iloc[-1])
            open_price = float(today_orb.iloc[0]["open"])
            last_close = float(today_orb.iloc[-1]["close"])
            gap_pct = ((open_price - prev_close) / prev_close) * 100.0 if prev_close > 0 else 0.0
            if abs(gap_pct) > 3.0:
                continue

            orb_vol = float(today_orb["volume"].sum())
            hist_orb = prev_days[_bar_times(prev_days) < as_of_time]
            avg_orb_vol = (
                float(hist_orb.groupby(prev_dates.loc[hist_orb.index])["volume"].sum().tail(20).mean())
                if not hist_orb.empty
                else orb_vol
            )
            rvol = orb_vol / avg_orb_vol if avg_orb_vol > 0 else 0.0
            if rvol < min_rvol:
                continue

            vwap = float(today_orb["vwap"].iloc[-1]) if "vwap" in today_orb.columns else last_close
            if last_close >= vwap:
                longs.append(ScreenerCandidate(symbol, "LONG", rvol, gap_pct, orb_vol, last_close, vwap))
            elif mis_eligible is None or symbol in mis_eligible:
                shorts.append(ScreenerCandidate(symbol, "SHORT", rvol, gap_pct, orb_vol, last_close, vwap))

        longs.sort(key=lambda c: c.rvol, reverse=True)
        shorts.sort(key=lambda c: c.rvol, reverse=True)
        return longs[:max_per_side], shorts[:max_per_side]


@register_screener
class LiquidRvolLeadersScreener(BaseScreener):
    """Institutional liquidity filter (>= min daily turnover) + moderate gap + RVOL at 09:30 AM."""

    id = "liquid_rvol_leaders"
    name = "Liquid Institutional Leaders (09:30)"
    description = "Runs @ 09:30 AM. Enforces high avg daily turnover (Cr INR) + RVOL to eliminate noisy small-caps."
    default_schedule = ScreenerSchedule(run_time="09:30", frequency="once_daily")

    @classmethod
    def param_schema(cls) -> dict[str, ParamSpec]:
        return {
            "min_turnover_cr": ParamSpec("Min Avg Turnover (Cr)", "number", 50.0, min=5.0, max=500.0, step=10.0),
            "min_rvol": ParamSpec("Min Opening RVOL", "number", 1.5, min=0.5, max=10.0, step=0.1),
            "max_gap_pct": ParamSpec("Max Opening Gap (%)", "number", 3.0, min=0.5, max=10.0, step=0.5),
            "max_per_side": ParamSpec("Max Stocks / Side", "integer", 10, min=1, max=30, step=1),
        }

    def screen(
        self,
        candles_by_symbol: dict[str, pd.DataFrame],
        trade_date: date,
        as_of_time: time,
        mis_eligible: set[str] | None,
        params: dict[str, Any],
    ) -> tuple[list[ScreenerCandidate], list[ScreenerCandidate]]:
        min_turnover_inr = float(params.get("min_turnover_cr", 50.0)) * 1e7
        min_rvol = float(params.get("min_rvol", 1.5))
        max_gap_pct = float(params.get("max_gap_pct", 3.0))
        max_per_side = int(params.get("max_per_side", 10))

        longs: list[ScreenerCandidate] = []
        shorts: list[ScreenerCandidate] = []

        for symbol, df in candles_by_symbol.items():
            if df.empty:
                continue
            today_df, prev_days = _split_day_and_prev(df, trade_date)
            if today_df.empty or prev_days.empty:
                continue
            today_orb = today_df[_bar_times(today_df) < as_of_time]
            if today_orb.empty:
                continue

            prev_dates = prev_days["_date"] if "_date" in prev_days.columns else pd.to_datetime(prev_days["timestamp"]).dt.date
            recent_20 = prev_days.tail(20 * 75).copy()
            recent_20["_tv"] = recent_20["close"] * recent_20["volume"]
            avg_daily_tv = float(recent_20.groupby(prev_dates.loc[recent_20.index])["_tv"].sum().mean())
            if avg_daily_tv < min_turnover_inr:
                continue

            prev_close = float(prev_days.iloc[-1]["close"])
            open_price = float(today_orb.iloc[0]["open"])
            last_close = float(today_orb.iloc[-1]["close"])
            gap_pct = ((open_price - prev_close) / prev_close) * 100.0 if prev_close > 0 else 0.0
            if abs(gap_pct) > max_gap_pct:
                continue

            orb_vol = float(today_orb["volume"].sum())
            hist_orb = prev_days[_bar_times(prev_days) < as_of_time]
            avg_orb_vol = (
                float(hist_orb.groupby(prev_dates.loc[hist_orb.index])["volume"].sum().tail(20).mean())
                if not hist_orb.empty
                else orb_vol
            )
            rvol = orb_vol / avg_orb_vol if avg_orb_vol > 0 else 0.0
            if rvol < min_rvol:
                continue

            vwap = float(today_orb["vwap"].iloc[-1]) if "vwap" in today_orb.columns else last_close
            if last_close > vwap:
                longs.append(ScreenerCandidate(symbol, "LONG", rvol, gap_pct, orb_vol, last_close, vwap))
            elif last_close < vwap and (mis_eligible is None or symbol in mis_eligible):
                shorts.append(ScreenerCandidate(symbol, "SHORT", rvol, gap_pct, orb_vol, last_close, vwap))

        longs.sort(key=lambda c: c.rvol, reverse=True)
        shorts.sort(key=lambda c: c.rvol, reverse=True)
        return longs[:max_per_side], shorts[:max_per_side]


@register_screener
class Opening30mRvolScreener(BaseScreener):
    """Runs at 09:45 AM IST after 30-min opening range settles to filter out 9:15-9:30 noise."""

    id = "opening_30m_rvol"
    name = "30-Min Opening Range + RVOL (09:45)"
    description = "Runs @ 09:45 AM IST. Waits 30 minutes to let opening institutional auction noise settle."
    default_schedule = ScreenerSchedule(run_time="09:45", frequency="once_daily")

    @classmethod
    def param_schema(cls) -> dict[str, ParamSpec]:
        return {
            "min_rvol": ParamSpec("Min 30m Opening RVOL", "number", 1.5, min=0.5, max=10.0, step=0.1),
            "max_gap_pct": ParamSpec("Max Gap (%)", "number", 3.5, min=0.5, max=15.0, step=0.5),
            "max_per_side": ParamSpec("Max Stocks / Side", "integer", 10, min=1, max=30, step=1),
        }

    def screen(
        self,
        candles_by_symbol: dict[str, pd.DataFrame],
        trade_date: date,
        as_of_time: time,
        mis_eligible: set[str] | None,
        params: dict[str, Any],
    ) -> tuple[list[ScreenerCandidate], list[ScreenerCandidate]]:
        min_rvol = float(params.get("min_rvol", 1.5))
        max_gap_pct = float(params.get("max_gap_pct", 3.5))
        max_per_side = int(params.get("max_per_side", 10))

        longs: list[ScreenerCandidate] = []
        shorts: list[ScreenerCandidate] = []
        for symbol, df in candles_by_symbol.items():
            if df.empty:
                continue
            today_df, prev_days = _split_day_and_prev(df, trade_date)
            if today_df.empty or prev_days.empty:
                continue
            today_30 = today_df[_bar_times(today_df) < as_of_time]
            if today_30.empty:
                continue

            prev_close = float(prev_days.iloc[-1]["close"])
            open_price = float(today_30.iloc[0]["open"])
            last_close = float(today_30.iloc[-1]["close"])
            gap_pct = ((open_price - prev_close) / prev_close) * 100.0 if prev_close > 0 else 0.0
            if abs(gap_pct) > max_gap_pct:
                continue

            vol_30 = float(today_30["volume"].sum())
            prev_dates = prev_days["_date"] if "_date" in prev_days.columns else pd.to_datetime(prev_days["timestamp"]).dt.date
            hist_30 = prev_days[_bar_times(prev_days) < as_of_time]
            avg_30 = (
                float(hist_30.groupby(prev_dates.loc[hist_30.index])["volume"].sum().tail(20).mean())
                if not hist_30.empty
                else vol_30
            )
            rvol = vol_30 / avg_30 if avg_30 > 0 else 0.0
            if rvol < min_rvol:
                continue

            vwap = float(today_30["vwap"].iloc[-1]) if "vwap" in today_30.columns else last_close
            if last_close > vwap:
                longs.append(ScreenerCandidate(symbol, "LONG", rvol, gap_pct, vol_30, last_close, vwap))
            elif last_close < vwap and (mis_eligible is None or symbol in mis_eligible):
                shorts.append(ScreenerCandidate(symbol, "SHORT", rvol, gap_pct, vol_30, last_close, vwap))

        longs.sort(key=lambda c: c.rvol, reverse=True)
        shorts.sort(key=lambda c: c.rvol, reverse=True)
        return longs[:max_per_side], shorts[:max_per_side]


class RangeBoundFadeScreener(BaseScreener):
    """Runs @ 10:00 AM IST; finds high-liquidity, non-trending stocks for mean reversion."""

    id = "range_bound_fade"
    name = "Range-Bound Mean Reversion (10:00)"
    description = "Runs @ 10:00 AM IST. Picks liquid stocks with small opening gaps (<1%) and tight morning range."
    default_schedule = ScreenerSchedule(run_time="10:00", frequency="once_daily")

    @classmethod
    def param_schema(cls) -> dict[str, ParamSpec]:
        return {
            "max_gap_pct": ParamSpec("Max Gap (%)", "number", 1.0, min=0.2, max=3.0, step=0.1),
            "max_range_pct": ParamSpec("Max 45m Range (%)", "number", 1.5, min=0.5, max=4.0, step=0.25),
            "max_per_side": ParamSpec("Max Stocks / Side", "integer", 10, min=1, max=30, step=1),
        }

    def screen(
        self,
        candles_by_symbol: dict[str, pd.DataFrame],
        trade_date: date,
        as_of_time: time,
        mis_eligible: set[str] | None,
        params: dict[str, Any],
    ) -> tuple[list[ScreenerCandidate], list[ScreenerCandidate]]:
        max_gap_pct = float(params.get("max_gap_pct", 1.0))
        max_range_pct = float(params.get("max_range_pct", 1.5))
        max_per_side = int(params.get("max_per_side", 10))

        longs: list[ScreenerCandidate] = []
        shorts: list[ScreenerCandidate] = []
        for symbol, df in candles_by_symbol.items():
            if df.empty:
                continue
            today_df, prev_days = _split_day_and_prev(df, trade_date)
            if today_df.empty or prev_days.empty:
                continue
            morning = today_df[_bar_times(today_df) <= as_of_time]
            if morning.empty:
                continue

            prev_close = float(prev_days.iloc[-1]["close"])
            open_price = float(morning.iloc[0]["open"])
            last_close = float(morning.iloc[-1]["close"])
            gap_pct = ((open_price - prev_close) / prev_close) * 100.0 if prev_close > 0 else 0.0
            if abs(gap_pct) > max_gap_pct:
                continue

            hi, lo = float(morning["high"].max()), float(morning["low"].min())
            rng_pct = ((hi - lo) / last_close) * 100.0 if last_close > 0 else 99.0
            if rng_pct > max_range_pct:
                continue

            vol = float(morning["volume"].sum())
            vwap = float(morning["vwap"].iloc[-1]) if "vwap" in morning.columns else last_close
            # Both sides eligible for mean-reversion fading
            longs.append(ScreenerCandidate(symbol, "LONG", 1.0, gap_pct, vol, last_close, vwap))
            if mis_eligible is None or symbol in mis_eligible:
                shorts.append(ScreenerCandidate(symbol, "SHORT", 1.0, gap_pct, vol, last_close, vwap))

        longs.sort(key=lambda c: c.orb_volume, reverse=True)
        shorts.sort(key=lambda c: c.orb_volume, reverse=True)
        return longs[:max_per_side], shorts[:max_per_side]


@register_screener
class AdxTrendMoversScreener(BaseScreener):
    """Runs @ 09:45 AM; selects stocks with active ADX(14) >= 22 trend + Supertrend + RVOL."""

    id = "adx_trend_movers"
    name = "ADX Trend + Supertrend Movers (09:45)"
    description = "Runs @ 09:45 AM IST. Filters for ADX(14) >= 22 trend strength + Supertrend alignment + RVOL."
    default_schedule = ScreenerSchedule(run_time="09:45", frequency="once_daily")

    @classmethod
    def param_schema(cls) -> dict[str, ParamSpec]:
        return {
            "min_adx": ParamSpec("Min ADX(14)", "number", 22.0, min=10.0, max=45.0, step=2.0),
            "min_rvol": ParamSpec("Min Opening RVOL", "number", 1.5, min=0.5, max=10.0, step=0.1),
            "max_per_side": ParamSpec("Max Stocks / Side", "integer", 10, min=1, max=30, step=1),
        }

    def screen(
        self,
        candles_by_symbol: dict[str, pd.DataFrame],
        trade_date: date,
        as_of_time: time,
        mis_eligible: set[str] | None,
        params: dict[str, Any],
    ) -> tuple[list[ScreenerCandidate], list[ScreenerCandidate]]:
        min_adx = float(params.get("min_adx", 22.0))
        min_rvol = float(params.get("min_rvol", 1.5))
        max_per_side = int(params.get("max_per_side", 10))

        longs: list[ScreenerCandidate] = []
        shorts: list[ScreenerCandidate] = []
        for symbol, df in candles_by_symbol.items():
            if df.empty:
                continue
            today_df, prev_days = _split_day_and_prev(df, trade_date)
            if today_df.empty or prev_days.empty:
                continue
            morning = today_df[_bar_times(today_df) <= as_of_time]
            if morning.empty:
                continue

            last = morning.iloc[-1]
            adx = float(last["adx_14"]) if "adx_14" in morning.columns else 0.0
            st_dir = int(last["supertrend_dir"]) if "supertrend_dir" in morning.columns else 0
            if adx < min_adx:
                continue

            prev_close = float(prev_days.iloc[-1]["close"])
            open_price = float(morning.iloc[0]["open"])
            last_close = float(last["close"])
            gap_pct = ((open_price - prev_close) / prev_close) * 100.0 if prev_close > 0 else 0.0

            vol = float(morning["volume"].sum())
            prev_dates = prev_days["_date"] if "_date" in prev_days.columns else pd.to_datetime(prev_days["timestamp"]).dt.date
            hist_m = prev_days[_bar_times(prev_days) <= as_of_time]
            avg_m = (
                float(hist_m.groupby(prev_dates.loc[hist_m.index])["volume"].sum().tail(20).mean())
                if not hist_m.empty
                else vol
            )
            rvol = vol / avg_m if avg_m > 0 else 0.0
            if rvol < min_rvol:
                continue

            vwap = float(last["vwap"]) if "vwap" in morning.columns else last_close
            if st_dir == 1 and last_close > vwap:
                longs.append(ScreenerCandidate(symbol, "LONG", rvol, gap_pct, vol, last_close, vwap))
            elif st_dir == -1 and last_close < vwap and (mis_eligible is None or symbol in mis_eligible):
                shorts.append(ScreenerCandidate(symbol, "SHORT", rvol, gap_pct, vol, last_close, vwap))

        longs.sort(key=lambda c: c.rvol, reverse=True)
        shorts.sort(key=lambda c: c.rvol, reverse=True)
        return longs[:max_per_side], shorts[:max_per_side]


def _passes_yday_mode(prev: dict[str, float] | None, yday_mode: str) -> bool:
    """Shared yesterday-session filter used by BaseOverBaseScreener and UpmovesScreener."""
    if yday_mode == "off":
        return True
    if prev is None:
        return False
    if yday_mode == "constructive":
        return prev["ret_pct"] >= -0.3 and prev["close_pos"] >= 0.45 and prev["close_gt_vwap_ratio"] >= 0.996
    if yday_mode == "bullish":
        return prev["ret_pct"] >= 0.3 and prev["close_pos"] >= 0.50 and prev["close_gt_vwap_ratio"] >= 1.0
    if yday_mode == "base_near_vwap":
        return prev["ret_pct"] >= -0.5 and prev["aft_rng_pct"] <= 1.8 and prev["close_gt_vwap_ratio"] >= 0.997
    if yday_mode == "yday_morn_spike":
        return prev["morn_spike_pct"] >= 1.5 and prev["ret_pct"] >= 0.0 and prev["close_gt_vwap_ratio"] >= 0.997
    return True


class _CachedDayScreener(BaseScreener):
    """Base helper providing per-symbol day slicing and yesterday summary caching."""

    def __init__(self) -> None:
        self._sym_cache: dict[tuple[int, str, int], dict[str, Any]] = {}

    def _get_symbol_index(self, map_id: int, symbol: str, df: pd.DataFrame) -> dict[str, Any]:
        key = (map_id, symbol, len(df))
        cached = self._sym_cache.get(key)
        if cached is not None:
            return cached

        dates_col = df["_date"].to_numpy() if "_date" in df.columns else pd.to_datetime(df["timestamp"]).dt.date.to_numpy()
        times_col = df["_time"].to_numpy() if "_time" in df.columns else pd.to_datetime(df["timestamp"]).dt.time.to_numpy()
        days: dict[date, pd.DataFrame] = {}
        prev_stats: dict[date, dict[str, float]] = {}

        # Exclude the current session's eventual high: the scan only knows
        # completed daily highs when it runs at noon.
        daily_highs = df.groupby(dates_col, sort=False)["high"].max()
        rolling_high = daily_highs.rolling(252, min_periods=20).max().shift(1)
        high_52w = {
            d: float(value)
            for d, value in rolling_high.items()
            if pd.notna(value) and float(value) > 0
        }

        n = len(df)
        start = 0
        prev_s: dict[str, float] | None = None
        while start < n:
            d = dates_col[start]
            end = start + 1
            while end < n and dates_col[end] == d:
                end += 1
            sub = df.iloc[start:end]
            days[d] = sub

            op = float(sub["open"].iloc[0])
            hi = float(sub["high"].max())
            lo = float(sub["low"].min())
            cl = float(sub["close"].iloc[-1])
            vw = float(sub["vwap"].iloc[-1]) if "vwap" in sub.columns else cl
            rng = max(0.01, hi - lo)
            t_arr = times_col[start:end]
            aft = sub[t_arr >= time(11, 30)]
            aft_rng_pct = ((float(aft["high"].max()) - float(aft["low"].min())) / cl * 100.0) if (not aft.empty and cl > 0) else 99.0
            morn = sub[t_arr <= time(10, 45)]
            morn_spike = ((float(morn["high"].max()) - op) / op * 100.0) if (not morn.empty and op > 0) else 0.0

            cur_s = {
                "close": cl,
                "ret_pct": ((cl - op) / op * 100.0) if op > 0 else 0.0,
                "green": cl > op,
                "ret_vs_prev_close_pct": (
                    ((cl - prev_s["close"]) / prev_s["close"] * 100.0)
                    if prev_s is not None and prev_s["close"] > 0
                    else 0.0
                ),
                "close_pos": (cl - lo) / rng,
                "close_gt_vwap_ratio": (cl / vw) if vw > 0 else 1.0,
                "aft_rng_pct": aft_rng_pct,
                "morn_spike_pct": morn_spike,
            }
            if prev_s is not None:
                prev_stats[d] = prev_s
            prev_s = cur_s
            start = end

        entry = {"days": days, "prev": prev_stats, "high_52w": high_52w}
        if len(self._sym_cache) > 2000:
            self._sym_cache.clear()
        self._sym_cache[key] = entry
        return entry


@register_screener
class BaseOverBaseScreener(_CachedDayScreener):
    """Long-only afternoon scanner for morning spike -> VWAP/50-EMA Base-2 consolidation + RS vs Nifty."""

    id = "base_over_base"
    name = "Base over Base (VWAP + 50 EMA)"
    description = (
        "Scans 11:00-14:30 every 15m for Longs showing morning impulse, quiet pullback holding near "
        "VWAP / 50 EMA (Base 2 over Base 1), and relative strength beating Nifty."
    )
    default_schedule = ScreenerSchedule(
        run_time="11:00",
        frequency="interval",
        interval_minutes=15,
        end_time="14:30",
    )

    @classmethod
    def param_schema(cls) -> dict[str, ParamSpec]:
        return {
            "yday_mode": ParamSpec(
                "Yesterday Pattern",
                "select",
                "off",
                options=["off", "constructive", "bullish", "base_near_vwap", "yday_morn_spike"],
            ),
            "min_morning_spike_pct": ParamSpec("Min Morning Spike %", "number", 1.5, min=0.5, max=10.0, step=0.25),
            "max_retrace_pct": ParamSpec("Max Pullback Retrace %", "number", 65.0, min=20.0, max=90.0, step=5.0),
            "max_vwap_band_pct": ParamSpec("Max Dist from VWAP %", "number", 1.2, min=0.2, max=5.0, step=0.2),
            "min_rs_nifty_pct": ParamSpec("Min RS vs Nifty % (0=Off)", "number", 0.5, min=-2.0, max=5.0, step=0.25),
            "require_vol_dryup": ParamSpec("Pullback Vol Dry-Up (1=On,0=Off)", "integer", 1, min=0, max=1, step=1),
            "top_n": ParamSpec("Top Long Candidates (0=All)", "integer", 20, min=0, max=100, step=5),
        }

    def screen(
        self,
        candles_by_symbol: dict[str, pd.DataFrame],
        trade_date: date,
        as_of_time: time,
        mis_eligible: set[str] | None,
        params: dict[str, Any],
    ) -> tuple[list[ScreenerCandidate], list[ScreenerCandidate]]:
        yday_mode = str(params.get("yday_mode", "off"))
        min_spike_pct = float(params.get("min_morning_spike_pct", 1.5))
        max_retrace = float(params.get("max_retrace_pct", 65.0)) / 100.0
        max_vwap_band = float(params.get("max_vwap_band_pct", 1.2))
        min_rs_pct = float(params.get("min_rs_nifty_pct", 0.5))
        require_vol_dryup = bool(int(params.get("require_vol_dryup", 1)))
        top_n = int(params.get("top_n", 20))

        map_id = id(candles_by_symbol)
        longs: list[ScreenerCandidate] = []

        for symbol, df in candles_by_symbol.items():
            if df.empty or (mis_eligible is not None and symbol not in mis_eligible):
                continue
            s_idx = self._get_symbol_index(map_id, symbol, df)
            day_df = s_idx["days"].get(trade_date)
            if day_df is None or day_df.empty:
                continue

            day_times = day_df["_time"] if "_time" in day_df.columns else pd.to_datetime(day_df["timestamp"]).dt.time
            sub = day_df[day_times <= as_of_time]
            if len(sub) < 18:
                continue

            last = sub.iloc[-1]
            close_now = float(last["close"])
            if close_now < 50.0:
                continue

            prev = s_idx["prev"].get(trade_date)
            if not _passes_yday_mode(prev, yday_mode):
                continue

            sub_times = sub["_time"] if "_time" in sub.columns else pd.to_datetime(sub["timestamp"]).dt.time
            morn = sub[sub_times <= time(10, 45)]
            if len(morn) < 8 or len(sub) - len(morn) < 3:
                continue

            day_open = float(sub["open"].iloc[0])
            morn_highs = morn["high"].to_numpy()
            morn_lows = morn["low"].to_numpy()
            mh_pos = int(morn_highs.argmax())
            ml_pos = int(morn_lows.argmin())
            morn_high = float(morn_highs[mh_pos])
            morn_low = float(morn_lows[ml_pos])

            spike_base = min(day_open, morn_low)
            spike_pct = ((morn_high - spike_base) / spike_base * 100.0) if spike_base > 0 else 0.0
            if spike_pct < min_spike_pct:
                continue
            if mh_pos < ml_pos and ((float(morn["close"].iloc[-1]) - day_open) / day_open * 100.0) < 0.5:
                continue

            post_start = mh_pos + 1
            if len(sub) - post_start < 4:
                continue
            pull_low = float(sub["low"].iloc[post_start:].min())
            retrace = (morn_high - pull_low) / (morn_high - spike_base) if morn_high > spike_base else 1.0
            if retrace > max_retrace:
                continue

            vwap_now = float(last["vwap"]) if "vwap" in sub.columns else close_now
            ema50_now = float(last["ema_50"]) if "ema_50" in sub.columns else vwap_now
            support_ref = min(vwap_now, ema50_now)
            if close_now < support_ref * 0.994:
                continue
            dist_vwap = abs(close_now - vwap_now) / vwap_now * 100.0 if vwap_now > 0 else 99.0
            if dist_vwap > max_vwap_band and close_now < vwap_now:
                continue

            if require_vol_dryup:
                morn_vol = float(morn["volume"].mean())
                base_slice = sub["volume"].iloc[post_start:-1] if len(sub) - post_start > 1 else sub["volume"].iloc[post_start:]
                base_vol = float(base_slice.mean()) if not base_slice.empty else morn_vol
                if morn_vol > 0 and base_vol > morn_vol * 0.95:
                    continue

            prev_close = prev["close"] if prev is not None else day_open
            intraday_ret = ((close_now - day_open) / day_open * 100.0) if day_open > 0 else 0.0
            day_ret = ((close_now - prev_close) / prev_close * 100.0) if prev_close > 0 else intraday_ret
            nifty_ret = float(last["nifty_day_ret_pct"]) if ("nifty_day_ret_pct" in sub.columns and pd.notna(last["nifty_day_ret_pct"])) else 0.0
            rs_vs_nifty = day_ret - nifty_ret
            if rs_vs_nifty < min_rs_pct or intraday_ret < 0.2:
                continue

            gap_pct = ((day_open - prev_close) / prev_close * 100.0) if prev_close > 0 else 0.0
            morn_total_vol = float(morn["volume"].sum())
            score = rs_vs_nifty + (1.0 - retrace) * 2.0 + max(0.0, 1.5 - dist_vwap)
            longs.append(
                ScreenerCandidate(
                    symbol=symbol,
                    side="LONG",
                    rvol=round(score, 3),
                    gap_pct=round(gap_pct, 2),
                    orb_volume=round(morn_total_vol, 0),
                    last_close=round(close_now, 2),
                    vwap=round(vwap_now, 2),
                )
            )

        longs.sort(key=lambda c: c.rvol, reverse=True)
        return (longs[:top_n] if top_n > 0 else longs), []


@register_screener
class UpmovesScreener(_CachedDayScreener):
    """Simple Long-only scanner: strong upward move -> pullback -> sustain between opening 5m candle & daily high."""

    id = "upmoves"
    name = "Upmoves"
    description = (
        "Finds stocks with a strong upward move followed by a pullback that sustains between "
        "the 5-min opening candle and the intraday high."
    )
    default_schedule = ScreenerSchedule(
        run_time="12:00",
        frequency="interval",
        interval_minutes=15,
        end_time="14:45",
    )

    @classmethod
    def param_schema(cls) -> dict[str, ParamSpec]:
        return {
            "yday_mode": ParamSpec(
                "Yesterday Pattern",
                "select",
                "off",
                options=["off", "constructive", "bullish", "base_near_vwap", "yday_morn_spike"],
            ),
            "top_n": ParamSpec("Top Candidates (0=All)", "integer", 20, min=0, max=100, step=5),
        }

    def screen(
        self,
        candles_by_symbol: dict[str, pd.DataFrame],
        trade_date: date,
        as_of_time: time,
        mis_eligible: set[str] | None,
        params: dict[str, Any],
    ) -> tuple[list[ScreenerCandidate], list[ScreenerCandidate]]:
        yday_mode = str(params.get("yday_mode", "off"))
        top_n = int(params.get("top_n", 20))
        map_id = id(candles_by_symbol)
        longs: list[ScreenerCandidate] = []

        for symbol, df in candles_by_symbol.items():
            if df.empty or (mis_eligible is not None and symbol not in mis_eligible):
                continue
            s_idx = self._get_symbol_index(map_id, symbol, df)
            day_df = s_idx["days"].get(trade_date)
            if day_df is None or day_df.empty:
                continue

            day_times = day_df["_time"] if "_time" in day_df.columns else pd.to_datetime(day_df["timestamp"]).dt.time
            sub = day_df[day_times <= as_of_time]
            if len(sub) < 12:
                continue

            prev = s_idx["prev"].get(trade_date)
            if not _passes_yday_mode(prev, yday_mode):
                continue

            close_now = float(sub["close"].iloc[-1])
            open_5m_low = float(sub["low"].iloc[0])
            open_5m_high = float(sub["high"].iloc[0])
            highs = sub["high"].to_numpy()
            lows = sub["low"].to_numpy()
            dh_pos = int(highs.argmax())
            day_high = float(highs[dh_pos])

            # 1. Good upward move before pulling back (moved >= 1.0% and cleared 5m opening candle high)
            if dh_pos < 2 or len(sub) - 1 - dh_pos < 2 or day_high <= open_5m_high:
                continue
            pre_low = float(lows[: dh_pos + 1].min())
            upmove_pct = ((day_high - pre_low) / pre_low * 100.0) if pre_low > 0 else 0.0
            if upmove_pct < 1.0:
                continue

            # 2. Pullback after daily high & sustain between 5-min opening candle low and daily high
            pull_low = float(lows[dh_pos + 1 :].min())
            if pull_low >= day_high * 0.997:
                continue
            if pull_low < open_5m_low or close_now < open_5m_low or close_now > day_high:
                continue

            day_open = float(sub["open"].iloc[0])
            prev_close = prev["close"] if prev is not None else day_open
            gap_pct = ((day_open - prev_close) / prev_close * 100.0) if prev_close > 0 else 0.0
            vwap_now = float(sub["vwap"].iloc[-1]) if "vwap" in sub.columns else close_now
            longs.append(
                ScreenerCandidate(
                    symbol=symbol,
                    side="LONG",
                    rvol=round(upmove_pct, 3),
                    gap_pct=round(gap_pct, 2),
                    orb_volume=round(float(sub["volume"].sum()), 0),
                    last_close=round(close_now, 2),
                    vwap=round(vwap_now, 2),
                )
            )

        longs.sort(key=lambda c: c.rvol, reverse=True)
        return (longs[:top_n] if top_n > 0 else longs), []


@register_screener
class EmaCrossMoversScreener(_CachedDayScreener):
    """Bi-directional 09:30 scanner for high-RVOL, trending MIS stocks suited to 9/50 EMA crossovers."""

    id = "ema_cross_movers"
    name = "EMA Crossover Trend Movers (09:30)"
    description = (
        "Selects liquid MIS stocks at 09:30 AM with strong opening RVOL, ADX trend strength, and "
        "wide opening range for two-sided 9/50 EMA crossover & reversal trading."
    )
    default_schedule = ScreenerSchedule(run_time="09:30", frequency="once_daily")

    @classmethod
    def param_schema(cls) -> dict[str, ParamSpec]:
        return {
            "min_rvol": ParamSpec("Min Opening RVOL", "number", 1.5, min=0.5, max=10.0, step=0.25),
            "min_adx": ParamSpec("Min ADX(14)", "number", 18.0, min=0.0, max=45.0, step=2.0),
            "min_orb_pct": ParamSpec("Min 15m Range %", "number", 0.6, min=0.1, max=5.0, step=0.1),
            "top_n": ParamSpec("Top Candidates (0=All)", "integer", 15, min=0, max=100, step=5),
        }

    def screen(
        self,
        candles_by_symbol: dict[str, pd.DataFrame],
        trade_date: date,
        as_of_time: time,
        mis_eligible: set[str] | None,
        params: dict[str, Any],
    ) -> tuple[list[ScreenerCandidate], list[ScreenerCandidate]]:
        min_rvol = float(params.get("min_rvol", 1.5))
        min_adx = float(params.get("min_adx", 18.0))
        min_orb_pct = float(params.get("min_orb_pct", 0.6))
        top_n = int(params.get("top_n", 15))

        map_id = id(candles_by_symbol)
        cands: list[ScreenerCandidate] = []
        for symbol, df in candles_by_symbol.items():
            if df.empty or (mis_eligible is not None and symbol not in mis_eligible):
                continue
            s_idx = self._get_symbol_index(map_id, symbol, df)
            day_df = s_idx["days"].get(trade_date)
            if day_df is None or day_df.empty:
                continue

            day_times = day_df["_time"] if "_time" in day_df.columns else pd.to_datetime(day_df["timestamp"]).dt.time
            morning = day_df[day_times <= as_of_time]
            if len(morning) < 3:
                continue

            last = morning.iloc[-1]
            last_close = float(last["close"])
            if last_close < 100.0:
                continue

            adx = float(last["adx_14"]) if "adx_14" in morning.columns else 0.0
            if adx < min_adx:
                continue

            orh = float(morning["high"].max())
            orl = float(morning["low"].min())
            or_mid = (orh + orl) / 2.0
            orb_pct = ((orh - orl) / or_mid * 100.0) if or_mid > 0 else 0.0
            if orb_pct < min_orb_pct:
                continue

            # Compare opening volume against prior 20 sessions' morning volume
            morn_vol = float(morning["volume"].sum())
            prev_days_map = s_idx["days"]
            hist_vols: list[float] = []
            for d_k, d_df in prev_days_map.items():
                if d_k >= trade_date:
                    continue
                dt_k = d_df["_time"] if "_time" in d_df.columns else pd.to_datetime(d_df["timestamp"]).dt.time
                hm = d_df[dt_k <= as_of_time]
                if not hm.empty:
                    hist_vols.append(float(hm["volume"].sum()))
            hist_vols = hist_vols[-20:]
            avg_morn_vol = (sum(hist_vols) / len(hist_vols)) if hist_vols else morn_vol
            rvol = (morn_vol / avg_morn_vol) if avg_morn_vol > 0 else 1.0
            if rvol < min_rvol:
                continue

            prev = s_idx["prev"].get(trade_date)
            prev_close = prev["close"] if prev is not None else float(morning["open"].iloc[0])
            gap_pct = ((float(morning["open"].iloc[0]) - prev_close) / prev_close * 100.0) if prev_close > 0 else 0.0
            vwap_now = float(last["vwap"]) if "vwap" in morning.columns else last_close
            cands.append(
                ScreenerCandidate(
                    symbol=symbol,
                    side="LONG",
                    rvol=round(rvol, 3),
                    gap_pct=round(gap_pct, 2),
                    orb_volume=round(morn_vol, 0),
                    last_close=round(last_close, 2),
                    vwap=round(vwap_now, 2),
                )
            )

        cands.sort(key=lambda c: c.rvol, reverse=True)
        top = cands[:top_n] if top_n > 0 else cands
        # Emit in both lists so BacktestEngine allows LONG <-> SHORT reversals
        shorts = [
            ScreenerCandidate(c.symbol, "SHORT", c.rvol, c.gap_pct, c.orb_volume, c.last_close, c.vwap)
            for c in top
        ]
        return top, shorts


@register_screener
class SwingMorningTopGainersScreener(_CachedDayScreener):
    """12:00 IST swing scan: yesterday's strong green close + today's top gainers."""

    id = "swing_morning_top_gainers"
    name = "Morning Top-20 Gainers (12:00)"
    description = (
        "At 12:00 IST, ranks the selected universe by today's gain, then keeps stocks "
        "with a green yesterday up at least 1.5% and today's price at least 1.5% above today's open."
    )
    mode = "swing"
    engine_kind = "intraday_swing"
    default_schedule = ScreenerSchedule(run_time="12:00", frequency="once_daily")

    @classmethod
    def param_schema(cls) -> dict[str, ParamSpec]:
        return {
            "min_prev_day_gain_pct": ParamSpec(
                "Min Yesterday Close Gain (%)", "number", 1.5, min=0.1, max=20.0, step=0.1
            ),
            "min_morning_gain_pct": ParamSpec(
                "Min Current Gain Above Day Open (%)", "number", 1.5, min=0.1, max=20.0, step=0.1
            ),
            "top_n": ParamSpec("Top Gainers Across Universe", "integer", 20, min=1, max=100, step=1),
            "within_15pct_52w_high": ParamSpec(
                "Within 15% of 52-Week High", "boolean", True
            ),
        }

    def screen(
        self,
        candles_by_symbol: dict[str, pd.DataFrame],
        trade_date: date,
        as_of_time: time,
        mis_eligible: set[str] | None,
        params: dict[str, Any],
    ) -> tuple[list[ScreenerCandidate], list[ScreenerCandidate]]:
        min_prev_gain = float(params.get("min_prev_day_gain_pct", 1.5))
        min_morning_gain = float(params.get("min_morning_gain_pct", 1.5))
        top_n = max(1, int(params.get("top_n", 20)))
        within_15pct_52w_high = bool(params.get("within_15pct_52w_high", False))

        # Rank all symbols first. The yesterday and morning filters are applied
        # only after the top-N snapshot has been established.
        ranked: list[tuple[float, dict[str, Any]]] = []
        map_id = id(candles_by_symbol)
        for symbol, df in candles_by_symbol.items():
            if df.empty or (mis_eligible is not None and symbol not in mis_eligible):
                continue
            indexed = self._get_symbol_index(map_id, symbol, df)
            day_df = indexed["days"].get(trade_date)
            prev = indexed["prev"].get(trade_date)
            if day_df is None or day_df.empty or prev is None or prev["close"] <= 0:
                continue

            times = day_df["_time"] if "_time" in day_df.columns else pd.to_datetime(day_df["timestamp"]).dt.time
            sub = day_df[times <= as_of_time]
            if sub.empty:
                continue
            day_open = float(day_df["open"].iloc[0])
            current_price = float(sub["close"].iloc[-1])
            day_gain_pct = ((current_price - prev["close"]) / prev["close"]) * 100.0
            morning_gain_pct = ((current_price - day_open) / day_open) * 100.0 if day_open > 0 else 0.0
            vwap = float(sub["vwap"].iloc[-1]) if "vwap" in sub.columns else current_price
            ranked.append(
                (
                    day_gain_pct,
                    {
                        "symbol": symbol,
                        "prev": prev,
                        "morning_gain_pct": morning_gain_pct,
                        "day_gain_pct": day_gain_pct,
                        "day_open": day_open,
                        "current_price": current_price,
                        "vwap": vwap,
                        "gap_pct": ((day_open - prev["close"]) / prev["close"]) * 100.0,
                        "volume": float(sub["volume"].sum()),
                    },
                )
            )

        ranked.sort(key=lambda item: item[0], reverse=True)
        longs: list[ScreenerCandidate] = []
        for _, item in ranked[:top_n]:
            prev = item["prev"]
            if within_15pct_52w_high:
                symbol_index = self._get_symbol_index(map_id, item["symbol"], candles_by_symbol[item["symbol"]])
                prior_52w_high = symbol_index["high_52w"].get(trade_date)
                if prior_52w_high is None or item["current_price"] < prior_52w_high * 0.85:
                    continue
            if not bool(prev.get("green", False)):
                continue
            if float(prev.get("ret_vs_prev_close_pct", 0.0)) < min_prev_gain:
                continue
            if item["current_price"] <= item["day_open"] or item["morning_gain_pct"] < min_morning_gain:
                continue
            longs.append(
                ScreenerCandidate(
                    symbol=item["symbol"],
                    side="LONG",
                    rvol=round(item["day_gain_pct"], 3),
                    gap_pct=round(item["gap_pct"], 2),
                    orb_volume=round(item["volume"], 0),
                    last_close=round(item["current_price"], 2),
                    vwap=round(item["vwap"], 2),
                )
            )
        return longs, []
