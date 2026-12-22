"""Standalone screener runner for inspecting day-by-day filtered stocks without trade execution."""

from __future__ import annotations

from collections.abc import Callable
from datetime import date, time
from typing import Any

import pandas as pd

from backtesting.engine import _schedule_times, prepare_candles
from backtesting.swing_engine import prepare_daily_candles
from data.universe import is_index_symbol
from screeners import get_screener


def run_screener_scan(
    screener_id: str,
    candles_by_symbol: dict[str, pd.DataFrame],
    trade_mode: str = "intraday",
    screener_params: dict[str, Any] | None = None,
    mis_eligible: set[str] | None = None,
    lookback_days: int | None = None,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """Run a screener day-by-day over historical candles and return per-day hits (no entries/exits)."""
    screener = get_screener(screener_id)
    params = {**screener.default_params(), **(screener_params or {})}

    if trade_mode == "swing" and getattr(screener, "engine_kind", "daily_swing") == "daily_swing":
        prepared, _, eval_dates = prepare_daily_candles(
            candles_by_symbol=candles_by_symbol,
            lookback_days=lookback_days,
            progress_callback=progress_callback,
        )
        scan_times = [time(15, 30)]
        mis_filter = None
    else:
        prepared, eval_dates = prepare_candles(
            candles_by_symbol=candles_by_symbol,
            lookback_days=lookback_days,
            progress_callback=progress_callback,
        )
        scan_times = _schedule_times(screener.default_schedule)
        mis_filter = mis_eligible

    if not eval_dates:
        return {
            "screener_id": screener.id,
            "screener_name": screener.name,
            "trade_mode": trade_mode,
            "schedule": {
                "run_time": screener.default_schedule.run_time,
                "frequency": screener.default_schedule.frequency,
                "interval_minutes": screener.default_schedule.interval_minutes,
                "end_time": screener.default_schedule.end_time,
            },
            "summary": {
                "trading_days": 0,
                "days_with_hits": 0,
                "total_unique_stocks": 0,
                "total_triggers": 0,
                "avg_stocks_per_day": 0.0,
            },
            "days": [],
        }

    equity_candles = {k: v for k, v in prepared.items() if not is_index_symbol(k)}
    total_days = len(eval_dates)
    days_out: list[dict[str, Any]] = []
    total_unique_sum = 0
    total_triggers_sum = 0
    days_with_hits = 0

    for day_idx, trade_date in enumerate(eval_dates, start=1):
        if progress_callback is not None:
            progress_callback(day_idx, total_days, f"Scanning {trade_date} ({day_idx}/{total_days} days)")

        day_hits: list[dict[str, Any]] = []
        unique_syms: set[str] = set()
        for scan_t in scan_times:
            longs, shorts = screener.screen(
                candles_by_symbol=equity_candles,
                trade_date=trade_date,
                as_of_time=scan_t,
                mis_eligible=mis_filter,
                params=params,
            )
            t_str = scan_t.strftime("%H:%M")
            for cand in [*longs, *shorts]:
                unique_syms.add(cand.symbol)
                day_hits.append(
                    {
                        "time": t_str,
                        "symbol": cand.symbol,
                        "side": cand.side,
                        "price": round(float(cand.last_close), 2),
                        "vwap": round(float(cand.vwap), 2),
                        "gap_pct": round(float(cand.gap_pct), 2),
                        "score": round(float(cand.rvol), 3),
                    }
                )

        if unique_syms:
            days_with_hits += 1
        total_unique_sum += len(unique_syms)
        total_triggers_sum += len(day_hits)
        days_out.append(
            {
                "date": str(trade_date),
                "unique_stocks": len(unique_syms),
                "total_triggers": len(day_hits),
                "hits": day_hits,
            }
        )

    days_out.reverse()  # Newest trading date first
    avg_per_day = round(total_unique_sum / total_days, 2) if total_days > 0 else 0.0

    return {
        "screener_id": screener.id,
        "screener_name": screener.name,
        "trade_mode": trade_mode,
        "schedule": {
            "run_time": screener.default_schedule.run_time,
            "frequency": screener.default_schedule.frequency,
            "interval_minutes": screener.default_schedule.interval_minutes,
            "end_time": screener.default_schedule.end_time,
        },
        "summary": {
            "trading_days": total_days,
            "days_with_hits": days_with_hits,
            "total_unique_stocks": total_unique_sum,
            "total_triggers": total_triggers_sum,
            "avg_stocks_per_day": avg_per_day,
        },
        "days": days_out,
    }
