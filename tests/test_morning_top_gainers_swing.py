from __future__ import annotations

from datetime import date, datetime, time, timedelta

import pandas as pd

from backtesting.engine import BacktestEngine, prepare_candles
from common.config import Settings
from common.time_utils import IST
from screeners import get_screener
from strategies import get_strategy


def _make_intraday(symbol: str, days: list[tuple[date, float, float, float, float]]) -> pd.DataFrame:
    """Build 5m candles: date, day-open, day-close, low, 12:00/current close."""
    rows: list[dict[str, object]] = []
    for d, day_open, day_close, day_low, noon_close in days:
        current = datetime.combine(d, time(9, 15), tzinfo=IST)
        for idx in range(75):
            close = noon_close if idx <= 33 else day_close
            low = day_low if idx <= 33 else max(day_low + 1.0, min(day_open, close) - 0.5)
            rows.append(
                {
                    "timestamp": current,
                    "open": day_open,
                    "high": max(day_open, close) + 0.5,
                    "low": low,
                    "close": close,
                    "volume": 1_000,
                }
            )
            current += timedelta(minutes=5)
    return pd.DataFrame(rows)


def test_swing_morning_top_gainers_ranks_before_filters() -> None:
    d1, d2, d3 = date(2026, 12, 1), date(2026, 12, 2), date(2026, 12, 3)
    winner = _make_intraday(
        "NSE:WIN-EQ",
        [(d1, 100, 100, 99, 100), (d2, 100, 102, 99, 102), (d3, 102, 102, 100, 104)],
    )
    top_but_bad_yesterday = _make_intraday(
        "NSE:BAD-EQ",
        [(d1, 100, 100, 99, 100), (d2, 100, 101, 99, 101), (d3, 101, 101, 100, 106)],
    )

    prepared, _ = prepare_candles({"NSE:WIN-EQ": winner, "NSE:BAD-EQ": top_but_bad_yesterday})
    screener = get_screener("swing_morning_top_gainers")
    longs, shorts = screener.screen(
        prepared,
        d3,
        time(12, 0),
        None,
        {"min_prev_day_gain_pct": 1.5, "min_morning_gain_pct": 1.5, "top_n": 2},
    )

    assert [c.symbol for c in longs] == ["NSE:WIN-EQ"]
    assert shorts == []
    assert longs[0].rvol > 0


def test_swing_top_gainer_entry_uses_next_bar_open_and_fixed_day_low() -> None:
    d1, d2, d3 = date(2026, 12, 1), date(2026, 12, 2), date(2026, 12, 3)
    raw = _make_intraday(
        "NSE:WIN-EQ",
        [(d1, 100, 100, 99, 100), (d2, 100, 102, 99, 102), (d3, 102, 102, 100, 104)],
    )
    prepared, _ = prepare_candles({"NSE:WIN-EQ": raw})
    day = prepared["NSE:WIN-EQ"][prepared["NSE:WIN-EQ"]["_date"] == d3].reset_index(drop=True)
    strategy = get_strategy("swing_morning_top_gainer_hold")
    entry_idx = int(day.index[day["_time"] == time(12, 5)][0])
    signal = strategy.evaluate_entry("NSE:WIN-EQ", day, entry_idx, "LONG", strategy.default_params())

    assert signal is not None
    assert signal.entry_price == 102.0
    assert signal.stop_loss == 100.0
    assert signal.target_price == signal.entry_price


def test_intraday_swing_exits_on_later_of_session_count_and_exit_time() -> None:
    dates = [date(2026, 12, i) for i in range(1, 6)]
    candles = {
        "NSE:WIN-EQ": _make_intraday(
            "NSE:WIN-EQ",
            [
                (dates[0], 100, 100, 99, 100),
                (dates[1], 100, 102, 99, 102),
                (dates[2], 102, 102, 100, 104),
                (dates[3], 104, 105, 103, 105),
                (dates[4], 105, 108, 104, 108),
            ],
        )
    }
    settings = Settings(
        trade_mode="swing",
        screener_id="swing_morning_top_gainers",
        screener_params={"top_n": 20},
        strategy_id="swing_morning_top_gainer_hold",
        strategy_params={"entry_time_hhmm": 1205, "exit_after_sessions": 2, "exit_time_hhmm": 1400},
        total_capital=100_000.0,
        risk_per_trade_pct=0.005,
        max_open_positions=5,
        max_trades_per_day=3,
        max_hold_days=0,
        trail_sl_enabled=False,
        nifty_regime_enabled=False,
    )

    trades, _ = BacktestEngine(settings).run(candles, lookback_days=5)

    assert len(trades) == 1
    trade = trades.iloc[0]
    assert trade["entry_time"].time() == time(12, 5)
    assert trade["exit_time"].date() == dates[4]
    assert trade["exit_time"].time() == time(14, 0)
    assert trade["exit_reason"] == "TIME_EXIT"
