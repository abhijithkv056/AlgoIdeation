"""Tests for Base over Base Screener, VWAP Breakout Strategy (1:3 RR), intraday EMA 50, and Nifty features."""

from __future__ import annotations

from datetime import date, datetime, time, timedelta
from pathlib import Path
import tempfile

import pandas as pd

from backtesting.engine import BacktestEngine, prepare_candles
from common.config import Settings
from common.notifier import TelegramNotifier
from data.universe import NIFTY50_INDEX_SYMBOL
from live.order_manager import OrderManager, TradeJournal
from screeners import get_screener
from strategies import get_strategy
from strategies.base import TradeSignal
from strategies.indicators import add_intraday_atr, add_intraday_emas, add_intraday_vwap, attach_nifty_intraday_features
from strategies.stop_loss import resolve_initial_stop_loss


def _build_two_day_5m(
    symbol: str,
    day1: date,
    day2: date,
    nifty: bool = False,
    weak_afternoon: bool = False,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for day_idx, d in enumerate([day1, day2]):
        cur_dt = datetime.combine(d, time(9, 15))
        for bar in range(75):  # 09:15 -> 15:25
            if nifty:
                price = 25000.0 + day_idx * 40.0 + bar * 0.6
                vol = 0
                hi, lo, op, cl = price + 2.0, price - 4.0, price - 2.0, price + 1.0
            elif day_idx == 0:
                # Day 1: constructive upward close above VWAP
                price = 1000.0 + bar * 0.25
                op, cl, hi, lo, vol = price - 0.5, price, price + 1.5, price - 1.5, 1000
            else:
                if bar < 12:  # 09:15 - 10:10 sharp +3% morning impulse (1020 -> 1052)
                    price = 1020.0 + bar * 2.8
                    op, cl, hi, lo, vol = price - 1.5, price + 1.0, price + 2.0, price - 1.5, 5000
                elif bar < 30:  # 10:15 - 11:40 gentle dry-volume pullback into ~1038 (near VWAP/EMA50)
                    price = 1050.0 - (bar - 12) * (0.7 if not weak_afternoon else 3.0)
                    op, cl, hi, lo, vol = price + 0.5, price, price + 1.0, price - 1.0, 1200
                elif bar == 30:  # 11:45 Base-2 breakout/reclaim bar with volume surge
                    base = 1038.0 if not weak_afternoon else 995.0
                    op, cl, hi, lo, vol = base, base + 7.0, base + 7.5, base - 0.5, 4500
                else:  # Follow through to hit +3R
                    base = 1045.0 if not weak_afternoon else 995.0
                    price = base + (bar - 30) * (1.4 if not weak_afternoon else -0.5)
                    op, cl, hi, lo, vol = price - 0.5, price, price + 1.0, price - 0.5, 1500
            rows.append(
                {
                    "timestamp": cur_dt,
                    "open": round(op, 2),
                    "high": round(hi, 2),
                    "low": round(lo, 2),
                    "close": round(cl, 2),
                    "volume": vol,
                }
            )
            cur_dt += timedelta(minutes=5)
    return pd.DataFrame(rows)


def test_intraday_ema50_and_nifty_attachment() -> None:
    d1, d2 = date(2026, 12, 3), date(2026, 12, 4)
    candles = {
        "NSE:LTTS-EQ": _build_two_day_5m("NSE:LTTS-EQ", d1, d2),
        NIFTY50_INDEX_SYMBOL: _build_two_day_5m(NIFTY50_INDEX_SYMBOL, d1, d2, nifty=True),
    }
    prepared, eval_dates = prepare_candles(candles)
    assert eval_dates == [d1, d2]
    eq = prepared["NSE:LTTS-EQ"]
    assert "ema_50" in eq.columns
    assert "nifty_close" in eq.columns
    assert "nifty_vwap" in eq.columns
    assert "nifty_ema_50" in eq.columns
    assert "nifty_day_ret_pct" in eq.columns
    assert eq["nifty_close"].notna().all()


def test_base_over_base_screener_and_strategy_e2e() -> None:
    d1, d2 = date(2026, 12, 3), date(2026, 12, 4)
    candles = {
        "NSE:WIN-EQ": _build_two_day_5m("NSE:WIN-EQ", d1, d2, weak_afternoon=False),
        "NSE:WEAK-EQ": _build_two_day_5m("NSE:WEAK-EQ", d1, d2, weak_afternoon=True),
        NIFTY50_INDEX_SYMBOL: _build_two_day_5m(NIFTY50_INDEX_SYMBOL, d1, d2, nifty=True),
    }

    scr = get_screener("base_over_base")
    strat = get_strategy("base_over_base_vwap")
    assert scr.default_schedule.frequency == "interval"

    settings = Settings(
        trade_mode="intraday",
        total_capital=1_000_000.0,
        risk_per_trade_pct=0.005,
        max_leverage=2.0,
        screener_id="base_over_base",
        screener_params={"yday_mode": "constructive", "min_morning_spike_pct": 1.5, "min_rs_nifty_pct": 0.5},
        strategy_id="base_over_base_vwap",
        strategy_params={"rr_ratio": 3.0, "entry_mode": "dip_reclaim", "nifty_mode": "bull_vwap_ema50", "min_vol_surge": 1.2},
        sl_method="strategy_default",
        trail_sl_enabled=False,
        nifty_regime_enabled=False,
    )
    engine = BacktestEngine(settings=settings)
    trades_df, summary = engine.run(candles, lookback_days=2)

    assert not trades_df.empty
    assert (trades_df["symbol"] == "NSE:WIN-EQ").all()
    assert (trades_df["direction"] == "LONG").all()
    assert summary.total_trades >= 1


def test_base_over_base_nifty_mode_blocks_weak_nifty() -> None:
    d1, d2 = date(2026, 12, 3), date(2026, 12, 4)
    eq = add_intraday_emas(add_intraday_atr(add_intraday_vwap(_build_two_day_5m("NSE:WIN-EQ", d1, d2))))
    nifty = add_intraday_emas(add_intraday_atr(add_intraday_vwap(_build_two_day_5m(NIFTY50_INDEX_SYMBOL, d1, d2, nifty=True))))
    # Force Nifty close below Nifty VWAP & EMA 50 on Day 2
    nifty.loc[:, "close"] = 24000.0
    prepared = {"NSE:WIN-EQ": eq, NIFTY50_INDEX_SYMBOL: nifty}
    attach_nifty_intraday_features(prepared, NIFTY50_INDEX_SYMBOL)
    day_df = prepared["NSE:WIN-EQ"]
    day2 = day_df[pd.to_datetime(day_df["timestamp"]).dt.date == d2].reset_index(drop=True)

    strat = get_strategy("base_over_base_vwap")
    assert (
        strat.evaluate_entry(
            "NSE:WIN-EQ",
            day2,
            30,
            "LONG",
            {"entry_mode": "dip_reclaim", "nifty_mode": "bull_vwap_ema50", "min_vol_surge": 1.2},
        )
        is None
    )
    assert (
        strat.evaluate_entry(
            "NSE:WIN-EQ",
            day2,
            30,
            "LONG",
            {"entry_mode": "dip_reclaim", "nifty_mode": "off", "min_vol_surge": 1.2},
        )
        is not None
    )
    assert (
        strat.evaluate_entry(
            "NSE:WIN-EQ",
            day2,
            30,
            "SHORT",
            {"entry_mode": "dip_reclaim", "nifty_mode": "off", "min_vol_surge": 1.2},
        )
        is None
    )


def test_upmoves_and_sustain_minimal_params_and_e2e() -> None:
    scr = get_screener("upmoves")
    strat = get_strategy("sustain")
    assert set(scr.param_schema().keys()) == {"yday_mode", "top_n"}
    assert set(strat.param_schema().keys()) == {"rr_ratio", "entry_start_hhmm", "entry_end_hhmm"}

    d1, d2 = date(2026, 12, 3), date(2026, 12, 4)
    candles = {
        "NSE:WIN-EQ": _build_two_day_5m("NSE:WIN-EQ", d1, d2, weak_afternoon=False),
        "NSE:WEAK-EQ": _build_two_day_5m("NSE:WEAK-EQ", d1, d2, weak_afternoon=True),
        NIFTY50_INDEX_SYMBOL: _build_two_day_5m(NIFTY50_INDEX_SYMBOL, d1, d2, nifty=True),
    }
    prepared, _ = prepare_candles(candles)
    day2 = prepared["NSE:WIN-EQ"][prepared["NSE:WIN-EQ"]["_date"] == d2].reset_index(drop=True)

    # 11:45 (bar 30) blocked by default 12:00 entry start; 12:00 (bar 33) enters with post-high lowest low SL
    assert strat.evaluate_entry("NSE:WIN-EQ", day2, 30, "LONG", {}) is None
    sig = strat.evaluate_entry("NSE:WIN-EQ", day2, 33, "LONG", {"rr_ratio": 2.0})
    assert sig is not None
    assert sig.direction == "LONG"
    dh_pos = int(day2["high"].iloc[:33].to_numpy().argmax())
    expected_sl = round(float(day2["low"].iloc[dh_pos + 1 : 34].min()), 2)
    assert sig.stop_loss == expected_sl
    assert sig.target_price == round(sig.entry_price + (sig.entry_price - expected_sl) * 2.0, 2)

    settings = Settings(
        trade_mode="intraday",
        total_capital=1_000_000.0,
        risk_per_trade_pct=0.005,
        max_leverage=2.0,
        screener_id="upmoves",
        screener_params={"yday_mode": "off", "top_n": 20},
        strategy_id="sustain",
        strategy_params={"rr_ratio": 2.0, "entry_start_hhmm": 1200, "entry_end_hhmm": 1430},
        sl_method="strategy_default",
        trail_sl_enabled=False,
        nifty_regime_enabled=False,
    )
    trades_df, summary = BacktestEngine(settings=settings).run(candles, lookback_days=2)
    assert not trades_df.empty
    assert (trades_df["symbol"] == "NSE:WIN-EQ").all()
    assert (trades_df["direction"] == "LONG").all()
    assert summary.total_trades >= 1


def test_day_low_stop_loss_method() -> None:
    d1, d2 = date(2026, 12, 3), date(2026, 12, 4)
    day_df = _build_two_day_5m("NSE:WIN-EQ", d1, d2)
    day2 = day_df[pd.to_datetime(day_df["timestamp"]).dt.date == d2].reset_index(drop=True)
    # Bar 33 entry uses day low/high over bars 0..33 only (no lookahead)
    expected_low = round(float(day2["low"].iloc[:34].min()), 2)
    expected_high = round(float(day2["high"].iloc[:34].max()), 2)
    entry_p = float(day2["close"].iloc[33])
    assert resolve_initial_stop_loss("day_low", day2, 33, entry_p, "LONG", 990.0) == expected_low
    assert resolve_initial_stop_loss("day_low", day2, 33, entry_p, "SHORT", 1070.0) == expected_high


def test_ema50_close_stop_loss_swing_and_intraday() -> None:
    # 1. Verify resolve_initial_stop_loss picks daily_ema_50 / ema_50
    d1, d2 = date(2026, 12, 3), date(2026, 12, 4)
    candles_5m = {
        "NSE:WIN-EQ": _build_two_day_5m("NSE:WIN-EQ", d1, d2),
        NIFTY50_INDEX_SYMBOL: _build_two_day_5m(NIFTY50_INDEX_SYMBOL, d1, d2, nifty=True),
    }
    prep_5m, _ = prepare_candles(candles_5m)
    day2_5m = prep_5m["NSE:WIN-EQ"][prep_5m["NSE:WIN-EQ"]["_date"] == d2].reset_index(drop=True)
    assert "daily_ema_50" in day2_5m.columns
    bar33 = day2_5m.iloc[33]
    assert resolve_initial_stop_loss("ema_50_close", day2_5m, 33, float(bar33["close"]), "LONG", 990.0) == round(
        float(bar33["daily_ema_50"]), 2
    )

    # 2. Swing daily chart test: wick below 50 EMA holds, close below 50 EMA squares off at bar_close
    rows = []
    start_d = date(2026, 9, 1)
    for i in range(65):
        cur_d = start_d + timedelta(days=i)
        if i < 60:
            c = 100.0 + i * 1.0  # smooth uptrend so ema_20 > ema_50 and close near ema_20
            o, h, l = c - 0.5, c + 1.0, c - 3.0
        elif i == 60:
            # Breakout above prior 20-day high while low touches near ema_20 (~150)
            o, h, l, c = 152.0, 165.0, 148.0, 164.0
        elif i == 61:
            # Wick deeply below 50 EMA (~135) intraday, but recover & close ABOVE 50 EMA!
            o, h, l, c = 160.0, 162.0, 120.0, 155.0
        elif i == 62:
            # Close decisively BELOW 50 EMA -> should square off at bar_close (125.0)
            o, h, l, c = 154.0, 155.0, 122.0, 125.0
        else:
            o, h, l, c = 125.0, 126.0, 124.0, 125.0
        rows.append({"timestamp": datetime.combine(cur_d, time(15, 30)), "open": o, "high": h, "low": l, "close": c, "volume": 10000})

    swing_candles = {"NSE:SWING-EQ": pd.DataFrame(rows)}
    settings = Settings(
        trade_mode="swing",
        total_capital=1_000_000.0,
        risk_per_trade_pct=0.005,
        max_open_positions=5,
        max_hold_days=40,
        screener_id="swing_ema_trend",
        screener_params={"ema_band_pct": 5.0},
        strategy_id="swing_20d_breakout",
        strategy_params={"rr_ratio": 4.0},
        sl_method="ema_50_close",
        trail_sl_enabled=False,
        nifty_regime_enabled=False,
    )
    trades_df, _ = BacktestEngine(settings=settings).run(swing_candles)
    assert not trades_df.empty
    first_trade = trades_df.iloc[0]
    assert first_trade["exit_reason"] == "EMA50_CLOSE_SL"
    assert float(first_trade["exit_price"]) == 125.0


def test_intraday_enforces_full_1r_risk_sizing() -> None:
    d1, d2 = date(2026, 12, 3), date(2026, 12, 4)
    candles = {
        "NSE:WIN-EQ": _build_two_day_5m("NSE:WIN-EQ", d1, d2, weak_afternoon=False),
        NIFTY50_INDEX_SYMBOL: _build_two_day_5m(NIFTY50_INDEX_SYMBOL, d1, d2, nifty=True),
    }
    # Tight 0.1% SL at 1.0x leverage requires 5x notional -> must be skipped (not shrunk)
    underfunded = Settings(
        trade_mode="intraday",
        total_capital=1_000_000.0,
        risk_per_trade_pct=0.005,
        max_leverage=1.0,
        screener_id="base_over_base",
        screener_params={"yday_mode": "constructive", "min_morning_spike_pct": 1.5, "min_rs_nifty_pct": 0.5},
        strategy_id="base_over_base_vwap",
        strategy_params={"rr_ratio": 2.0, "entry_mode": "dip_reclaim", "min_sl_pct": 0.1, "max_sl_pct": 0.2, "min_vol_surge": 1.2},
        sl_method="strategy_default",
        trail_sl_enabled=False,
        nifty_regime_enabled=False,
    )
    t_skip, _ = BacktestEngine(settings=underfunded).run(candles, lookback_days=2)
    assert t_skip.empty

    # With 0.6% SL floor + 5x leverage, deploys full 1R risk (~5,000 INR gross on 10L)
    funded = Settings(
        trade_mode="intraday",
        total_capital=1_000_000.0,
        risk_per_trade_pct=0.005,
        max_leverage=5.0,
        screener_id="base_over_base",
        screener_params={"yday_mode": "constructive", "min_morning_spike_pct": 1.5, "min_rs_nifty_pct": 0.5},
        strategy_id="base_over_base_vwap",
        strategy_params={"rr_ratio": 2.0, "entry_mode": "dip_reclaim", "min_sl_pct": 0.6, "min_vol_surge": 1.2},
        sl_method="strategy_default",
        trail_sl_enabled=False,
        nifty_regime_enabled=False,
    )
    t_full, _ = BacktestEngine(settings=funded).run(candles, lookback_days=2)
    assert not t_full.empty
    row = t_full.iloc[0]
    assert row["exit_reason"] == "TARGET"
    assert abs(float(row["gross_pnl"]) - 10_000.0) <= 500.0


def test_live_order_manager_limit_buffered_and_target_limit() -> None:
    class _MockFyers:
        def __init__(self) -> None:
            self.placed: list[dict[str, object]] = []
            self.cancelled: list[dict[str, object]] = []

        def place_order(self, data: dict[str, object]) -> dict[str, object]:
            self.placed.append(data)
            return {"s": "ok", "id": f"ORD-{len(self.placed)}"}

        def cancel_order(self, data: dict[str, object]) -> dict[str, object]:
            self.cancelled.append(data)
            return {"s": "ok"}

        def orderbook(self, data: dict[str, object]) -> dict[str, object]:
            oid = str(data.get("id", ""))
            px = 1000.10 if oid == "ORD-1" else 1020.00
            return {"s": "ok", "orderBook": [{"id": oid, "tradedPrice": px}]}

    with tempfile.TemporaryDirectory() as tmp:
        journal = TradeJournal(Path(tmp) / "t.sqlite3")
        fyers = _MockFyers()
        mgr = OrderManager(
            mode="live",
            journal=journal,
            notifier=TelegramNotifier(bot_token="", chat_id=""),
            fyers_client=fyers,
            slippage_pct=0.00015,
        )
        sig = TradeSignal(
            symbol="NSE:RELIANCE-EQ",
            direction="LONG",
            strategy="base_over_base_vwap",
            timestamp=datetime(2026, 12, 11, 12, 0),
            entry_price=1000.00,
            stop_loss=990.00,
            target_price=1020.00,
        )
        pos = mgr.enter(sig, 10)
        assert pos is not None
        # Entry placed as Marketable Limit (type=1) with 0.05% buffer rounded to 0.05 tick
        assert fyers.placed[0]["type"] == 1
        assert fyers.placed[0]["limitPrice"] == 1000.5
        # Resting Target Limit (type=1) placed on opposite side
        assert fyers.placed[1]["type"] == 1
        assert fyers.placed[1]["side"] == -1
        assert fyers.placed[1]["limitPrice"] == 1020.0
        assert pos.entry_price == 1000.10  # captured real tradedPrice
        assert pos.target_order_id == "ORD-2"

        # Non-target SL exit cancels resting target limit before placing market exit
        mgr.exit("NSE:RELIANCE-EQ", datetime(2026, 12, 11, 13, 0), 990.0, "SL")
        assert fyers.cancelled == [{"id": "ORD-2"}]
        assert fyers.placed[2]["type"] == 2
        assert fyers.placed[2]["side"] == -1


def test_ema_9_50_cross_reversal_and_pre_squareoff() -> None:
    d1, d2 = date(2026, 12, 3), date(2026, 12, 4)
    rows: list[dict[str, object]] = []
    for d_idx, d in enumerate([d1, d2]):
        cur = datetime.combine(d, time(9, 15))
        for b in range(75):
            if d_idx == 0:
                p = 1000.0
                v = 1000
            elif b < 20:
                # Morning dip + high RVOL & ADX
                p = 1000.0 - b * 1.2
                v = 4000
            elif b < 36:
                # Rally -> 9 EMA crosses above 50 EMA
                p = 976.0 + (b - 20) * 3.0
                v = 3000
            else:
                # Smooth reversal -> 9 EMA crosses below 50 EMA and holds down until 15:05
                p = 1024.0 - (b - 36) * 0.9
                v = 3000
            rows.append({"timestamp": cur, "open": p - 0.5, "high": p + 1.5, "low": p - 1.5, "close": p, "volume": v})
            cur += timedelta(minutes=5)

    candles = {
        "NSE:CROSS-EQ": pd.DataFrame(rows),
        NIFTY50_INDEX_SYMBOL: _build_two_day_5m(NIFTY50_INDEX_SYMBOL, d1, d2, nifty=True),
    }
    from strategies import get_strategy
    ema_strat = get_strategy("ema_9_50_cross")
    assert "rr_ratio" not in ema_strat.param_schema()
    assert ema_strat.supports_sl_method is False

    settings = Settings(
        trade_mode="intraday",
        total_capital=1_000_000.0,
        risk_per_trade_pct=0.005,
        max_trades_per_day=5,
        max_leverage=5.0,
        screener_id="ema_cross_movers",
        screener_params={"min_rvol": 1.0, "min_adx": 0.0, "min_orb_pct": 0.0, "top_n": 10},
        strategy_id="ema_9_50_cross",
        strategy_params={"pre_squareoff_hhmm": 1505},
        sl_method="atr_multiple",
        trail_sl_enabled=False,
        nifty_regime_enabled=False,
    )
    trades_df, _ = BacktestEngine(settings=settings).run(candles, lookback_days=2)
    assert len(trades_df) >= 2
    assert "TARGET" not in set(trades_df["exit_reason"])
    assert "SL" not in set(trades_df["exit_reason"])
    assert trades_df.iloc[0]["direction"] == "LONG"
    assert trades_df.iloc[0]["exit_reason"] == "EMA_CROSS_EXIT"
    assert trades_df.iloc[1]["direction"] == "SHORT"
    assert trades_df.iloc[1]["exit_reason"] == "PRE_SQUARE_OFF"
    assert pd.to_datetime(trades_df.iloc[1]["exit_time"]).time() == time(15, 5)
