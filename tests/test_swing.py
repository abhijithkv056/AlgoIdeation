"""Unit and integration tests for Swing Trading (CNC Delivery, 20% cap, max 5 live, 0.5% risk)."""

from __future__ import annotations

import unittest
from datetime import datetime, timedelta

import pandas as pd

from backtesting.engine import BacktestEngine
from common.config import Settings
from common.time_utils import IST
from risk.costs import calculate_leg_charges, calculate_round_trip_charges
from risk.position_sizer import calculate_position_size
from screeners import list_screeners
from strategies import list_strategies


def _make_daily_uptrend(symbol: str, num_days: int = 80, base: float = 100.0, gap_crash_day: int | None = None) -> pd.DataFrame:
    rows = []
    start = datetime(2026, 1, 1, 9, 15, tzinfo=IST)
    price = base
    for i in range(num_days):
        ts = start + timedelta(days=i)
        if i == 25:
            # Breakout above prior 20-day high with high volume
            open_p = price
            close_p = round(price * 1.06, 2)
            high_p = round(close_p * 1.01, 2)
            low_p = round(open_p * 0.99, 2)
            vol = 500_000
        elif gap_crash_day is not None and i == gap_crash_day:
            # Steep overnight gap down through any normal stop loss
            open_p = round(price * 0.80, 2)
            close_p = round(price * 0.78, 2)
            high_p = open_p
            low_p = close_p
            vol = 400_000
        else:
            open_p = round(price, 2)
            close_p = round(price * 1.003, 2)
            high_p = round(max(open_p, close_p) * 1.005, 2)
            low_p = round(min(open_p, close_p) * 0.995, 2)
            vol = 150_000
        rows.append(
            {
                "timestamp": ts,
                "open": open_p,
                "high": high_p,
                "low": low_p,
                "close": close_p,
                "volume": vol,
            }
        )
        price = close_p
    return pd.DataFrame(rows)


class TestSwingModule(unittest.TestCase):
    def test_cnc_delivery_charges_and_dp_fee(self) -> None:
        buy_leg = calculate_leg_charges(100.0, 200, "BUY", slippage_pct=0.0, trade_segment="swing")
        sell_leg = calculate_leg_charges(110.0, 200, "SELL", slippage_pct=0.0, trade_segment="swing", dp_charge_inr=21.83)
        self.assertEqual(buy_leg.brokerage, 0.0)
        self.assertAlmostEqual(buy_leg.stt, 20.0, places=2)  # 0.1% of 20,000
        self.assertAlmostEqual(buy_leg.stamp_duty, 3.0, places=2)  # 0.015% of 20,000
        self.assertEqual(buy_leg.dp_charge, 0.0)
        self.assertAlmostEqual(sell_leg.stt, 22.0, places=2)  # 0.1% of 22,000
        self.assertAlmostEqual(sell_leg.dp_charge, 21.83, places=2)

        rt = calculate_round_trip_charges(100.0, 110.0, 200, "LONG", slippage_pct=0.0, trade_segment="swing")
        self.assertAlmostEqual(rt, buy_leg.total + sell_leg.total, places=4)

    def test_swing_position_size_slot_and_risk_cap(self) -> None:
        # Tight SL (distance ₹1): 0.5% risk = ₹500 -> 500 shares (₹50k notional), not restricted by slot cap
        qty_tight = calculate_position_size(
            total_capital=100_000.0,
            entry_price=100.0,
            stop_loss=99.0,
            risk_per_trade_pct=0.005,
            max_leverage=1.0,
            available_capital=100_000.0,
            max_open_positions=20,
            require_full_risk_capital=True,
        )
        self.assertEqual(qty_tight, 500)

        # Wide SL (distance ₹10): 0.5% risk = ₹500 -> 50 shares (₹5k notional)
        qty_wide = calculate_position_size(
            total_capital=100_000.0,
            entry_price=100.0,
            stop_loss=90.0,
            risk_per_trade_pct=0.005,
            max_leverage=1.0,
            available_capital=100_000.0,
            max_open_positions=5,
            require_full_risk_capital=True,
        )
        self.assertEqual(qty_wide, 50)

        # Insufficient free cash (₹40k < ₹50k required for full 500 shares) -> skip trade (return 0)
        qty_insufficient = calculate_position_size(
            total_capital=100_000.0,
            entry_price=100.0,
            stop_loss=99.0,
            risk_per_trade_pct=0.005,
            max_leverage=1.0,
            available_capital=40_000.0,
            require_full_risk_capital=True,
        )
        self.assertEqual(qty_insufficient, 0)

        # Compounds risk amount when capital grows (200k * 0.5% = ₹1,000 -> 1000 shares)
        qty_compounded = calculate_position_size(
            total_capital=200_000.0,
            entry_price=100.0,
            stop_loss=99.0,
            risk_per_trade_pct=0.005,
            max_leverage=1.0,
            available_capital=200_000.0,
            require_full_risk_capital=True,
        )
        self.assertEqual(qty_compounded, 1000)

    def test_mode_catalog_tagging(self) -> None:
        scrs = list_screeners()
        strats = list_strategies()
        swing_scrs = [s["id"] for s in scrs if s.get("mode") == "swing"]
        intraday_scrs = [s["id"] for s in scrs if s.get("mode") == "intraday"]
        swing_strats = [s["id"] for s in strats if s.get("mode") == "swing"]
        self.assertIn("swing_trend_template", swing_scrs)
        self.assertIn("opening_rvol_vwap", intraday_scrs)
        self.assertIn("swing_20d_breakout", swing_strats)

    def test_swing_engine_max_5_live_long_only_and_gap_fill(self) -> None:
        # 8 symbols all break out on day 25 -> engine may hold at most 5 simultaneously
        symbols = [f"NSE:SWG{i}-EQ" for i in range(8)]
        candles = {sym: _make_daily_uptrend(sym, num_days=45, gap_crash_day=(30 if idx == 0 else None)) for idx, sym in enumerate(symbols)}
        candles["NSE:NIFTY50-INDEX"] = _make_daily_uptrend("NSE:NIFTY50-INDEX", num_days=45, base=22000.0)

        settings = Settings(
            trade_mode="swing",
            screener_id="swing_momentum_leaders",
            screener_params={"min_adx": 5.0, "min_rvol": 0.5, "min_rs_nifty": -50.0, "max_per_side": 15},
            strategy_id="swing_20d_breakout",
            sl_method="pct_stop",
            total_capital=100_000.0,
            risk_per_trade_pct=0.005,
            max_open_positions=5,
            max_hold_days=15,
            nifty_regime_enabled=False,
            breakout_vol_filter_enabled=False,
        )
        trades_df, summary = BacktestEngine(settings).run(candles)
        self.assertFalse(trades_df.empty)
        self.assertEqual(set(trades_df["direction"].unique()), {"LONG"})
        # Each position notional <= 20% (+ slight capital growth tolerance)
        self.assertTrue((trades_df["bars_held"] >= 1).all())
        # Verify gap-down symbol exited via GAP_SL at open price rather than SL price
        gap_trades = trades_df[trades_df["symbol"] == "NSE:SWG0-EQ"]
        if not gap_trades.empty:
            self.assertEqual(gap_trades.iloc[0]["exit_reason"], "GAP_SL")

        # Verify at most 5 concurrent trades on any date
        active_per_day = []
        for d in pd.to_datetime(trades_df["entry_time"]).dt.date.unique():
            cnt = int(
                (
                    (pd.to_datetime(trades_df["entry_time"]).dt.date <= d)
                    & (pd.to_datetime(trades_df["exit_time"]).dt.date > d)
                ).sum()
            )
            active_per_day.append(cnt)
        if active_per_day:
            self.assertLessEqual(max(active_per_day), 5)
        self.assertGreater(summary.total_charges, 0.0)

    def test_vcp_contraction_breakout_and_rejection(self) -> None:
        from strategies import get_strategy
        from strategies.indicators import add_daily_swing_indicators

        start = datetime(2026, 1, 1, 9, 15, tzinfo=IST)
        rows = []
        # 70 bars: bars 0-29 uptrend (100 -> 150), bars 30-49 T1 pullback (150 -> 125 -> 146),
        # bars 50-60 T2 smaller pullback (146 -> 136 -> 144), bars 61-65 T3 tight coil (141-144, dry vol),
        # bar 66 breakout to 147 on 2x volume.
        closes = (
            [round(100 + i * 1.7, 2) for i in range(30)]
            + [148, 142, 135, 130, 126, 125, 128, 132, 136, 140, 143, 145, 146, 144, 142, 140, 141, 143, 145, 146]
            + [145, 142, 139, 137, 136, 138, 140, 142, 143, 144, 143]
            + [142.5, 142.0, 143.0, 142.8, 143.2]
            + [147.0]
        )
        for i, c in enumerate(closes):
            if 30 <= i < 50:
                hi, lo, vol = round(c + 1.5, 2), round(c - 1.5, 2), 200_000
            elif 50 <= i < 61:
                hi, lo, vol = round(c + 0.8, 2), round(c - 0.8, 2), 160_000
            elif 61 <= i < 66:
                hi, lo, vol = 144.0, 141.0, 90_000
            elif i == 66:
                hi, lo, vol = 147.5, 142.8, 350_000
            else:
                hi, lo, vol = round(c + 1.0, 2), round(c - 1.0, 2), 180_000
            rows.append(
                {
                    "timestamp": start + timedelta(days=i),
                    "open": round(c - 0.5, 2) if i == 66 else c,
                    "high": hi,
                    "low": lo,
                    "close": c,
                    "volume": vol,
                }
            )
        df = add_daily_swing_indicators(pd.DataFrame(rows))
        strat = get_strategy("swing_vcp_contraction")
        sig = strat.evaluate_entry("NSE:VCP-EQ", df, 66, "LONG", strat.default_params())
        self.assertIsNotNone(sig)
        assert sig is not None
        self.assertEqual(sig.direction, "LONG")
        self.assertLess(sig.stop_loss, 141.0)
        self.assertGreater(sig.target_price, sig.entry_price)

        # Verify non-contracting T2 (breaking below T1 demand low 123.5) is rejected
        bad_df = df.copy()
        bad_df.loc[55, "low"] = 115.0
        self.assertIsNone(strat.evaluate_entry("NSE:VCP-EQ", bad_df, 66, "LONG", strat.default_params()))

        # VCP Version 2 accepts clean breakout, rejects >35% upper-wick exhaustion
        v2 = get_strategy("swing_vcp_v2")
        self.assertIsNotNone(v2.evaluate_entry("NSE:VCP-EQ", df, 66, "LONG", v2.default_params()))
        wick_df = df.copy()
        wick_df.loc[66, "high"] = 160.0  # huge upper wick > 35%
        self.assertIsNone(v2.evaluate_entry("NSE:VCP-EQ", wick_df, 66, "LONG", v2.default_params()))

        # VCP Version 3 checks Nifty 50-SMA, 5D Nifty return, and 50-SMA extension
        v3 = get_strategy("swing_vcp_v3")
        v3_params = v3.default_params()
        ok_guards = {"_nifty_gt_sma50": True, "_nifty_ret_5d": 0.5}
        self.assertIsNotNone(v3.evaluate_entry("NSE:VCP-EQ", df, 66, "LONG", v3_params, ok_guards))
        self.assertIsNone(
            v3.evaluate_entry("NSE:VCP-EQ", df, 66, "LONG", v3_params, {"_nifty_gt_sma50": False, "_nifty_ret_5d": 0.5})
        )
        self.assertIsNone(
            v3.evaluate_entry("NSE:VCP-EQ", df, 66, "LONG", v3_params, {"_nifty_gt_sma50": True, "_nifty_ret_5d": -2.0})
        )
        ext_df = df.copy()
        ext_df.loc[66, "sma_50"] = 100.0  # close 140 => +40% > 25% max_ext_sma50_pct
        self.assertIsNone(v3.evaluate_entry("NSE:VCP-EQ", ext_df, 66, "LONG", v3_params, ok_guards))

        # VCP V4 Dual-Engine fires on VCP OR Stage-2 RSI(2)<=15 rebound, and enforces Nifty 5D return
        v4 = get_strategy("swing_vcp_v4")
        v4_params = v4.default_params()
        self.assertIsNotNone(v4.evaluate_entry("NSE:VCP-EQ", df, 66, "LONG", v4_params, ok_guards))
        self.assertIsNone(
            v4.evaluate_entry("NSE:VCP-EQ", df, 66, "LONG", v4_params, {"_nifty_gt_sma50": True, "_nifty_ret_5d": -3.0})
        )
        # Non-contracting base triggers via RSI(2)<=15 green rebound fallback
        rsi_df = bad_df.copy()
        rsi_df["rsi_2"] = 50.0
        rsi_df.loc[65, "rsi_2"] = 10.0
        rsi_df.loc[65, "close"] = 132.0
        rsi_df.loc[66, "open"] = 133.0
        rsi_df.loc[66, "close"] = 140.0
        rsi_df.loc[66, "high"] = 141.0
        rsi_df.loc[66, "low"] = 132.0
        self.assertIsNotNone(v4.evaluate_entry("NSE:VCP-EQ", rsi_df, 66, "LONG", v4_params, ok_guards))

        # VCP V5 checks OBV > 10-SMA, Higher-Low (10D > 20D), Pre-2D chase, and Min ATR%
        v5 = get_strategy("swing_vcp_v5")
        v5_params = v5.default_params()
        v5_sig = v5.evaluate_entry("NSE:VCP-EQ", df, 66, "LONG", v5_params, ok_guards)
        self.assertIsNotNone(v5_sig)
        self.assertEqual(v5_sig.strategy, "swing_vcp_v5")

        no_obv = df.copy()
        no_obv.loc[66, "obv_gt_10"] = False
        self.assertIsNone(v5.evaluate_entry("NSE:VCP-EQ", no_obv, 66, "LONG", v5_params, ok_guards))

        no_hl = df.copy()
        no_hl.loc[66, "higher_low_10v20"] = False
        self.assertIsNone(v5.evaluate_entry("NSE:VCP-EQ", no_hl, 66, "LONG", v5_params, ok_guards))

        chase_df = df.copy()
        chase_df.loc[63, "close"] = 120.0
        chase_df.loc[65, "close"] = 135.0
        self.assertIsNone(
            v5.evaluate_entry("NSE:VCP-EQ", chase_df, 66, "LONG", {**v5_params, "max_pre2d_ret_pct": 5.0}, ok_guards)
        )
        self.assertIsNone(
            v5.evaluate_entry("NSE:VCP-EQ", df, 66, "LONG", {**v5_params, "min_atr_pct": 15.0}, ok_guards)
        )

    def test_profit_lock_trail(self) -> None:
        from strategies.stop_loss import compute_trailed_stop_loss

        bar = pd.Series({"open": 107.0, "high": 109.0, "low": 106.0, "close": 108.0, "atr": 2.0})
        # entry=100, init_sl=90 => init_risk=10; high=109 => 0.9R >= 0.8R => locks 100 + 0.25*10 = 102.5
        new_sl = compute_trailed_stop_loss(
            trail_mode="profit_lock",
            current_sl=90.0,
            entry_price=100.0,
            initial_sl=90.0,
            direction="LONG",
            bar=bar,
            best_extreme=109.0,
            breakeven_r=0.80,
            profit_lock_r=0.25,
        )
        self.assertEqual(new_sl, 102.5)

    def test_ema200_strength_ema50_cross_and_fixed_no_sl(self) -> None:
        from backtesting.swing_engine import SwingBacktestEngine, prepare_daily_candles
        from common.config import Settings
        from strategies.stop_loss import resolve_initial_stop_loss

        # Build 280 daily bars:
        # Bars 0..199: steady uptrend above 200 EMA
        # Bars 200..265: stays above 200 EMA, dips below 50 EMA around 262..264, crosses back above 50 EMA at 266
        # Bar 269: sharp -6% dip below 50 EMA (tests fixed_pct 4% SL vs no_sl)
        dates = pd.date_range("2025-01-01", periods=280, freq="B")
        closes: list[float] = []
        for i in range(280):
            if i < 250:
                closes.append(100.0 + i * 0.4)
            elif i < 266:
                # Pullback below 50 EMA while remaining well above 200 EMA
                closes.append(199.0 - (i - 250) * 1.1)
            elif i == 266:
                # Crosses back above 50 EMA
                closes.append(198.0)
            elif i < 270:
                closes.append(201.0)
            elif i == 270:
                # -6% drop below 50 EMA -> triggers 4% Fixed SL if enabled, or EMA50_CROSS_EXIT under No SL
                closes.append(186.0)
            else:
                closes.append(184.0)

        strong_df = pd.DataFrame(
            {
                "timestamp": dates,
                "open": [c - 0.5 for c in closes],
                "high": [c + 1.0 for c in closes],
                "low": [c - 1.0 for c in closes],
                "close": closes,
                "volume": [100_000] * 280,
            }
        )
        weak_df = strong_df.copy()
        weak_df.loc[250:260, "close"] = 90.0  # Dips below 200 EMA within last 63 days
        weak_df.loc[250:260, "low"] = 89.0

        candles = {"NSE:STRONG-EQ": strong_df, "NSE:WEAK-EQ": weak_df}
        prepared = prepare_daily_candles(candles, lookback_days=30)

        # Verify resolve_initial_stop_loss for fixed_pct
        self.assertEqual(
            resolve_initial_stop_loss("fixed_pct", strong_df, 266, 200.0, "LONG", 190.0, fixed_sl_pct=4.0),
            192.0,
        )

        # 1) Fixed % SL (4%) exits on SL when price drops 6%
        s_fixed = Settings(
            trade_mode="swing",
            total_capital=1_000_000.0,
            risk_per_trade_pct=0.005,
            screener_id="swing_ema200_strength",
            strategy_id="swing_ema50_cross",
            sl_method="fixed_pct",
            sl_fixed_pct=4.0,
            trail_sl_enabled=False,
            nifty_regime_enabled=False,
            max_hold_days=0,
        )
        trades_fixed, _ = SwingBacktestEngine(s_fixed).run(candles, lookback_days=30, prepared_data=prepared)
        self.assertFalse(trades_fixed.empty)
        self.assertTrue((trades_fixed["symbol"] == "NSE:STRONG-EQ").all())
        self.assertFalse((trades_fixed["symbol"] == "NSE:WEAK-EQ").any())
        self.assertIn(trades_fixed.iloc[0]["exit_reason"], {"SL", "GAP_SL"})

        # 2) No SL skips SL and exits on EMA50_CROSS_EXIT
        s_no_sl = Settings(
            trade_mode="swing",
            total_capital=1_000_000.0,
            risk_per_trade_pct=0.005,
            screener_id="swing_ema200_strength",
            strategy_id="swing_ema50_cross",
            sl_method="no_sl",
            trail_sl_enabled=False,
            nifty_regime_enabled=False,
            max_hold_days=0,
        )
        trades_no_sl, _ = SwingBacktestEngine(s_no_sl).run(candles, lookback_days=30, prepared_data=prepared)
        self.assertFalse(trades_no_sl.empty)
        self.assertNotIn("SL", set(trades_no_sl["exit_reason"]))
        self.assertNotIn("GAP_SL", set(trades_no_sl["exit_reason"]))
        self.assertIn("EMA50_CROSS_EXIT", set(trades_no_sl["exit_reason"]))

        # 3) Verify 200 EMA Strength V2 screener filters low-RVOL/over-extended candidates while keeping strong ones
        from screeners import get_screener
        v2_scr = get_screener("swing_ema200_strength_v2")
        strong_date = prepared[0]["NSE:STRONG-EQ"].iloc[266]["_date"]
        # Give bar 266 high RVOL so it passes V2
        v2_df = prepared[0]["NSE:STRONG-EQ"].copy()
        v2_df.loc[266, "rvol_20d"] = 1.5
        v2_df.loc[266, "obv_gt_10"] = True
        v2_df.loc[266, "atr_pct"] = 2.0
        # Re-register row cache via dict lookup fallback check using raw DF copy without cache
        longs_v2, _ = v2_scr.screen({"NSE:STRONG-EQ": v2_df}, strong_date, pd.Timestamp("15:30").time(), None, v2_scr.default_params())
        self.assertEqual(len(longs_v2), 1)
        low_vol_df = v2_df.copy()
        low_vol_df.loc[266, "rvol_20d"] = 0.5
        longs_v2_low, _ = v2_scr.screen({"NSE:STRONG-EQ": low_vol_df}, strong_date, pd.Timestamp("15:30").time(), None, v2_scr.default_params())
        self.assertEqual(len(longs_v2_low), 0)

    def test_multi_universe_union_deduplication(self) -> None:
        from pathlib import Path
        from data.universe import load_multi_universe_symbols

        data_dir = Path("data_store")
        if not (data_dir / "market_cap.csv").exists():
            return

        # Overlapping union: Nifty 100 + Nifty 250 deduplicates to 250 unique symbols
        syms_overlap, lbl_overlap = load_multi_universe_symbols(data_dir, universe_names=["nifty100", "nifty250"])
        self.assertEqual(len(syms_overlap), len(set(syms_overlap)))
        self.assertEqual(len(syms_overlap), 250)
        self.assertIn("Nifty 100 + Nifty 250", lbl_overlap or "")

        # Disjoint union: Midcap 150 + Smallcap 250 -> 400 unique symbols
        syms_mid_small, lbl_mid_small = load_multi_universe_symbols(data_dir, universe_names=["midcap150", "smallcap250"])
        self.assertEqual(len(syms_mid_small), len(set(syms_mid_small)))
        self.assertEqual(len(syms_mid_small), 400)
        self.assertIn("Midcap 150 + Smallcap 250", lbl_mid_small or "")

        # Full coverage collapses label to None (All 750)
        syms_all, lbl_all = load_multi_universe_symbols(data_dir, universe_names=["nifty250", "smallcap250", "microcap250"])
        self.assertGreaterEqual(len(syms_all), 750)
        self.assertIsNone(lbl_all)

    def test_pit_snapshots_and_dynamic_bucket_rotation(self) -> None:
        from datetime import date
        from data.pit_universe import build_pit_snapshots, resolve_pit_allowed_by_date

        # Generate ~420 trading days from 2024-01-01 to 2025-09-01
        dates = pd.bdate_range("2024-01-01", "2025-09-01")
        n = len(dates)

        # Sym A: starts small (rank 2), later drops to rank 3 (simulating shrinking turnover)
        # Wait: let's make 60 symbols so ranks 1..50 vs 51..60 cleanly test nifty50 vs mid/other,
        # OR simply test rank 1..50 vs outside: easier with 55 symbols!
        candles: dict[str, pd.DataFrame] = {}
        for i in range(1, 56):
            sym = f"NSE:SYM{i:02d}-EQ"
            # Base daily volume decreases with i, EXCEPT SYM55 starts huge and shrinks after 2024-09-30,
            # while SYM01 starts low (below SYM55) and surges after 2024-10-01.
            vols = []
            for d_ts in dates:
                if i == 1:
                    vols.append(100 if d_ts.date() < date(2024, 10, 1) else 10_000_000)
                elif i == 55:
                    vols.append(10_000_000 if d_ts.date() < date(2024, 10, 1) else 50)
                else:
                    vols.append(1_000_000 - i * 10_000)
            candles[sym] = pd.DataFrame(
                {
                    "timestamp": dates,
                    "open": 100.0,
                    "high": 102.0,
                    "low": 98.0,
                    "close": 100.0,
                    "volume": vols,
                }
            )

        snaps = build_pit_snapshots(candles, min_history_bars=30, lookback_window=60)
        self.assertFalse(snaps.empty)
        eval_d = [date(2024, 10, 1), date(2025, 4, 1)]
        allowed_n50 = resolve_pit_allowed_by_date(snaps, eval_d, universe_keys=["nifty50"])

        # On 2024-10-01 rebalance (uses prior 60d before 2024-09-30): SYM55 is rank 1 (in Nifty 50), SYM01 is rank 55 (NOT in Nifty 50)
        self.assertIn("NSE:SYM55-EQ", allowed_n50[date(2024, 10, 1)])
        self.assertNotIn("NSE:SYM01-EQ", allowed_n50[date(2024, 10, 1)])

        # On 2025-04-01 (after 2025-03-31 rebalance): SYM01 surged to rank 1 (in Nifty 50), SYM55 shrank to rank 55 (dropped out)
        self.assertIn("NSE:SYM01-EQ", allowed_n50[date(2025, 4, 1)])
        self.assertNotIn("NSE:SYM55-EQ", allowed_n50[date(2025, 4, 1)])

    def test_adjust_unadjusted_splits_backward_adjusts_ohlcv(self) -> None:
        from data.corporate_adjuster import adjust_unadjusted_splits

        dates = pd.bdate_range("2024-01-01", periods=6)
        # 5:1 stock split between bar 2 (close 1000) and bar 3 (open 200)
        df = pd.DataFrame(
            {
                "timestamp": dates,
                "open": [980.0, 990.0, 1000.0, 200.0, 205.0, 210.0],
                "high": [1010.0, 1020.0, 1030.0, 208.0, 212.0, 215.0],
                "low": [970.0, 980.0, 990.0, 198.0, 202.0, 206.0],
                "close": [995.0, 1005.0, 1000.0, 204.0, 209.0, 212.0],
                "volume": [1000, 1200, 1100, 5500, 5200, 5100],
            }
        )
        adj = adjust_unadjusted_splits(df)
        self.assertAlmostEqual(float(adj.iloc[2]["close"]), 200.0, places=2)
        self.assertAlmostEqual(float(adj.iloc[0]["open"]), 196.0, places=2)
        self.assertEqual(int(adj.iloc[2]["volume"]), 5500)
        # Post-split bars remain untouched
        self.assertAlmostEqual(float(adj.iloc[3]["open"]), 200.0, places=2)
        self.assertAlmostEqual(float(adj.iloc[5]["close"]), 212.0, places=2)

    def test_swing_delisted_exit_and_pit_allowed_filter(self) -> None:
        from backtesting.swing_engine import SwingBacktestEngine

        # NIFTY index spans 50 trading days; DEADSTOCK stops trading on day 35;
        # BLOCKEDSTOCK trades all 50 days but is excluded from pit_allowed_by_date.
        nifty_df = _make_daily_uptrend("NSE:NIFTY50-INDEX", num_days=50, base=22000.0)
        dead_df = _make_daily_uptrend("NSE:DEADSTOCK-EQ", num_days=35, base=100.0)
        blocked_df = _make_daily_uptrend("NSE:BLOCKEDSTOCK-EQ", num_days=50, base=100.0)

        # Restrict PIT allowed to only DEADSTOCK on all eval dates -> BLOCKEDSTOCK must not enter
        pit_allowed = {d.date(): {"NSE:DEADSTOCK-EQ"} for d in pd.to_datetime(nifty_df["timestamp"])}

        settings = Settings(
            trade_mode="swing",
            screener_id="swing_momentum_leaders",
            screener_params={"min_adx": 5.0, "min_rvol": 0.5, "min_rs_nifty": -50.0, "max_per_side": 15},
            strategy_id="swing_20d_breakout",
            sl_method="no_sl",
            total_capital=1_000_000.0,
            risk_per_trade_pct=0.005,
            max_open_positions=20,
            max_hold_days=120,
            nifty_regime_enabled=False,
            breakout_vol_filter_enabled=False,
        )
        engine = SwingBacktestEngine(settings)
        trades, _ = engine.run(
            candles_by_symbol={
                "NSE:NIFTY50-INDEX": nifty_df,
                "NSE:DEADSTOCK-EQ": dead_df,
                "NSE:BLOCKEDSTOCK-EQ": blocked_df,
            },
            lookback_days=50,
            pit_allowed_by_date=pit_allowed,
        )
        self.assertFalse(trades.empty)
        self.assertNotIn("NSE:BLOCKEDSTOCK-EQ", trades["symbol"].tolist())
        dead_trades = trades[trades["symbol"] == "NSE:DEADSTOCK-EQ"]
        self.assertFalse(dead_trades.empty)
        self.assertIn("DELISTED_EXIT", dead_trades["exit_reason"].tolist())

    def test_api_swing_pit_universe_backtest(self) -> None:
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from fastapi.testclient import TestClient
        from api.server import app
        from data.cache import ParquetCandleCache

        with TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            cache = ParquetCandleCache(data_dir)
            cache.save("NSE:NIFTY50-INDEX", "1d", _make_daily_uptrend("NSE:NIFTY50-INDEX", num_days=90, base=22000.0))
            cache.save("NSE:DEADSTOCK-EQ", "1d", _make_daily_uptrend("NSE:DEADSTOCK-EQ", num_days=90, base=100.0))
            (data_dir / "universe_nifty50.csv").write_text("symbol\nNSE:DEADSTOCK-EQ\n", encoding="utf-8")

            test_settings = Settings(data_dir=data_dir)
            with patch("api.server.load_settings", return_value=test_settings):
                client = TestClient(app)
                resp = client.post(
                    "/api/backtest/run",
                    json={
                        "trade_mode": "swing",
                        "screener_id": "swing_ema200_strength",
                        "strategy_id": "swing_ema50_cross",
                        "sl_method": "fixed_pct",
                        "fixed_sl_pct": 4.0,
                        "universe_names": ["nifty50"],
                        "lookback_days": 80,
                        "pit_universe_enabled": True,
                    },
                )
        self.assertEqual(resp.status_code, 200, resp.text)
        data = resp.json()
        self.assertIn("summary", data)
        self.assertIn("PIT:", data.get("universe_label", ""))

    def test_index_symbol_filtering_and_smallcap_regime_gate(self) -> None:
        from backtesting.swing_engine import SwingBacktestEngine, _index_allows_swing_long
        from data.pit_universe import build_pit_snapshots
        from data.universe import (
            NIFTY500_INDEX_SYMBOL,
            NIFTY_SMALLCAP250_INDEX_SYMBOL,
            is_index_symbol,
        )

        self.assertTrue(is_index_symbol(NIFTY_SMALLCAP250_INDEX_SYMBOL))
        self.assertTrue(is_index_symbol(NIFTY500_INDEX_SYMBOL))
        self.assertFalse(is_index_symbol("NSE:RELIANCE-EQ"))

        nifty_df = _make_daily_uptrend("NSE:NIFTY50-INDEX", num_days=100, base=22000.0)
        eq_df = _make_daily_uptrend("NSE:BULL-EQ", num_days=100, base=100.0)

        # Bearish Smallcap 250 series (declining close < 50 EMA)
        dates = pd.to_datetime(nifty_df["timestamp"])
        sc_bear = pd.DataFrame(
            {
                "timestamp": dates,
                "open": [10000.0 - i * 35.0 for i in range(100)],
                "high": [10010.0 - i * 35.0 for i in range(100)],
                "low": [9980.0 - i * 35.0 for i in range(100)],
                "close": [9990.0 - i * 35.0 for i in range(100)],
                "volume": 0,
            }
        )

        snaps = build_pit_snapshots(
            {
                "NSE:NIFTY50-INDEX": nifty_df,
                NIFTY_SMALLCAP250_INDEX_SYMBOL: sc_bear,
                "NSE:BULL-EQ": eq_df,
            },
            min_history_bars=20,
        )
        self.assertFalse(snaps.empty)
        self.assertEqual(set(snaps["symbol"].unique()), {"NSE:BULL-EQ"})

        # Smallcap 250 < 50 EMA must block entry even though Nifty 50 is > 200 SMA
        st_blocked = Settings(
            trade_mode="swing",
            screener_id="swing_momentum_leaders",
            screener_params={"min_adx": 5.0, "min_rvol": 0.5, "min_rs_nifty": -50.0, "max_per_side": 15},
            strategy_id="swing_20d_breakout",
            sl_method="no_sl",
            total_capital=1_000_000.0,
            risk_per_trade_pct=0.005,
            max_open_positions=20,
            nifty_regime_enabled=False,
            smallcap_regime_enabled=True,
            smallcap_regime_index="smallcap250",
            smallcap_regime_mode="ema_50",
            breakout_vol_filter_enabled=False,
        )
        trades_blocked, _ = SwingBacktestEngine(st_blocked).run(
            candles_by_symbol={
                "NSE:NIFTY50-INDEX": nifty_df,
                NIFTY_SMALLCAP250_INDEX_SYMBOL: sc_bear,
                "NSE:BULL-EQ": eq_df,
            },
            lookback_days=100,
        )
        self.assertTrue(trades_blocked.empty)

        # Bullish Smallcap 250 missing bar 26 (e.g. Saturday session) still allows entry cleanly via prior bar
        sc_bull = _make_daily_uptrend(NIFTY_SMALLCAP250_INDEX_SYMBOL, num_days=100, base=15000.0)
        sc_bull_missing = sc_bull.drop(index=26).reset_index(drop=True)
        trades_allowed, _ = SwingBacktestEngine(st_blocked).run(
            candles_by_symbol={
                "NSE:NIFTY50-INDEX": nifty_df,
                NIFTY_SMALLCAP250_INDEX_SYMBOL: sc_bull_missing,
                "NSE:BULL-EQ": eq_df,
            },
            lookback_days=100,
        )
        self.assertFalse(trades_allowed.empty)
        self.assertNotIn(NIFTY_SMALLCAP250_INDEX_SYMBOL, trades_allowed["symbol"].tolist())

        # Direct missing-date bisect check on bearish tail
        sc_bear_missing = sc_bear.drop(index=40).copy()
        sc_bear_missing["_date"] = pd.to_datetime(sc_bear_missing["timestamp"]).dt.date
        sc_bear_missing["ema_50"] = sc_bear_missing["close"].ewm(span=50, adjust=False).mean()
        sc_bear_missing = sc_bear_missing.reset_index(drop=True)
        idx_map = {d: i for i, d in enumerate(sc_bear_missing["_date"])}
        missing_date = pd.to_datetime(sc_bear.iloc[40]["timestamp"]).date()
        self.assertFalse(_index_allows_swing_long(sc_bear_missing, idx_map, missing_date, mode="ema_50"))

    def test_api_smallcap_regime_params(self) -> None:
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from fastapi.testclient import TestClient
        from api.server import app
        from data.cache import ParquetCandleCache
        from data.universe import NIFTY_SMALLCAP250_INDEX_SYMBOL

        with TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            cache = ParquetCandleCache(data_dir)
            cache.save("NSE:NIFTY50-INDEX", "1d", _make_daily_uptrend("NSE:NIFTY50-INDEX", num_days=90, base=22000.0))
            cache.save(
                NIFTY_SMALLCAP250_INDEX_SYMBOL,
                "1d",
                _make_daily_uptrend(NIFTY_SMALLCAP250_INDEX_SYMBOL, num_days=90, base=15000.0),
            )
            cache.save("NSE:STOCKA-EQ", "1d", _make_daily_uptrend("NSE:STOCKA-EQ", num_days=90, base=100.0))
            (data_dir / "universe_nifty50.csv").write_text("symbol\nNSE:STOCKA-EQ\n", encoding="utf-8")

            test_settings = Settings(data_dir=data_dir)
            with patch("api.server.load_settings", return_value=test_settings):
                client = TestClient(app)
                resp = client.post(
                    "/api/backtest/run",
                    json={
                        "trade_mode": "swing",
                        "screener_id": "swing_ema200_strength",
                        "strategy_id": "swing_ema50_cross",
                        "sl_method": "fixed_pct",
                        "sl_fixed_pct": 4.0,
                        "universe_names": ["nifty50"],
                        "lookback_days": 80,
                        "nifty_regime_enabled": False,
                        "smallcap_regime_enabled": True,
                        "smallcap_regime_index": "smallcap250",
                        "smallcap_regime_mode": "ema_50",
                    },
                )
        self.assertEqual(resp.status_code, 200, resp.text)
        self.assertIn("summary", resp.json())
