"""Unit tests for position sizing, daily loss kill-switch, and NSE MIS charges."""

from __future__ import annotations

import unittest
from datetime import datetime

from common.time_utils import IST
from risk.costs import calculate_leg_charges, calculate_round_trip_charges
from risk.guardrails import DailyRiskManager
from risk.position_sizer import calculate_position_size


class TestRiskModule(unittest.TestCase):
    def test_position_size_half_percent_risk(self) -> None:
        # Capital = 100,000, risk = 0.5% -> 500 INR; entry=1000, SL=990 (dist=10) -> 50 shares
        qty = calculate_position_size(100_000.0, entry_price=1000.0, stop_loss=990.0, risk_per_trade_pct=0.005)
        self.assertEqual(qty, 50)

    def test_position_size_invalid_stop_returns_zero(self) -> None:
        self.assertEqual(calculate_position_size(100_000.0, 500.0, 500.0), 0)

    def test_position_size_concurrent_available_capital_cap(self) -> None:
        # 5 open trades already locked 90,000 margin -> only 10,000 available at 2x = 20,000 notional
        qty = calculate_position_size(
            100_000.0,
            entry_price=1000.0,
            stop_loss=990.0,
            risk_per_trade_pct=0.005,
            max_leverage=2.0,
            available_capital=10_000.0,
        )
        self.assertEqual(qty, 20)
        # If available_capital is 0, 6th trade is blocked (0 qty)
        self.assertEqual(
            calculate_position_size(100_000.0, 1000.0, 990.0, 0.005, 2.0, available_capital=0.0),
            0,
        )

    def test_zero_brokerage_reduces_charges(self) -> None:
        fyers_cost = calculate_round_trip_charges(1000.0, 1010.0, 100, "LONG", zero_brokerage=False)
        zero_cost = calculate_round_trip_charges(1000.0, 1010.0, 100, "LONG", zero_brokerage=True)
        # Saves 20 + 20 + 18% GST = 47.20
        self.assertAlmostEqual(fyers_cost - zero_cost, 47.20, places=2)

    def test_nse_mis_charges_asymmetry(self) -> None:
        buy = calculate_leg_charges(1000.0, 100, "BUY", slippage_pct=0.0)
        sell = calculate_leg_charges(1000.0, 100, "SELL", slippage_pct=0.0)
        self.assertEqual(buy.stt, 0.0)
        self.assertGreater(buy.stamp_duty, 0.0)
        self.assertGreater(sell.stt, 0.0)
        self.assertEqual(sell.stamp_duty, 0.0)

        rt = calculate_round_trip_charges(1000.0, 1020.0, 100, "LONG", slippage_pct=0.0003)
        self.assertGreater(rt, 0.0)

        rt_admin = calculate_round_trip_charges(
            1000.0, 1020.0, 100, "LONG", slippage_pct=0.0003, is_admin_square_off=True
        )
        self.assertAlmostEqual(rt_admin - rt, 59.0, places=2)

    def test_daily_kill_switch_at_two_percent(self) -> None:
        mgr = DailyRiskManager(total_capital=100_000.0, max_daily_loss_pct=0.02, max_trades_per_day=5)
        t = datetime(2026, 1, 5, 10, 0, tzinfo=IST)
        self.assertTrue(mgr.can_open_trade(t)[0])
        mgr.record_closed_trade(-2000.0)
        allowed, reason = mgr.can_open_trade(t)
        self.assertFalse(allowed)
        self.assertIn("Daily loss limit", reason)

    def test_entry_cutoff_after_1330_ist(self) -> None:
        mgr = DailyRiskManager(total_capital=100_000.0, entry_cutoff_enabled=True)
        late = datetime(2026, 1, 5, 13, 35, tzinfo=IST)
        self.assertFalse(mgr.can_open_trade(late)[0])

    def test_asymmetric_limit_target_exit_slippage(self) -> None:
        sym = calculate_round_trip_charges(1000.0, 1020.0, 100, "LONG", slippage_pct=0.00015)
        lim_tgt = calculate_round_trip_charges(
            1000.0, 1020.0, 100, "LONG", slippage_pct=0.00015, exit_slippage_pct=0.0
        )
        # Exit turnover = 102,000 * 0.00015 = 15.30 saved when TARGET fills via resting limit order
        self.assertAlmostEqual(sym - lim_tgt, 102_000.0 * 0.00015, places=2)


if __name__ == "__main__":
    unittest.main()
