"""Integration tests for screener, Long/Short signals, and isolated backtest engine."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from backtesting.engine import BacktestEngine
from common.config import Settings
from data.sample_generator import generate_synthetic_intraday
from experiments.store import ExperimentStore
from screeners import list_screeners
from strategies import list_strategies
from strategies.indicators import add_intraday_atr, add_intraday_emas, add_intraday_vwap, add_swing_levels
from strategies.stop_loss import compute_trailed_stop_loss, resolve_initial_stop_loss


class TestBacktestIntegration(unittest.TestCase):
    def test_end_to_end_synthetic_backtest(self) -> None:
        symbols = ["NSE:RELIANCE-EQ", "NSE:TCS-EQ", "NSE:HDFCBANK-EQ", "NSE:INFY-EQ", "NSE:SBIN-EQ"]
        candles = generate_synthetic_intraday(symbols=symbols, num_days=15, seed=7)
        settings = Settings(
            total_capital=100_000.0,
            risk_per_trade_pct=0.005,
            max_daily_loss_pct=0.02,
            max_trades_per_day=3,
        )
        engine = BacktestEngine(settings)
        trades_df, summary = engine.run(candles)

        self.assertEqual(summary.trading_days, 15)
        self.assertGreaterEqual(summary.total_trades, 0)
        if not trades_df.empty:
            self.assertTrue({"LONG", "SHORT"}.issuperset(set(trades_df["direction"].unique())))
            self.assertGreaterEqual(summary.total_charges, 0.0)

        _, summary_5d = engine.run(candles, lookback_days=5)
        self.assertEqual(summary_5d.trading_days, 5)

    def test_experiment_store_versioning(self) -> None:
        symbols = ["NSE:RELIANCE-EQ", "NSE:TCS-EQ", "NSE:INFY-EQ"]
        candles = generate_synthetic_intraday(symbols=symbols, num_days=10, seed=11)
        settings = Settings(total_capital=100_000.0)
        trades_df, summary = BacktestEngine(settings).run(candles)

        with tempfile.TemporaryDirectory() as tmp:
            store = ExperimentStore(Path(tmp))
            r1 = store.save_run(settings, summary, trades_df, universe_limit=50, lookback_days=10, hypothesis="h1")
            r2 = store.save_run(settings, summary, trades_df, universe_limit=50, lookback_days=10, hypothesis="h2")
            self.assertEqual(r1["version"], "v0001")
            self.assertEqual(r2["version"], "v0002")
            listed = store.list_experiments(limit=5)
            self.assertEqual([x["version"] for x in listed], ["v0002", "v0001"])

    def test_plugin_registries_and_interval_screener(self) -> None:
        screener_ids = {s["id"] for s in list_screeners()}
        strategy_ids = {s["id"] for s in list_strategies()}
        self.assertTrue(
            {"opening_rvol_vwap", "liquid_rvol_leaders", "opening_30m_rvol", "nr7_compression", "adx_trend_movers"}.issubset(
                screener_ids
            )
        )
        self.assertTrue(
            {
                "orb_vwap_breakout",
                "orb_retest",
                "vwap_rsi_confluence",
                "nr7_prevday_breakout",
                "supertrend_adx_inside_bar",
            }.issubset(strategy_ids)
        )

        symbols = ["NSE:RELIANCE-EQ", "NSE:TCS-EQ", "NSE:INFY-EQ"]
        candles = generate_synthetic_intraday(symbols=symbols, num_days=10, seed=19)
        settings = Settings(
            total_capital=100_000.0,
            screener_id="periodic_momentum",
            strategy_id="orb_atr_breakout",
        )
        _, summary = BacktestEngine(settings).run(candles)
        self.assertEqual(summary.trading_days, 10)

    def test_stop_loss_strategies_and_trail_modes(self) -> None:
        candles = generate_synthetic_intraday(symbols=["NSE:RELIANCE-EQ"], num_days=5, seed=3)
        df = add_swing_levels(add_intraday_emas(add_intraday_atr(add_intraday_vwap(candles["NSE:RELIANCE-EQ"]))))
        idx = len(df) - 1
        entry = float(df.iloc[idx]["close"])
        default_sl = entry * 0.99

        for method in ("orb_opposite", "ema_20", "ema_9", "swing_atr", "atr_multiple", "vwap_atr"):
            sl = resolve_initial_stop_loss(method, df, idx, entry, "LONG", default_sl, atr_mult=2.0)
            self.assertLess(sl, entry)

        trailed = compute_trailed_stop_loss(
            trail_mode="chandelier_atr",
            current_sl=default_sl,
            entry_price=entry,
            initial_sl=default_sl,
            direction="LONG",
            bar=df.iloc[idx],
            best_extreme=entry * 1.03,
            breakeven_r=1.0,
            trail_start_r=1.5,
            chandelier_atr_mult=2.0,
        )
        self.assertGreaterEqual(trailed, entry)

    def test_annualized_return_and_xirr(self) -> None:
        from datetime import date, datetime
        import pandas as pd
        from backtesting.metrics import compute_backtest_summary

        trades_df = pd.DataFrame(
            [
                {
                    "date": date(2026, 12, 31),
                    "entry_time": datetime(2026, 1, 1, 9, 15),
                    "exit_time": datetime(2026, 12, 31, 15, 15),
                    "entry_price": 1000.0,
                    "quantity": 100,
                    "gross_pnl": 10_200.0,
                    "charges": 200.0,
                    "net_pnl": 10_000.0,
                }
            ]
        )
        summary = compute_backtest_summary(
            trades_df,
            initial_capital=100_000.0,
            trading_days=252,
            start_date=date(2026, 1, 1),
            end_date=date(2026, 12, 31),
        )
        self.assertAlmostEqual(summary.annualized_return_pct, 10.0, delta=0.2)
        self.assertAlmostEqual(summary.xirr_pct, 10.0, delta=0.2)


if __name__ == "__main__":
    unittest.main()
