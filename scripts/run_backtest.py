"""CLI to run the isolated backtesting engine on cached Parquet data."""

from __future__ import annotations

import argparse

from backtesting.engine import BacktestEngine
from common.config import load_settings
from common.logger import get_logger
from data.cache import ParquetCandleCache
from data.sample_generator import generate_synthetic_intraday
from data.universe import load_mis_eligible_symbols, load_nse500_universe
from experiments.store import ExperimentStore


def main() -> None:
    parser = argparse.ArgumentParser(description="Run NSE 500 intraday backtest.")
    parser.add_argument("--timeframe", default="5m", help="Cached timeframe folder (default: 5m).")
    parser.add_argument("--use-sample-if-empty", action="store_true", help="Auto-generate sample data if cache is empty.")
    parser.add_argument("--hypothesis", default="", help="Optional hypothesis note saved with this experiment version.")
    args = parser.parse_args()

    settings = load_settings()
    logger = get_logger("run_backtest", settings.log_dir)
    cache = ParquetCandleCache(settings.data_dir)

    cached_symbols = cache.list_symbols(args.timeframe)
    if not cached_symbols and args.use_sample_if_empty:
        logger.info("Cache empty; generating 30 days of synthetic data for local backtest...")
        symbols = load_nse500_universe(settings.data_dir / "nse500.csv")
        candles = generate_synthetic_intraday(symbols=symbols, num_days=30, cache=cache)
    else:
        candles = {}
        for sym in cached_symbols:
            df = cache.load(sym, args.timeframe)
            if df is not None:
                candles[sym] = df

    if not candles:
        logger.error("No cached data found. Run `python scripts/fetch_data.py --source sample` first.")
        return

    mis_eligible = load_mis_eligible_symbols(settings.data_dir / "mis_eligible.csv")
    engine = BacktestEngine(settings)
    trades_df, summary = engine.run(candles, mis_eligible=mis_eligible)

    settings.reports_dir.mkdir(parents=True, exist_ok=True)
    if not trades_df.empty:
        trades_df.to_csv(settings.reports_dir / "backtest_trades.csv", index=False)

    exp = ExperimentStore(settings.data_dir).save_run(
        settings=settings,
        summary=summary,
        trades_df=trades_df,
        hypothesis=args.hypothesis,
        source="cli",
    )
    logger.info("Saved experiment %s", exp["version"])

    logger.info("=== BACKTEST SUMMARY ===")
    logger.info("Initial Capital : INR %.2f", summary.initial_capital)
    logger.info("Final Capital   : INR %.2f", summary.final_capital)
    logger.info("Trading Days    : %d", summary.trading_days)
    logger.info("Total Trades    : %d (avg %.2f/day)", summary.total_trades, summary.avg_trades_per_day)
    logger.info("Win Rate        : %.2f%%", summary.win_rate_pct)
    logger.info("Profit Factor   : %s", summary.profit_factor)
    logger.info("Gross P&L       : INR %.2f", summary.gross_pnl)
    logger.info("Total Charges   : INR %.2f", summary.total_charges)
    logger.info("Net P&L         : INR %.2f", summary.net_pnl)
    logger.info("Max Drawdown    : %.2f%%", summary.max_drawdown_pct)


if __name__ == "__main__":
    main()
