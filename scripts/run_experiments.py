"""Standalone async CLI to run controlled multi-strategy experiment sweeps without blocking UI."""

from __future__ import annotations

import argparse
import asyncio

from common.config import load_settings
from common.logger import get_logger
from experiments.runner import AsyncSweepRunner, default_6m_nse500_matrix


async def _run(days: int, universe: int | None, workers: int) -> None:
    settings = load_settings()
    logger = get_logger("run_experiments", settings.log_dir)
    specs = default_6m_nse500_matrix()
    logger.info(
        "Starting async controlled sweep: %d experiments | universe=%s | days=%d | workers=%d",
        len(specs),
        universe or "ALL(500)",
        days,
        workers,
    )
    runner = AsyncSweepRunner(settings, max_workers=workers, logger=logger)
    payload = await runner.run_sweep(specs=specs, universe_limit=universe, lookback_days=days)

    logger.info("=== EXPERIMENT LEADERBOARD (%s) ===", payload["sweep_id"])
    for idx, row in enumerate(payload["results"], start=1):
        logger.info(
            "#%2d %-26s | %s | Trades=%3d (%.2f/d) | Win=%.1f%% | PF=%s | Chg=%.0f | Net=%.2f | DD=%.2f%%",
            idx,
            row["name"],
            row["version"],
            row["total_trades"],
            row["avg_trades_per_day"],
            row["win_rate_pct"],
            row["profit_factor"],
            row["total_charges"],
            row["net_pnl"],
            row["max_drawdown_pct"],
        )
    logger.info("Saved leaderboard CSV: %s", payload["csv_path"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Run async controlled experiment sweeps.")
    parser.add_argument("--days", type=int, default=125, help="Trading days lookback (~125 = 6 months).")
    parser.add_argument("--universe", type=int, default=None, help="Top N stocks by market cap (default: all 500).")
    parser.add_argument("--workers", type=int, default=4, help="Concurrent worker threads (default: 4).")
    args = parser.parse_args()

    asyncio.run(_run(days=args.days, universe=args.universe, workers=args.workers))


if __name__ == "__main__":
    main()
