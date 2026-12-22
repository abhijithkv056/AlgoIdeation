"""CLI entrypoint for local paper runs or headless server execution."""

from __future__ import annotations

import argparse
from dataclasses import replace

from common.config import load_settings
from common.logger import get_logger
from live.engine import LiveTradingEngine


def main() -> None:
    parser = argparse.ArgumentParser(description="Run NSE 500 live/paper trading engine.")
    parser.add_argument("--mode", choices=["paper", "live"], default=None, help="Override TRADING_MODE.")
    parser.add_argument(
        "--run-once",
        action="store_true",
        help="Run a single local paper session immediately instead of starting the IST scheduler.",
    )
    args = parser.parse_args()

    settings = load_settings()
    if args.mode is not None:
        settings = replace(settings, trading_mode=args.mode)

    logger = get_logger("run_live", settings.log_dir)
    engine = LiveTradingEngine(settings, logger=logger)

    if args.run_once or settings.run_env == "local":
        if settings.trading_mode == "live" and args.run_once:
            logger.error("--run-once is only supported in paper mode for safety.")
            return
        engine.run_local_paper_session()
    else:
        engine.start_server_scheduler()


if __name__ == "__main__":
    main()
