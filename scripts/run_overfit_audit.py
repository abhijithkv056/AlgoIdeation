"""CLI runner for the 750-stock Swing Strategy Overfit Audit."""

from __future__ import annotations

from datetime import datetime

from backtesting.swing_engine import prepare_daily_candles
from common.config import load_settings
from common.logger import get_logger
from common.time_utils import IST
from experiments.ema_swing_sweep import load_all_750_daily
from experiments.overfit_audit import run_overfit_audit


def main() -> None:
    settings = load_settings()
    logger = get_logger("overfit_audit", settings.log_dir)
    logger.info("Loading 750 stocks + Nifty 50 1D candles for Overfit Audit...")
    candles = load_all_750_daily(settings.data_dir)
    prepared_all = prepare_daily_candles(candles, lookback_days=1250)

    df = run_overfit_audit(settings, candles, prepared_all, max_workers=4, logger=logger)
    out_dir = settings.data_dir / "experiments" / "sweeps"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(IST).strftime("%Y%m%d_%H%M%S")
    csv_path = out_dir / f"overfit_audit_{stamp}.csv"
    df.to_csv(csv_path, index=False)

    print(f"Saved audit results to: {csv_path}")
    for cat, sub in df.groupby("category"):
        print(f"\n=== {cat} ===")
        print(
            sub[
                ["case", "trades", "win_rate_pct", "pf", "net_pnl", "return_pct", "cagr_pct", "closed_dd_pct", "mtm_dd_pct", "nifty_ret_pct"]
            ].to_string(index=False)
        )


if __name__ == "__main__":
    main()
