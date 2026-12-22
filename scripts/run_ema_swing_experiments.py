"""Standalone CLI for 750-stock controlled swing experiments on 200 EMA Strength + 50 EMA Crossover."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from backtesting.swing_engine import prepare_daily_candles
from common.config import load_settings
from common.logger import get_logger
from common.time_utils import IST
from experiments.ema_swing_sweep import (
    analyze_trades_forensics,
    build_batch1_specs,
    build_batch2_specs,
    build_batch3_v2_comparison_specs,
    load_all_750_daily,
    run_swing_sweep,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 750-stock swing controlled experiment batches.")
    parser.add_argument("--batch", choices=["batch1", "batch2", "batch3", "all"], default="all")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    settings = load_settings()
    logger = get_logger("ema_swing_sweep", settings.log_dir)
    logger.info("Loading all 750 stocks + Nifty 50 1D candles...")
    candles = load_all_750_daily(settings.data_dir)
    logger.info("Preparing daily indicators once for %d symbols (1250d lookback)...", len(candles))
    prepared_all = prepare_daily_candles(candles, lookback_days=1250)
    prepared, date_to_idx, _ = prepared_all

    out_dir = settings.data_dir / "experiments" / "sweeps"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(IST).strftime("%Y%m%d_%H%M%S")

    if args.batch in {"batch1", "all"}:
        b1_specs = build_batch1_specs()
        logger.info("Running Batch 1 (%d specs)...", len(b1_specs))
        b1_df, b1_trades = run_swing_sweep(settings, b1_specs, candles, prepared_all, max_workers=args.workers, logger=logger)
        b1_path = out_dir / f"ema_swing_batch1_{stamp}.csv"
        b1_df.to_csv(b1_path, index=False)
        logger.info("Batch 1 saved to %s", b1_path)

        # Print top 10 for 2Y and 5Y
        for lb in (500, 1250):
            sub = b1_df[b1_df["lookback_d"] == lb].sort_values(
                ["cagr_pct", "closed_dd_pct"], ascending=[False, True]
            ).head(10)
            print(f"\n=== BATCH 1 TOP 10 ({lb}d) ===")
            print(sub[["name", "trades", "win_rate", "pf", "net_pnl", "cagr_pct", "closed_dd_pct", "mtm_dd_pct", "hold_mode_pct", "nifty_cagr_pct"]].to_string(index=False))

        # Run forensics on the best 2Y and 5Y runs
        best_2y = b1_df[b1_df["lookback_d"] == 500].iloc[0]["name"]
        best_5y = b1_df[b1_df["lookback_d"] == 1250].iloc[0]["name"]
        forensics = {
            "baseline_2Y_SL4_H124": analyze_trades_forensics(b1_trades.get("B1_2Y_SL4pct_H124"), prepared, date_to_idx),
            f"best_2Y_{best_2y}": analyze_trades_forensics(b1_trades.get(best_2y), prepared, date_to_idx),
            f"best_5Y_{best_5y}": analyze_trades_forensics(b1_trades.get(best_5y), prepared, date_to_idx),
        }
        f_path = out_dir / f"ema_swing_forensics_{stamp}.json"
        f_path.write_text(json.dumps(forensics, indent=2), encoding="utf-8")
        print(f"\nForensics saved to {f_path}")

    if args.batch in {"batch2", "all"}:
        # Use top logical SL + Hold configurations discovered from Batch 1
        top_cfgs = [
            ("NoSL_H90", {"sl_method": "no_sl", "max_hold_days": 90, "nifty_regime_enabled": False, "trail_sl_enabled": False}),
            ("SL6_HOff", {"sl_method": "fixed_pct", "sl_fixed_pct": 6.0, "max_hold_days": 0, "nifty_regime_enabled": False, "trail_sl_enabled": False}),
            ("ATR2.0_H90", {"sl_method": "atr_multiple", "sl_atr_mult": 2.0, "max_hold_days": 90, "nifty_regime_enabled": False, "trail_sl_enabled": False}),
            ("SL4_H90", {"sl_method": "fixed_pct", "sl_fixed_pct": 4.0, "max_hold_days": 90, "nifty_regime_enabled": False, "trail_sl_enabled": False}),
        ]
        b2_specs = build_batch2_specs(top_cfgs)
        logger.info("Running Batch 2 (%d specs)...", len(b2_specs))
        b2_df, _ = run_swing_sweep(settings, b2_specs, candles, prepared_all, max_workers=args.workers, logger=logger)
        b2_path = out_dir / f"ema_swing_batch2_{stamp}.csv"
        b2_df.to_csv(b2_path, index=False)
        logger.info("Batch 2 saved to %s", b2_path)
        for lb in (250, 500, 1250):
            sub = b2_df[b2_df["lookback_d"] == lb].sort_values(
                ["cagr_pct", "closed_dd_pct"], ascending=[False, True]
            ).head(10)
            print(f"\n=== BATCH 2 TOP 10 ({lb}d) ===")
            print(sub[["name", "trades", "win_rate", "pf", "net_pnl", "cagr_pct", "closed_dd_pct", "mtm_dd_pct", "nifty_flt", "trail_sl", "nifty_cagr_pct"]].to_string(index=False))

    if args.batch in {"batch3", "all"}:
        b3_specs = build_batch3_v2_comparison_specs()
        logger.info("Running Batch 3 V1 vs V2 (%d specs)...", len(b3_specs))
        b3_df, _ = run_swing_sweep(settings, b3_specs, candles, prepared_all, max_workers=args.workers, logger=logger)
        b3_path = out_dir / f"ema_swing_batch3_v2_{stamp}.csv"
        b3_df.to_csv(b3_path, index=False)
        logger.info("Batch 3 saved to %s", b3_path)
        for lb in (250, 500, 1250):
            sub = b3_df[b3_df["lookback_d"] == lb].sort_values(["cagr_pct", "closed_dd_pct"], ascending=[False, True])
            print(f"\n=== BATCH 3 V1 vs V2 ({lb}d) ===")
            print(sub[["name", "trades", "win_rate", "pf", "charges", "net_pnl", "cagr_pct", "closed_dd_pct", "mtm_dd_pct", "nifty_cagr_pct"]].to_string(index=False))


if __name__ == "__main__":
    main()
