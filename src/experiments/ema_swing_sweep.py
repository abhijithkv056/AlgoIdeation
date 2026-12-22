"""Controlled 750-stock swing experiment sweep & forensics for 200 EMA Strength + 50 EMA Crossover."""

from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field, replace
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backtesting.swing_engine import SwingBacktestEngine, prepare_daily_candles
from common.config import Settings
from common.time_utils import IST
from data.cache import ParquetCandleCache
from data.universe import NIFTY50_INDEX_SYMBOL, load_universe_symbols
from experiments.store import ExperimentStore


@dataclass(frozen=True)
class SwingSweepSpec:
    """Single controlled experiment configuration."""

    name: str
    batch: str
    lookback_days: int
    hypothesis: str
    overrides: dict[str, Any] = field(default_factory=dict)


def load_all_750_daily(data_dir: Path) -> dict[str, pd.DataFrame]:
    """Load cached 1D candles for all 750 NSE stocks plus Nifty 50."""
    cache = ParquetCandleCache(data_dir)
    symbols = load_universe_symbols(data_dir, universe_name=None, limit=None)
    candles: dict[str, pd.DataFrame] = {}
    for sym in [*symbols, NIFTY50_INDEX_SYMBOL]:
        df = cache.load(sym, "1d")
        if df is not None and not df.empty:
            candles[sym] = df
    return candles


def _compute_mtm_and_hold_metrics(
    trades_df: pd.DataFrame,
    prepared: dict[str, pd.DataFrame],
    date_to_idx: dict[str, dict[date, int]],
    eval_dates: list[date],
    initial_capital: float,
    max_open_positions: int,
) -> dict[str, float]:
    """Compute true daily Mark-to-Market Max Drawdown and hold-mode slot utilization."""
    if trades_df.empty or not eval_dates:
        return {
            "mtm_max_dd_pct": 0.0,
            "avg_open_slots": 0.0,
            "hold_mode_days_pct": 0.0,
            "win_median_hold_d": 0.0,
            "loss_median_hold_d": 0.0,
            "long_win_count": 0,
            "long_win_net_pnl": 0.0,
        }

    # Pre-extract trade intervals
    t_rows: list[tuple[str, date, date, float, int, float]] = []
    for _, r in trades_df.iterrows():
        en_d = pd.to_datetime(r["entry_time"]).date()
        ex_d = pd.to_datetime(r["exit_time"]).date()
        t_rows.append((
            str(r["symbol"]),
            en_d,
            ex_d,
            float(r["entry_price"]),
            int(r["quantity"]),
            float(r["net_pnl"]),
        ))

    mtm_series: list[float] = []
    open_counts: list[int] = []
    for d in eval_dates:
        realized = initial_capital
        unrealized = 0.0
        open_cnt = 0
        for sym, en_d, ex_d, ep, qty, net_pnl in t_rows:
            if ex_d <= d:
                realized += net_pnl
            elif en_d <= d < ex_d:
                open_cnt += 1
                idx = date_to_idx.get(sym, {}).get(d)
                if idx is not None:
                    close_p = float(prepared[sym].iloc[idx]["close"])
                    unrealized += (close_p - ep) * qty
        mtm_series.append(realized + unrealized)
        open_counts.append(open_cnt)

    s = pd.Series(mtm_series, dtype=float)
    peak = s.cummax().clip(lower=initial_capital)
    mtm_dd = float((((peak - s) / peak) * 100.0).max()) if not s.empty else 0.0

    sat_thresh = max(1, int(0.75 * max_open_positions)) if max_open_positions > 0 else 15
    hold_days_pct = (sum(1 for c in open_counts if c >= sat_thresh) / len(open_counts)) * 100.0
    avg_slots = sum(open_counts) / len(open_counts)

    wins = trades_df[trades_df["net_pnl"] > 0]
    losses = trades_df[trades_df["net_pnl"] <= 0]
    long_wins = wins[wins["bars_held"] >= 30]
    return {
        "mtm_max_dd_pct": round(mtm_dd, 2),
        "avg_open_slots": round(avg_slots, 2),
        "hold_mode_days_pct": round(hold_days_pct, 1),
        "win_median_hold_d": round(float(wins["bars_held"].median()), 1) if not wins.empty else 0.0,
        "loss_median_hold_d": round(float(losses["bars_held"].median()), 1) if not losses.empty else 0.0,
        "long_win_count": int(len(long_wins)),
        "long_win_net_pnl": round(float(long_wins["net_pnl"].sum()), 2) if not long_wins.empty else 0.0,
    }


def _nifty_benchmark(
    prepared: dict[str, pd.DataFrame],
    date_to_idx: dict[str, dict[date, int]],
    eval_dates: list[date],
) -> tuple[float, float]:
    nf = prepared.get(NIFTY50_INDEX_SYMBOL)
    nf_map = date_to_idx.get(NIFTY50_INDEX_SYMBOL, {})
    if nf is None or not eval_dates:
        return 0.0, 0.0
    valid = [d for d in eval_dates if d in nf_map]
    if len(valid) < 2:
        return 0.0, 0.0
    c0 = float(nf.iloc[nf_map[valid[0]]]["close"])
    c1 = float(nf.iloc[nf_map[valid[-1]]]["close"])
    if c0 <= 0:
        return 0.0, 0.0
    ret = ((c1 / c0) - 1.0) * 100.0
    yrs = max((valid[-1] - valid[0]).days / 365.25, 1.0 / 365.25)
    cagr = (((c1 / c0) ** (1.0 / yrs)) - 1.0) * 100.0
    return round(ret, 2), round(cagr, 2)


def build_batch1_specs() -> list[SwingSweepSpec]:
    """Batch 1: SL Strategy (% / ATR / No-SL) x Max Hold Days across 2Y and 5Y."""
    specs: list[SwingSweepSpec] = []
    sl_configs: list[tuple[str, dict[str, Any]]] = [
        ("SL4pct", {"sl_method": "fixed_pct", "sl_fixed_pct": 4.0}),
        ("SL6pct", {"sl_method": "fixed_pct", "sl_fixed_pct": 6.0}),
        ("SL8pct", {"sl_method": "fixed_pct", "sl_fixed_pct": 8.0}),
        ("SL10pct", {"sl_method": "fixed_pct", "sl_fixed_pct": 10.0}),
        ("ATR2.0", {"sl_method": "atr_multiple", "sl_atr_mult": 2.0}),
        ("ATR2.5", {"sl_method": "atr_multiple", "sl_atr_mult": 2.5}),
        ("NoSL", {"sl_method": "no_sl"}),
    ]
    hold_days_list = [40, 60, 90, 124, 0]
    for lb_label, lb in [("2Y", 500), ("5Y", 1250)]:
        for sl_label, sl_ov in sl_configs:
            for mh in hold_days_list:
                mh_label = f"H{mh}" if mh > 0 else "HOff"
                specs.append(
                    SwingSweepSpec(
                        name=f"B1_{lb_label}_{sl_label}_{mh_label}",
                        batch="batch1",
                        lookback_days=lb,
                        hypothesis=f"Batch1 {lb_label}: {sl_label} + max_hold_days={mh} (screener=63d, top=0)",
                        overrides={
                            "screener_id": "swing_ema200_strength",
                            "screener_params": {"min_above_ema200_days": 63, "max_per_side": 0},
                            "strategy_id": "swing_ema50_cross",
                            "strategy_params": {},
                            "max_hold_days": mh,
                            "nifty_regime_enabled": False,
                            "trail_sl_enabled": False,
                            **sl_ov,
                        },
                    )
                )
    return specs


def build_batch2_specs(top_sl_hold_configs: list[tuple[str, dict[str, Any]]]) -> list[SwingSweepSpec]:
    """Batch 2: Screener Days (42/63/90/126), Top Candidates (0/15/25), Nifty Regime & Trail SL A/B across 1Y/2Y/5Y."""
    specs: list[SwingSweepSpec] = []
    for cfg_label, cfg_ov in top_sl_hold_configs:
        for lb_label, lb in [("1Y", 250), ("2Y", 500), ("5Y", 1250)]:
            # 1) Vary min_above_ema200_days
            for days_above in (42, 63, 90, 126):
                specs.append(
                    SwingSweepSpec(
                        name=f"B2_{lb_label}_{cfg_label}_D{days_above}",
                        batch="batch2",
                        lookback_days=lb,
                        hypothesis=f"Batch2 {lb_label} {cfg_label}: min_above_ema200_days={days_above}",
                        overrides={
                            "strategy_id": "swing_ema50_cross",
                            "strategy_params": {},
                            **cfg_ov,
                            "screener_id": "swing_ema200_strength",
                            "screener_params": {"min_above_ema200_days": days_above, "max_per_side": 0},
                        },
                    )
                )
            # 2) Vary max_per_side (15, 25)
            for cap in (15, 25):
                specs.append(
                    SwingSweepSpec(
                        name=f"B2_{lb_label}_{cfg_label}_Top{cap}",
                        batch="batch2",
                        lookback_days=lb,
                        hypothesis=f"Batch2 {lb_label} {cfg_label}: max_per_side={cap}",
                        overrides={
                            "strategy_id": "swing_ema50_cross",
                            "strategy_params": {},
                            **cfg_ov,
                            "screener_id": "swing_ema200_strength",
                            "screener_params": {"min_above_ema200_days": 63, "max_per_side": cap},
                        },
                    )
                )
            # 3) Nifty Regime Filter ON
            specs.append(
                SwingSweepSpec(
                    name=f"B2_{lb_label}_{cfg_label}_NiftyOn",
                    batch="batch2",
                    lookback_days=lb,
                    hypothesis=f"Batch2 {lb_label} {cfg_label}: Nifty 50 Regime Filter ON",
                    overrides={
                        "strategy_id": "swing_ema50_cross",
                        "strategy_params": {},
                        **cfg_ov,
                        "screener_id": "swing_ema200_strength",
                        "screener_params": {"min_above_ema200_days": 63, "max_per_side": 0},
                        "nifty_regime_enabled": True,
                    },
                )
            )
            # 4) Profit-Lock Trail (1.0R -> 0R cost) ON
            specs.append(
                SwingSweepSpec(
                    name=f"B2_{lb_label}_{cfg_label}_TrailBE",
                    batch="batch2",
                    lookback_days=lb,
                    hypothesis=f"Batch2 {lb_label} {cfg_label}: Trail SL to cost @ 1.0R",
                    overrides={
                        "strategy_id": "swing_ema50_cross",
                        "strategy_params": {},
                        **cfg_ov,
                        "screener_id": "swing_ema200_strength",
                        "screener_params": {"min_above_ema200_days": 63, "max_per_side": 0},
                        "trail_sl_enabled": True,
                        "trail_sl_mode": "profit_lock",
                        "trail_breakeven_r": 1.0,
                        "profit_lock_r": 0.0,
                    },
                )
            )
    return specs


def analyze_trades_forensics(
    trades_df: pd.DataFrame,
    prepared: dict[str, pd.DataFrame],
    date_to_idx: dict[str, dict[date, int]],
) -> dict[str, Any]:
    """Compare Long-Hold Winners (>=30d, net>0) vs Quick Losers (<=5d, net<=0) on entry features."""
    if trades_df.empty:
        return {}
    rows: list[dict[str, Any]] = []
    for _, r in trades_df.iterrows():
        sym = str(r["symbol"])
        ed = pd.to_datetime(r["entry_time"]).date()
        idx = date_to_idx.get(sym, {}).get(ed)
        if idx is None or idx < 20:
            continue
        sdf = prepared[sym]
        b = sdf.iloc[idx]
        c = float(b["close"])
        o = float(b["open"])
        h = float(b["high"])
        l = float(b["low"])
        rng = max(1e-6, h - l)
        ema50_now = float(b["ema_50"])
        ema50_10 = float(sdf.iloc[idx - 10]["ema_50"])
        ema200_now = float(b["ema_200"])
        ema200_20 = float(sdf.iloc[idx - 20]["ema_200"])
        # Count prior 20-day 50-EMA crossings (chop proxy)
        w = sdf.iloc[max(0, idx - 20) : idx]
        above_50 = w["close"].astype(float) > w["ema_50"].astype(float)
        cross_cnt_20 = int((above_50 != above_50.shift(1)).sum() - 1) if len(w) > 1 else 0
        rows.append(
            {
                "symbol": sym,
                "net_pnl": float(r["net_pnl"]),
                "bars_held": int(r["bars_held"]),
                "win": float(r["net_pnl"]) > 0,
                "long_win": (float(r["net_pnl"]) > 0) and (int(r["bars_held"]) >= 30),
                "quick_loss": (float(r["net_pnl"]) <= 0) and (int(r["bars_held"]) <= 5),
                "dist_ema200_pct": ((c - ema200_now) / ema200_now) * 100.0 if ema200_now > 0 else 0.0,
                "dist_52w_pct": ((float(b["high_52w"]) - c) / float(b["high_52w"])) * 100.0 if float(b.get("high_52w", 0)) > 0 else 0.0,
                "above_ema200_days": float(b.get("above_ema200_days", 0)),
                "ema50_slope10_pct": ((ema50_now - ema50_10) / ema50_10) * 100.0 if ema50_10 > 0 else 0.0,
                "ema200_slope20_pct": ((ema200_now - ema200_20) / ema200_20) * 100.0 if ema200_20 > 0 else 0.0,
                "ema50_cross_20d": cross_cnt_20,
                "rsi_14": float(b.get("rsi_14", 50.0)),
                "rs_nifty_63d": float(b.get("rs_nifty_63d", 0.0)),
                "rvol_20d": float(b.get("rvol_20d", 1.0)),
                "atr_pct": (float(b.get("atr", 0.0)) / c) * 100.0 if c > 0 else 0.0,
                "close_pos": (c - l) / rng,
                "green_body_pct": ((c - o) / c) * 100.0 if c > 0 else 0.0,
                "ema50_gt_ema200": float(ema50_now > ema200_now),
                "obv_gt_10": float(bool(b.get("obv_gt_10", True))),
            }
        )
    af = pd.DataFrame(rows)
    if af.empty:
        return {}
    cols = [
        "dist_ema200_pct",
        "dist_52w_pct",
        "above_ema200_days",
        "ema50_slope10_pct",
        "ema200_slope20_pct",
        "ema50_cross_20d",
        "rsi_14",
        "rs_nifty_63d",
        "rvol_20d",
        "atr_pct",
        "close_pos",
        "green_body_pct",
        "ema50_gt_ema200",
        "obv_gt_10",
    ]
    lw = af[af["long_win"]]
    ql = af[af["quick_loss"]]
    aw = af[af["win"]]
    return {
        "counts": {"total": len(af), "all_wins": len(aw), "long_wins_30d": len(lw), "quick_losses_5d": len(ql)},
        "medians": {
            "all_wins": aw[cols].median().round(2).to_dict() if not aw.empty else {},
            "long_wins_30d": lw[cols].median().round(2).to_dict() if not lw.empty else {},
            "quick_losses_5d": ql[cols].median().round(2).to_dict() if not ql.empty else {},
        },
        "means": {
            "long_wins_30d": lw[cols].mean().round(2).to_dict() if not lw.empty else {},
            "quick_losses_5d": ql[cols].mean().round(2).to_dict() if not ql.empty else {},
        },
    }


def run_swing_sweep(
    base_settings: Settings,
    specs: list[SwingSweepSpec],
    candles: dict[str, pd.DataFrame],
    prepared_all: tuple[dict[str, pd.DataFrame], dict[str, dict[date, int]], list[date]],
    max_workers: int = 4,
    save_to_store: bool = False,
    logger: logging.Logger | None = None,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Run specs concurrently sharing the precomputed 750-stock 1D indicator cache."""
    prepared, date_to_idx, all_eval_dates = prepared_all
    store = ExperimentStore(base_settings.data_dir) if save_to_store else None

    def _run_one(spec: SwingSweepSpec) -> tuple[dict[str, Any], pd.DataFrame]:
        exp_settings = replace(
            base_settings,
            trade_mode="swing",
            total_capital=1_000_000.0,
            risk_per_trade_pct=0.005,
            max_open_positions=20,
            max_leverage=1.0,
            max_new_trades_per_day=0,
            slippage_pct=0.00015,
            zero_brokerage=True,
            **spec.overrides,
        )
        lb = spec.lookback_days
        eval_slice = all_eval_dates[-lb:] if (lb > 0 and lb < len(all_eval_dates)) else all_eval_dates
        trades_df, summary = SwingBacktestEngine(exp_settings).run(
            candles,
            lookback_days=lb,
            prepared_data=(prepared, date_to_idx, eval_slice),
        )
        mtm = _compute_mtm_and_hold_metrics(
            trades_df, prepared, date_to_idx, eval_slice, exp_settings.total_capital, exp_settings.max_open_positions
        )
        nf_ret, nf_cagr = _nifty_benchmark(prepared, date_to_idx, eval_slice)
        if store is not None:
            store.save_run(
                settings=exp_settings,
                summary=summary,
                trades_df=trades_df,
                universe_limit=None,
                universe_name="All (750)",
                lookback_days=lb,
                hypothesis=f"[{spec.name}] {spec.hypothesis}",
                source="sweep",
            )
        row = {
            "name": spec.name,
            "batch": spec.batch,
            "lookback_d": lb,
            "sl_method": exp_settings.sl_method,
            "sl_val": exp_settings.sl_fixed_pct if exp_settings.sl_method == "fixed_pct" else (exp_settings.sl_atr_mult if exp_settings.sl_method == "atr_multiple" else 0.0),
            "max_hold_d": exp_settings.max_hold_days,
            "nifty_flt": exp_settings.nifty_regime_enabled,
            "trail_sl": exp_settings.trail_sl_enabled,
            "trades": summary.total_trades,
            "win_rate": summary.win_rate_pct,
            "pf": summary.profit_factor if summary.profit_factor != float("inf") else 999.0,
            "charges": round(summary.total_charges, 0),
            "net_pnl": round(summary.net_pnl, 0),
            "cagr_pct": summary.annualized_return_pct,
            "xirr_pct": summary.xirr_pct,
            "closed_dd_pct": summary.max_drawdown_pct,
            "mtm_dd_pct": mtm["mtm_max_dd_pct"],
            "avg_slots": mtm["avg_open_slots"],
            "hold_mode_pct": mtm["hold_mode_days_pct"],
            "win_med_hold": mtm["win_median_hold_d"],
            "loss_med_hold": mtm["loss_median_hold_d"],
            "long_wins_30d": mtm["long_win_count"],
            "nifty_cagr_pct": nf_cagr,
            "nifty_ret_pct": nf_ret,
        }
        return row, trades_df

    results: list[dict[str, Any]] = []
    trades_map: dict[str, pd.DataFrame] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(_run_one, s): s for s in specs}
        for idx, fut in enumerate(as_completed(futs), start=1):
            spec = futs[fut]
            row, tdf = fut.result()
            results.append(row)
            trades_map[spec.name] = tdf
            if logger and (idx % 10 == 0 or idx == len(specs)):
                logger.info("Completed %d/%d specs (latest=%s CAGR=%.2f%% DD=%.2f%% MTM_DD=%.2f%%)", idx, len(specs), spec.name, row["cagr_pct"], row["closed_dd_pct"], row["mtm_dd_pct"])

    res_df = pd.DataFrame(results).sort_values(["lookback_d", "cagr_pct"], ascending=[True, False]).reset_index(drop=True)
    return res_df, trades_map


def build_batch3_v2_comparison_specs() -> list[SwingSweepSpec]:
    """Batch 3: Controlled A/B comparison of V1 vs V2 across 1Y, 2Y, 5Y (with Nifty Regime ON/OFF)."""
    specs: list[SwingSweepSpec] = []
    configs: list[tuple[str, dict[str, Any]]] = [
        ("SL4_H90", {"sl_method": "fixed_pct", "sl_fixed_pct": 4.0, "max_hold_days": 90, "nifty_regime_enabled": False}),
        ("SL4_H90_NiftyOn", {"sl_method": "fixed_pct", "sl_fixed_pct": 4.0, "max_hold_days": 90, "nifty_regime_enabled": True}),
        ("SL6_HOff_NiftyOn", {"sl_method": "fixed_pct", "sl_fixed_pct": 6.0, "max_hold_days": 0, "nifty_regime_enabled": True}),
        ("NoSL_H90", {"sl_method": "no_sl", "max_hold_days": 90, "nifty_regime_enabled": False}),
        ("NoSL_H90_NiftyOn", {"sl_method": "no_sl", "max_hold_days": 90, "nifty_regime_enabled": True}),
    ]
    for lb_label, lb in [("1Y", 250), ("2Y", 500), ("5Y", 1250)]:
        for cfg_label, cfg_ov in configs:
            for ver_label, scr_id, scr_p in [
                ("V1", "swing_ema200_strength", {"min_above_ema200_days": 63, "max_per_side": 0}),
                ("V2", "swing_ema200_strength_v2", {}),
            ]:
                specs.append(
                    SwingSweepSpec(
                        name=f"B3_{lb_label}_{ver_label}_{cfg_label}",
                        batch="batch3",
                        lookback_days=lb,
                        hypothesis=f"Batch3 {lb_label} {ver_label} vs baseline: {cfg_label}",
                        overrides={
                            "screener_id": scr_id,
                            "screener_params": scr_p,
                            "strategy_id": "swing_ema50_cross",
                            "strategy_params": {},
                            "trail_sl_enabled": False,
                            **cfg_ov,
                        },
                    )
                )
    return specs
