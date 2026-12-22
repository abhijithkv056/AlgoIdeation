"""Overfitting & Robustness Audit Suite for the default 750-stock Swing Strategy."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from backtesting.metrics import compute_backtest_summary
from backtesting.swing_engine import SwingBacktestEngine
from common.config import Settings
from data.universe import NIFTY50_INDEX_SYMBOL, load_universe_symbols
from experiments.ema_swing_sweep import _compute_mtm_and_hold_metrics, _nifty_benchmark


def _eval_case(
    name: str,
    category: str,
    settings: Settings,
    candles: dict[str, pd.DataFrame],
    prepared: dict[str, pd.DataFrame],
    date_to_idx: dict[str, dict[date, int]],
    eval_dates: list[date],
) -> tuple[dict[str, Any], pd.DataFrame]:
    tdf, summ = SwingBacktestEngine(settings).run(
        candles,
        prepared_data=(prepared, date_to_idx, eval_dates),
    )
    mtm = _compute_mtm_and_hold_metrics(
        tdf, prepared, date_to_idx, eval_dates, settings.total_capital, settings.max_open_positions
    )
    nf_ret, nf_cagr = _nifty_benchmark(prepared, date_to_idx, eval_dates)
    total_ret_pct = ((summ.final_capital / summ.initial_capital) - 1.0) * 100.0 if summ.initial_capital > 0 else 0.0
    row = {
        "category": category,
        "case": name,
        "start": str(eval_dates[0]) if eval_dates else "",
        "end": str(eval_dates[-1]) if eval_dates else "",
        "days": len(eval_dates),
        "trades": summ.total_trades,
        "win_rate_pct": summ.win_rate_pct,
        "pf": summ.profit_factor if summ.profit_factor != float("inf") else 999.0,
        "net_pnl": round(summ.net_pnl, 0),
        "return_pct": round(total_ret_pct, 2),
        "cagr_pct": summ.annualized_return_pct,
        "closed_dd_pct": summ.max_drawdown_pct,
        "mtm_dd_pct": mtm["mtm_max_dd_pct"],
        "nifty_ret_pct": nf_ret,
        "nifty_cagr_pct": nf_cagr,
    }
    return row, tdf


def run_overfit_audit(
    base_settings: Settings,
    candles: dict[str, pd.DataFrame],
    prepared_all: tuple[dict[str, pd.DataFrame], dict[str, dict[date, int]], list[date]],
    max_workers: int = 4,
    logger: logging.Logger | None = None,
) -> pd.DataFrame:
    """Execute 5-part Overfitting Audit on the current default swing configuration."""
    prepared, date_to_idx, all_dates = prepared_all

    def _default_settings(**overrides: Any) -> Settings:
        cfg: dict[str, Any] = {
            "trade_mode": "swing",
            "total_capital": 1_000_000.0,
            "risk_per_trade_pct": 0.005,
            "max_open_positions": 20,
            "max_leverage": 1.0,
            "max_hold_days": 120,
            "max_new_trades_per_day": 0,
            "screener_id": "swing_ema200_strength",
            "screener_params": {"min_above_ema200_days": 120, "max_per_side": 0},
            "strategy_id": "swing_ema50_cross",
            "strategy_params": {},
            "sl_method": "fixed_pct",
            "sl_fixed_pct": 4.0,
            "trail_sl_enabled": False,
            "nifty_regime_enabled": True,
            "zero_brokerage": True,
            "slippage_pct": 0.00015,
        }
        cfg.update(overrides)
        return replace(base_settings, **cfg)

    tasks: list[tuple[str, str, Settings, dict[str, pd.DataFrame], dict[str, dict[date, int]], list[date]]] = []

    # 1. Calendar Year-by-Year (2022..2026) for both Nifty ON and Nifty OFF
    for yr in (2022, 2023, 2024, 2025, 2026):
        yr_dates = [d for d in all_dates if d.year == yr]
        if len(yr_dates) < 5:
            continue
        for nf_on in (True, False):
            tag = "NiftyON" if nf_on else "NiftyOFF"
            tasks.append((f"Year_{yr}_{tag}", "1_Calendar_Years", _default_settings(nifty_regime_enabled=nf_on), prepared, date_to_idx, yr_dates))

    # 2. Sub-Universe & Random 50/50 Split Cross-Validation (5Y)
    all_750_syms = [s for s in load_universe_symbols(base_settings.data_dir, universe_name=None, limit=None) if s in prepared]
    universe_slices: list[tuple[str, list[str]]] = [
        ("Univ_All_750", all_750_syms),
        ("Univ_Nifty50", load_universe_symbols(base_settings.data_dir, universe_name=None, limit=50)),
        ("Univ_Nifty100", load_universe_symbols(base_settings.data_dir, universe_name=None, limit=100)),
        ("Univ_Midcap150", load_universe_symbols(base_settings.data_dir, universe_name="midcap150")),
        ("Univ_Smallcap250", load_universe_symbols(base_settings.data_dir, universe_name="smallcap250")),
        ("Univ_Microcap250", load_universe_symbols(base_settings.data_dir, universe_name="microcap250")),
        ("Univ_Half_A_Even", all_750_syms[0::2]),
        ("Univ_Half_B_Odd", all_750_syms[1::2]),
    ]
    for u_name, u_syms in universe_slices:
        sym_set = set(u_syms) | {NIFTY50_INDEX_SYMBOL}
        sub_prep = {k: v for k, v in prepared.items() if k in sym_set}
        sub_dmap = {k: v for k, v in date_to_idx.items() if k in sub_prep}
        tasks.append((u_name, "2_Universes_5Y", _default_settings(), sub_prep, sub_dmap, all_dates))

    # 3. Parameter Neighborhood Grid (5Y All 750)
    for d_above in (80, 100, 120, 140, 160):
        tasks.append((f"Param_DaysAbove_{d_above}", "3_Param_DaysAbove", _default_settings(screener_params={"min_above_ema200_days": d_above, "max_per_side": 0}), prepared, date_to_idx, all_dates))
    for sl_pct in (3.0, 4.0, 5.0, 6.0):
        tasks.append((f"Param_SL_{sl_pct:.0f}pct", "4_Param_SL_Pct", _default_settings(sl_fixed_pct=sl_pct), prepared, date_to_idx, all_dates))
    for mh in (80, 100, 120, 140, 160):
        tasks.append((f"Param_MaxHold_{mh}d", "5_Param_MaxHold", _default_settings(max_hold_days=mh), prepared, date_to_idx, all_dates))

    # 4. Friction / Slippage & Brokerage Stress (5Y All 750)
    for slip_lbl, slip, zb in [
        ("Slip_0.015pct_ZeroBrok", 0.00015, True),
        ("Slip_0.015pct_WithBrok", 0.00015, False),
        ("Slip_0.050pct_WithBrok", 0.00050, False),
        ("Slip_0.100pct_WithBrok", 0.00100, False),
    ]:
        tasks.append((slip_lbl, "6_Friction_Stress", _default_settings(slippage_pct=slip, zero_brokerage=zb), prepared, date_to_idx, all_dates))

    rows: list[dict[str, Any]] = []
    base_trades: dict[str, pd.DataFrame] = {}

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {
            pool.submit(_eval_case, name, cat, st, candles, pr, dm, ed): name
            for name, cat, st, pr, dm, ed in tasks
        }
        for idx, fut in enumerate(as_completed(futs), start=1):
            name = futs[fut]
            row, tdf = fut.result()
            rows.append(row)
            if name in {"Univ_All_750"}:
                base_trades[name] = tdf
            if logger and (idx % 8 == 0 or idx == len(tasks)):
                logger.info("Audit progress: %d/%d (%s Ret=%.1f%% DD=%.1f%%)", idx, len(tasks), name, row["return_pct"], row["closed_dd_pct"])

    # Also run 5Y Nifty OFF once for Outlier Check comparison
    row_nf_off, tdf_nf_off = _eval_case("Univ_All_750_NiftyOFF", "2_Universes_5Y", _default_settings(nifty_regime_enabled=False), candles, prepared, date_to_idx, all_dates)
    rows.append(row_nf_off)
    base_trades["Univ_All_750_NiftyOFF"] = tdf_nf_off

    # 5. Outlier Concentration Check (Drop Top 5 & Top 10 winners from full 5Y runs)
    nf_ret, nf_cagr = _nifty_benchmark(prepared, date_to_idx, all_dates)
    for base_lbl, tdf in base_trades.items():
        if tdf.empty:
            continue
        for drop_k in (0, 5, 10):
            if drop_k == 0:
                sub_df = tdf
            else:
                top_idx = tdf.sort_values("net_pnl", ascending=False).head(drop_k).index
                sub_df = tdf.drop(index=top_idx).reset_index(drop=True)
            summ = compute_backtest_summary(sub_df, 1_000_000.0, len(all_dates), start_date=all_dates[0], end_date=all_dates[-1])
            mtm = _compute_mtm_and_hold_metrics(sub_df, prepared, date_to_idx, all_dates, 1_000_000.0, 20)
            ret_pct = ((summ.final_capital / summ.initial_capital) - 1.0) * 100.0
            rows.append(
                {
                    "category": "7_Outlier_Stress",
                    "case": f"{base_lbl}_MinusTop{drop_k}",
                    "start": str(all_dates[0]),
                    "end": str(all_dates[-1]),
                    "days": len(all_dates),
                    "trades": summ.total_trades,
                    "win_rate_pct": summ.win_rate_pct,
                    "pf": summ.profit_factor if summ.profit_factor != float("inf") else 999.0,
                    "net_pnl": round(summ.net_pnl, 0),
                    "return_pct": round(ret_pct, 2),
                    "cagr_pct": summ.annualized_return_pct,
                    "closed_dd_pct": summ.max_drawdown_pct,
                    "mtm_dd_pct": mtm["mtm_max_dd_pct"],
                    "nifty_ret_pct": nf_ret,
                    "nifty_cagr_pct": nf_cagr,
                }
            )

    return pd.DataFrame(rows).sort_values(["category", "case"]).reset_index(drop=True)
