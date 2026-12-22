"""Isolated, async non-blocking controlled experiment sweep runner."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from backtesting.engine import BacktestEngine, prepare_candles
from common.config import Settings
from common.time_utils import IST
from data.cache import ParquetCandleCache
from data.universe import NIFTY50_INDEX_SYMBOL, load_mis_eligible_symbols, load_symbols_by_market_cap
from experiments.store import ExperimentStore, compute_trade_breakdowns


@dataclass(frozen=True)
class ExperimentSpec:
    """Definition of one controlled experiment inside a sweep."""

    name: str
    hypothesis: str
    overrides: dict[str, Any] = field(default_factory=dict)


def default_6m_nse500_matrix() -> list[ExperimentSpec]:
    """12 logical combinations across Screeners, Execution Strategies, SL methods, and optional guards."""
    return [
        ExperimentSpec(
            name="E01_pure_baseline",
            hypothesis="Pure baseline: opening_rvol_vwap + orb_vwap_breakout + OR midpoint SL, RR=2.0, all optional OFF",
            overrides={
                "screener_id": "opening_rvol_vwap",
                "screener_params": {"min_rvol": 1.5, "max_gap_pct": 4.5, "max_per_side": 12},
                "strategy_id": "orb_vwap_breakout",
                "strategy_params": {"rr_ratio": 2.0},
                "sl_method": "strategy_default",
            },
        ),
        ExperimentSpec(
            name="E02_high_rvol_rr3",
            hypothesis="Tighter RVOL>=2.0 + RR=3.0 (fewer, higher-conviction setups)",
            overrides={
                "screener_id": "opening_rvol_vwap",
                "screener_params": {"min_rvol": 2.0, "max_gap_pct": 4.0, "max_per_side": 10},
                "strategy_id": "orb_vwap_breakout",
                "strategy_params": {"rr_ratio": 3.0},
                "sl_method": "strategy_default",
            },
        ),
        ExperimentSpec(
            name="E03_orb_opposite_sl",
            hypothesis="Wide structural SL at ORL/ORH to reduce stop-outs and leveraged turnover",
            overrides={
                "screener_id": "opening_rvol_vwap",
                "screener_params": {"min_rvol": 2.0, "max_gap_pct": 4.0, "max_per_side": 10},
                "strategy_id": "orb_vwap_breakout",
                "strategy_params": {"rr_ratio": 2.0},
                "sl_method": "orb_opposite",
            },
        ),
        ExperimentSpec(
            name="E04_ema20_sl",
            hypothesis="20 EMA + ATR buffer SL on opening RVOL breakouts",
            overrides={
                "screener_id": "opening_rvol_vwap",
                "screener_params": {"min_rvol": 2.0, "max_gap_pct": 4.0, "max_per_side": 10},
                "strategy_id": "orb_vwap_breakout",
                "strategy_params": {"rr_ratio": 2.0},
                "sl_method": "ema_20",
            },
        ),
        ExperimentSpec(
            name="E05_swing_atr_sl",
            hypothesis="Swing Structure + 0.3*ATR buffer SL (prevents stop-hunting)",
            overrides={
                "screener_id": "opening_rvol_vwap",
                "screener_params": {"min_rvol": 2.0, "max_gap_pct": 4.0, "max_per_side": 10},
                "strategy_id": "orb_vwap_breakout",
                "strategy_params": {"rr_ratio": 2.0},
                "sl_method": "swing_atr",
            },
        ),
        ExperimentSpec(
            name="E06_orb_atr_dynamic",
            hypothesis="ORB + Pure ATR Dynamic Stop (2.0*ATR) adapting to stock volatility",
            overrides={
                "screener_id": "opening_rvol_vwap",
                "screener_params": {"min_rvol": 2.0, "max_gap_pct": 4.0, "max_per_side": 10},
                "strategy_id": "orb_atr_breakout",
                "strategy_params": {"rr_ratio": 2.0, "atr_mult": 2.0},
                "sl_method": "strategy_default",
            },
        ),
        ExperimentSpec(
            name="E07_vwap_pullback_ema20",
            hypothesis="VWAP Pullback Continuation paired with 20 EMA + ATR SL, RR=2.5",
            overrides={
                "screener_id": "opening_rvol_vwap",
                "screener_params": {"min_rvol": 2.0, "max_gap_pct": 4.0, "max_per_side": 10},
                "strategy_id": "vwap_pullback",
                "strategy_params": {"rr_ratio": 2.5},
                "sl_method": "ema_20",
            },
        ),
        ExperimentSpec(
            name="E08_top_gap_swing_sl",
            hypothesis="Top Gap Movers screener (1.0-3.5%) + ORB breakout + Swing+ATR SL",
            overrides={
                "screener_id": "top_gap_movers",
                "screener_params": {"min_gap_pct": 1.0, "max_gap_pct": 3.5, "max_per_side": 10},
                "strategy_id": "orb_vwap_breakout",
                "strategy_params": {"rr_ratio": 2.0},
                "sl_method": "swing_atr",
            },
        ),
        ExperimentSpec(
            name="E09_periodic_30m_orb_atr",
            hypothesis="Periodic 30m Momentum screener + ORB ATR Dynamic Stop (RR=2.0)",
            overrides={
                "screener_id": "periodic_momentum",
                "screener_params": {"min_rvol": 1.8, "max_per_side": 8},
                "strategy_id": "orb_atr_breakout",
                "strategy_params": {"rr_ratio": 2.0, "atr_mult": 2.0},
                "sl_method": "strategy_default",
            },
        ),
        ExperimentSpec(
            name="E10_cutoff_1130_vol_guard",
            hypothesis="Controlled guards ON: Cutoff 11:30 + Vol>=1.2x + Swing+ATR SL + Max 4 trades/day + 2x Lev",
            overrides={
                "screener_id": "opening_rvol_vwap",
                "screener_params": {"min_rvol": 2.0, "max_gap_pct": 4.0, "max_per_side": 10},
                "strategy_id": "orb_vwap_breakout",
                "strategy_params": {"rr_ratio": 2.5},
                "sl_method": "swing_atr",
                "entry_cutoff_enabled": True,
                "entry_cutoff_time": "11:30",
                "breakout_vol_filter_enabled": True,
                "min_breakout_vol_ratio": 1.2,
                "max_trades_per_day": 4,
                "max_leverage": 2.0,
            },
        ),
        ExperimentSpec(
            name="E11_chandelier_trail_rr3",
            hypothesis="Chandelier ATR Trail (BE=1.5R, Trail=2.0R) + Swing+ATR SL + Cutoff 11:30, RR=3.0",
            overrides={
                "screener_id": "opening_rvol_vwap",
                "screener_params": {"min_rvol": 2.0, "max_gap_pct": 4.0, "max_per_side": 10},
                "strategy_id": "orb_vwap_breakout",
                "strategy_params": {"rr_ratio": 3.0},
                "sl_method": "swing_atr",
                "trail_sl_enabled": True,
                "trail_sl_mode": "chandelier_atr",
                "trail_breakeven_r": 1.5,
                "trail_vwap_r": 2.0,
                "chandelier_atr_mult": 2.5,
                "entry_cutoff_enabled": True,
                "entry_cutoff_time": "11:30",
            },
        ),
        ExperimentSpec(
            name="E12_ema20_trail_regime",
            hypothesis="20 EMA SL + 20 EMA Trail + Nifty Regime Filter + Cutoff 11:30, RR=3.0",
            overrides={
                "screener_id": "opening_rvol_vwap",
                "screener_params": {"min_rvol": 2.0, "max_gap_pct": 4.0, "max_per_side": 10},
                "strategy_id": "orb_vwap_breakout",
                "strategy_params": {"rr_ratio": 3.0},
                "sl_method": "ema_20",
                "trail_sl_enabled": True,
                "trail_sl_mode": "ema_20",
                "trail_breakeven_r": 1.5,
                "trail_vwap_r": 2.0,
                "entry_cutoff_enabled": True,
                "entry_cutoff_time": "11:30",
                "nifty_regime_enabled": True,
            },
        ),
    ]


class AsyncSweepRunner:
    """Loads & prepares candles once, then runs controlled experiments concurrently via asyncio."""

    def __init__(
        self,
        base_settings: Settings,
        max_workers: int = 4,
        logger: logging.Logger | None = None,
    ) -> None:
        self.base_settings = base_settings
        self.max_workers = max_workers
        self.logger = logger or logging.getLogger(__name__)
        self._store_lock = threading.Lock()
        self.store = ExperimentStore(base_settings.data_dir)

    def load_and_prepare(
        self,
        universe_limit: int | None = None,
        lookback_days: int = 125,
    ) -> tuple[tuple[dict[str, pd.DataFrame], list[Any]], set[str] | None]:
        cache = ParquetCandleCache(self.base_settings.data_dir)
        symbols = load_symbols_by_market_cap(self.base_settings.data_dir, limit=universe_limit)
        targets = [*symbols, NIFTY50_INDEX_SYMBOL]
        raw_candles: dict[str, pd.DataFrame] = {}
        for sym in targets:
            df = cache.load(sym, "5m")
            if df is not None and not df.empty:
                raw_candles[sym] = df

        self.logger.info("Loaded %d cached symbols; preparing indicators once for %d days...", len(raw_candles), lookback_days)
        prepared_data = prepare_candles(raw_candles, lookback_days=lookback_days)
        mis_eligible = load_mis_eligible_symbols(self.base_settings.data_dir / "mis_eligible.csv")
        return prepared_data, mis_eligible

    def _run_one_sync(
        self,
        spec: ExperimentSpec,
        prepared_data: tuple[dict[str, pd.DataFrame], list[Any]],
        mis_eligible: set[str] | None,
        universe_limit: int | None,
        lookback_days: int,
    ) -> dict[str, object]:
        exp_settings = replace(self.base_settings, **spec.overrides)
        trades_df, summary = BacktestEngine(exp_settings).run(
            candles_by_symbol={},
            mis_eligible=mis_eligible,
            lookback_days=lookback_days,
            prepared_data=prepared_data,
        )
        with self._store_lock:
            record = self.store.save_run(
                settings=exp_settings,
                summary=summary,
                trades_df=trades_df,
                universe_limit=universe_limit,
                lookback_days=lookback_days,
                hypothesis=f"[{spec.name}] {spec.hypothesis}",
                source="sweep",
            )
        breakdowns = compute_trade_breakdowns(trades_df)
        self.logger.info(
            "Done %-26s (%s) | Trades=%3d | Win=%.1f%% | PF=%s | Chg=%.0f | Net=%.2f | DD=%.2f%%",
            spec.name,
            record["version"],
            summary.total_trades,
            summary.win_rate_pct,
            summary.profit_factor,
            summary.total_charges,
            summary.net_pnl,
            summary.max_drawdown_pct,
        )
        return {
            "name": spec.name,
            "version": record["version"],
            "hypothesis": spec.hypothesis,
            "screener_id": exp_settings.screener_id,
            "strategy_id": exp_settings.strategy_id,
            "sl_method": exp_settings.sl_method,
            "total_trades": summary.total_trades,
            "avg_trades_per_day": summary.avg_trades_per_day,
            "win_rate_pct": summary.win_rate_pct,
            "profit_factor": summary.profit_factor,
            "gross_pnl": summary.gross_pnl,
            "total_charges": summary.total_charges,
            "net_pnl": summary.net_pnl,
            "max_drawdown_pct": summary.max_drawdown_pct,
            "avg_mfe_r": breakdowns["avg_mfe_r"],
            "avg_mae_r": breakdowns["avg_mae_r"],
            "by_exit_reason": breakdowns["by_exit_reason"],
        }

    async def run_sweep(
        self,
        specs: list[ExperimentSpec],
        universe_limit: int | None = None,
        lookback_days: int = 125,
    ) -> dict[str, object]:
        """Run all `specs` concurrently without blocking the event loop."""
        loop = asyncio.get_running_loop()
        prepared_data, mis_eligible = await loop.run_in_executor(
            None, self.load_and_prepare, universe_limit, lookback_days
        )

        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            tasks = [
                loop.run_in_executor(
                    pool,
                    self._run_one_sync,
                    spec,
                    prepared_data,
                    mis_eligible,
                    universe_limit,
                    lookback_days,
                )
                for spec in specs
            ]
            results = await asyncio.gather(*tasks)

        ranked = sorted(results, key=lambda r: float(r["net_pnl"]), reverse=True)
        sweep_id = datetime.now(tz=IST).strftime("sweep_%Y%m%d_%H%M%S")
        sweeps_dir = self.base_settings.data_dir / "experiments" / "sweeps"
        sweeps_dir.mkdir(parents=True, exist_ok=True)

        payload = {
            "sweep_id": sweep_id,
            "created_at": datetime.now(tz=IST).isoformat(),
            "universe_limit": universe_limit,
            "lookback_days": lookback_days,
            "results": ranked,
        }
        json_path = sweeps_dir / f"{sweep_id}.json"
        csv_path = sweeps_dir / f"{sweep_id}.csv"
        json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        pd.DataFrame(ranked).drop(columns=["by_exit_reason"], errors="ignore").to_csv(csv_path, index=False)

        payload["json_path"] = str(json_path)
        payload["csv_path"] = str(csv_path)
        return payload
