"""Immutable, versioned experiment store (v0001, v0002, ...) for AI & human iteration."""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import pandas as pd

from backtesting.metrics import BacktestSummary
from common.config import Settings
from common.time_utils import IST


def compute_trade_breakdowns(trades_df: pd.DataFrame) -> dict[str, object]:
    """Compute attribution breakdowns (exit reason, strategy/side, entry hour, MFE/MAE)."""
    if trades_df.empty:
        return {
            "by_exit_reason": {},
            "by_strategy_direction": {},
            "by_entry_hour": {},
            "avg_mfe_r": 0.0,
            "avg_mae_r": 0.0,
        }

    df = trades_df.copy()
    df["entry_hour"] = pd.to_datetime(df["entry_time"]).dt.hour

    def _agg_group(grouped: pd.core.groupby.DataFrameGroupBy) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for key, grp in grouped:
            k_str = "_".join(str(x) for x in key) if isinstance(key, tuple) else str(key)
            out[k_str] = {
                "trades": int(len(grp)),
                "win_rate_pct": round(float((grp["net_pnl"] > 0).mean() * 100.0), 2),
                "gross_pnl": round(float(grp["gross_pnl"].sum()), 2),
                "charges": round(float(grp["charges"].sum()), 2),
                "net_pnl": round(float(grp["net_pnl"].sum()), 2),
            }
        return out

    avg_mfe = round(float(df["mfe_r"].mean()), 2) if "mfe_r" in df.columns else 0.0
    avg_mae = round(float(df["mae_r"].mean()), 2) if "mae_r" in df.columns else 0.0

    return {
        "by_exit_reason": _agg_group(df.groupby("exit_reason")),
        "by_strategy_direction": _agg_group(df.groupby(["strategy", "direction"])),
        "by_entry_hour": _agg_group(df.groupby("entry_hour")),
        "avg_mfe_r": avg_mfe,
        "avg_mae_r": avg_mae,
    }


class ExperimentStore:
    """Persists versioned backtest runs (params, summary, breakdowns, and trade parquet)."""

    def __init__(self, data_dir: Path) -> None:
        self.exp_dir = data_dir / "experiments"
        self.trades_dir = self.exp_dir / "trades"
        self.index_path = self.exp_dir / "experiments.jsonl"
        self.exp_dir.mkdir(parents=True, exist_ok=True)
        self.trades_dir.mkdir(parents=True, exist_ok=True)

    def _next_version(self) -> str:
        existing = self.list_experiments()
        return f"v{len(existing) + 1:04d}"

    def save_run(
        self,
        settings: Settings,
        summary: BacktestSummary,
        trades_df: pd.DataFrame,
        universe_limit: int | None = None,
        universe_name: str | None = None,
        lookback_days: int | None = None,
        hypothesis: str = "",
        source: str = "ui",
    ) -> dict[str, object]:
        """Persist a new immutable experiment version and return its metadata record."""
        version = self._next_version()
        trades_file = self.trades_dir / f"{version}.parquet"
        if not trades_df.empty:
            trades_df.to_parquet(trades_file, index=False)

        summary_dict = asdict(summary)
        if summary_dict["profit_factor"] == float("inf"):
            summary_dict["profit_factor"] = 999.0

        params = {
            "trade_mode": getattr(settings, "trade_mode", "intraday"),
            "universe_limit": universe_limit,
            "universe_name": universe_name,
            "lookback_days": lookback_days,
            "screener_id": settings.screener_id,
            "screener_params": settings.screener_params,
            "strategy_id": settings.strategy_id,
            "strategy_params": settings.strategy_params,
            "total_capital": settings.total_capital,
            "risk_per_trade_pct": settings.risk_per_trade_pct,
            "max_daily_loss_pct": settings.max_daily_loss_pct,
            "max_trades_per_day": settings.max_trades_per_day,
            "max_open_positions": getattr(settings, "max_open_positions", 5),
            "max_leverage": settings.max_leverage,
            "zero_brokerage": settings.zero_brokerage,
            "slippage_pct": settings.slippage_pct,
            "optional_guards": settings.optional_guards_dict(),
        }

        record = {
            "version": version,
            "created_at": datetime.now(tz=IST).isoformat(),
            "source": source,
            "hypothesis": hypothesis,
            "params": params,
            "summary": summary_dict,
            "breakdowns": compute_trade_breakdowns(trades_df),
            "trades_file": str(trades_file) if not trades_df.empty else "",
        }

        with self.index_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

        return record

    def list_experiments(self, limit: int | None = None) -> list[dict[str, object]]:
        """Return saved experiments ordered newest-first if limit is requested, else chronological."""
        if not self.index_path.exists():
            return []
        rows: list[dict[str, object]] = []
        with self.index_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        if limit is not None:
            return list(reversed(rows[-limit:]))
        return rows
