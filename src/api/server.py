"""FastAPI server exposing plugin catalog, backtest execution, and experiment logs."""

from __future__ import annotations

import asyncio
from bisect import bisect_left, bisect_right
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from datetime import date as date_type
from typing import Any, Callable, Literal
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
from pydantic import BaseModel, Field

from backtesting.engine import BacktestEngine
from common.config import load_settings
from data.cache import ParquetCandleCache
from data.sample_generator import generate_synthetic_intraday
from data.universe import (
    ALL_INDEX_SYMBOLS,
    NIFTY50_INDEX_SYMBOL,
    download_nse500_csv,
    load_mis_eligible_symbols,
    load_multi_universe_symbols,
    load_nse500_universe,
)
from data.pit_universe import (
    build_pit_snapshots,
    load_pit_daily_candles,
    load_pit_snapshots,
    resolve_pit_allowed_by_date,
    save_pit_snapshots,
)
from data.yfinance_fetcher import YFinanceFetcher, resample_5m_to_daily
from experiments.runner import AsyncSweepRunner, default_6m_nse500_matrix
from experiments.store import ExperimentStore
from screeners import get_screener, list_screeners
from screeners.runner import run_screener_scan
from strategies import get_strategy, list_strategies
from strategies.indicators import add_intraday_emas, add_intraday_vwap
from strategies.stop_loss import INITIAL_SL_METHODS, TRAIL_SL_MODES

app = FastAPI(title="AlgoIdeation Backtest API", version="0.2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_EXECUTOR = ThreadPoolExecutor(max_workers=2)
_BACKTEST_JOBS: dict[str, dict[str, object]] = {}
_SCREENER_JOBS: dict[str, dict[str, object]] = {}
_SWEEP_JOBS: dict[str, dict[str, object]] = {}


class BacktestRequest(BaseModel):
    # Trading Mode & Plug-and-play Screener / Execution Strategy (Best 750-stock Swing defaults)
    trade_mode: Literal["intraday", "swing"] = Field(default="swing")
    screener_id: str = Field(default="swing_ema200_strength")
    screener_params: dict[str, Any] = Field(default_factory=dict)
    strategy_id: str = Field(default="swing_ema50_cross")
    strategy_params: dict[str, Any] = Field(default_factory=dict)
    sl_method: str = Field(default="fixed_pct")
    sl_atr_mult: float = Field(default=2.5, ge=0.5, le=6.0)
    sl_fixed_pct: float = Field(default=4.0, ge=0.5, le=50.0)

    # Capital protection core (10L capital, 0.5% = Rs 5,000/trade)
    total_capital: float = Field(default=1_000_000.0, gt=0)
    risk_per_trade_pct: float = Field(default=0.005, gt=0, le=0.05)
    max_daily_loss_pct: float = Field(default=0.02, gt=0, le=0.2)
    max_trades_per_day: int = Field(default=3, ge=1, le=50)
    max_leverage: float = Field(default=1.0, ge=1.0, le=5.0)
    max_open_positions: int = Field(default=20, ge=0)
    max_hold_days: int = Field(default=120, ge=0, le=365)
    max_new_trades_per_day: int = Field(default=0, ge=0, le=50)
    allow_short_swing: bool = Field(default=False)
    zero_brokerage: bool = Field(default=False)
    slippage_pct: float = Field(default=0.00015, ge=0.0, le=0.01)

    # Optional tweaks (Swing 200 EMA Strength + 50 EMA Crossover defaults)
    trail_sl_enabled: bool = Field(default=False)
    trail_sl_mode: str = Field(default="profit_lock")
    trail_breakeven_r: float = Field(default=0.80, ge=0.2, le=5.0)
    trail_vwap_r: float = Field(default=2.0, ge=0.5, le=5.0)
    chandelier_atr_mult: float = Field(default=2.5, ge=0.5, le=6.0)
    profit_lock_r: float = Field(default=0.25, ge=0.0, le=2.0)
    entry_cutoff_enabled: bool = Field(default=False)
    entry_cutoff_time: str = Field(default="11:30")
    nifty_regime_enabled: bool = Field(default=False)
    nifty_regime_mode: Literal["sma_200", "ema_50", "ema_200", "sma_50"] = Field(default="sma_200")
    smallcap_regime_enabled: bool = Field(default=True)
    smallcap_regime_index: Literal["smallcap250", "nifty500"] = Field(default="smallcap250")
    smallcap_regime_mode: Literal["ema_50", "sma_200", "ema_200", "sma_50"] = Field(default="ema_50")
    breakout_vol_filter_enabled: bool = Field(default=False)
    min_breakout_vol_ratio: float = Field(default=1.2, ge=0.5, le=5.0)
    max_orb_range_enabled: bool = Field(default=False)
    max_orb_range_pct: float = Field(default=2.5, ge=0.5, le=10.0)
    max_consecutive_losses_enabled: bool = Field(default=False)
    max_consecutive_losses: int = Field(default=2, ge=1, le=10)
    pit_universe_enabled: bool = Field(default=False)

    # Universe & Timeline
    universe_names: list[
        Literal["nifty50", "nifty100", "nifty250", "midcap150", "smallcap250", "microcap250", "all"]
    ] | None = Field(default=None)
    universe_name: Literal["midcap150", "smallcap250", "microcap250"] | None = Field(default=None)
    universe_limit: int | None = Field(default=None, ge=1, le=750)
    lookback_days: int | None = Field(default=1250, ge=1, le=10000)
    start_date: str | None = Field(default=None)
    end_date: str | None = Field(default=None)
    timeframe: str = Field(default="1d")
    use_sample_if_empty: bool = Field(default=True)
    hypothesis: str = Field(default="")


class SampleDataRequest(BaseModel):
    days: int = Field(default=30, ge=5, le=120)
    seed: int = Field(default=42)


@app.get("/api/health")
def health() -> dict[str, object]:
    settings = load_settings()
    cache = ParquetCandleCache(settings.data_dir)
    cached_5m = cache.list_symbols("5m")
    cached_1d = cache.list_symbols("1d")
    return {
        "status": "ok",
        "cached_symbols_5m": len(cached_5m),
        "cached_symbols_1d": len(cached_1d),
        "market_cap_ranked": (settings.data_dir / "market_cap.csv").exists(),
        "default_capital": settings.total_capital,
    }


@app.get("/api/catalog")
def catalog() -> dict[str, object]:
    """Return all registered Screeners, Strategies, and Stop-Loss methods for dynamic UI dropdowns."""
    return {
        "screeners": list_screeners(),
        "strategies": list_strategies(),
        "sl_methods": INITIAL_SL_METHODS,
        "trail_modes": TRAIL_SL_MODES,
    }


@app.post("/api/data/sample")
def generate_sample_data(req: SampleDataRequest) -> dict[str, object]:
    settings = load_settings()
    cache = ParquetCandleCache(settings.data_dir)
    symbols = load_nse500_universe(settings.data_dir / "nse500.csv")
    candles = generate_synthetic_intraday(symbols=symbols, num_days=req.days, seed=req.seed, cache=cache)
    return {
        "status": "ok",
        "symbols_generated": len(candles),
        "days": req.days,
    }


@app.post("/api/data/yfinance")
def fetch_yfinance_data() -> dict[str, object]:
    settings = load_settings()
    cache = ParquetCandleCache(settings.data_dir)
    nse500_csv = settings.data_dir / "nse500.csv"
    if not nse500_csv.exists():
        download_nse500_csv(nse500_csv)
    symbols = load_universe_symbols(settings.data_dir)
    fetcher = YFinanceFetcher(cache)
    fetched = fetcher.fetch_many([*symbols, NIFTY50_INDEX_SYMBOL], period="60d", interval="5m", skip_existing=True)
    return {
        "status": "ok",
        "symbols_fetched": len(fetched),
        "period": "60d",
    }


@app.post("/api/data/swing-daily")
def fetch_swing_daily_data(period: str = "max") -> dict[str, object]:
    """Download split/dividend-adjusted Daily (1D) OHLCV for NSE 750 + Nifty 50 via Yahoo Finance."""
    settings = load_settings()
    cache = ParquetCandleCache(settings.data_dir)
    nse500_csv = settings.data_dir / "nse500.csv"
    if not nse500_csv.exists():
        download_nse500_csv(nse500_csv)
    symbols = load_universe_symbols(settings.data_dir)
    fetcher = YFinanceFetcher(cache)
    fetched = fetcher.fetch_many(
        [*symbols, *ALL_INDEX_SYMBOLS],
        period=period,
        interval="1d",
        sleep_sec=0.03,
        skip_existing=(period != "max"),
        auto_adjust=True,
    )
    return {
        "status": "ok",
        "symbols_fetched": len(fetched),
        "period": period,
        "interval": "1d",
    }


@app.post("/api/data/swing-intraday")
def fetch_swing_intraday_data() -> dict[str, object]:
    """Download 5m data used by swing strategies with intraday entries/exits."""
    settings = load_settings()
    cache = ParquetCandleCache(settings.data_dir)
    nse500_csv = settings.data_dir / "nse500.csv"
    if not nse500_csv.exists():
        download_nse500_csv(nse500_csv)
    symbols = load_universe_symbols(settings.data_dir)
    fetcher = YFinanceFetcher(cache)
    fetched = fetcher.fetch_many(
        [*symbols, NIFTY50_INDEX_SYMBOL],
        period="60d",
        interval="5m",
        sleep_sec=0.15,
        skip_existing=True,
    )
    return {
        "status": "ok",
        "symbols_fetched": len(fetched),
        "period": "60d",
        "interval": "5m",
    }


def _load_candles_for_request(
    settings: Any,
    trade_mode: str,
    timeframe: str,
    universe_name: str | None,
    universe_limit: int | None,
    use_sample_if_empty: bool,
    screener_id: str | None = None,
    strategy_id: str | None = None,
    progress_cb: Callable[[int, int, str], None] | None = None,
    universe_names: list[str] | None = None,
) -> dict[str, Any]:
    cache = ParquetCandleCache(settings.data_dir)
    engine_kinds = set()
    if screener_id:
        engine_kinds.add(getattr(get_screener(screener_id), "engine_kind", "intraday"))
    if strategy_id:
        engine_kinds.add(getattr(get_strategy(strategy_id), "engine_kind", "intraday"))
    intraday_swing = trade_mode == "swing" and "intraday_swing" in engine_kinds
    tf = "5m" if intraday_swing else ("1d" if trade_mode == "swing" else timeframe)
    cached_symbols = cache.list_symbols(tf) or cache.list_symbols("5m")

    if not cached_symbols and use_sample_if_empty:
        symbols = load_nse500_universe(settings.data_dir / "nse500.csv")
        candles = generate_synthetic_intraday(symbols=symbols, num_days=30, cache=cache)
        if tf == "1d":
            candles = {sym: resample_5m_to_daily(df) for sym, df in candles.items()}
        return candles

    ranked_symbols, _ = load_multi_universe_symbols(
        settings.data_dir,
        universe_names=universe_names,
        universe_name=universe_name,
        universe_limit=universe_limit,
    )
    index_targets = ALL_INDEX_SYMBOLS if tf == "1d" else (NIFTY50_INDEX_SYMBOL,)
    target_symbols = [*ranked_symbols, *index_targets]
    candles: dict[str, Any] = {}
    total_t = max(1, len(target_symbols))
    for idx, sym in enumerate(target_symbols, start=1):
        df = cache.load(sym, tf)
        if df is None and tf == "1d":
            df_5m = cache.load(sym, "5m")
            if df_5m is not None:
                df = resample_5m_to_daily(df_5m)
        if df is not None:
            candles[sym] = df
        if progress_cb is not None and (idx % 20 == 0 or idx == total_t):
            progress_cb(0, 100, f"Loading {tf} cached data ({idx}/{total_t} symbols)...")
    return candles


def _submit_async_job(
    job_store: dict[str, dict[str, object]],
    start_stage: str,
    done_stage: str,
    fail_stage: str,
    fn: Callable[[Callable[[int, int, str], None]], dict[str, object]],
) -> dict[str, str]:
    job_id = str(uuid4())
    job_store[job_id] = {
        "status": "running",
        "progress_pct": 0,
        "completed": 0,
        "total": 100,
        "stage": start_stage,
        "result": None,
        "error": None,
    }

    def _on_progress(completed: int, total: int, stage: str) -> None:
        pct = int((completed / total) * 100) if total > 0 and completed > 0 else 5
        job_store[job_id].update(
            {
                "progress_pct": min(99, pct),
                "completed": completed,
                "total": total,
                "stage": stage,
            }
        )

    def _worker() -> None:
        try:
            result = fn(_on_progress)
            job_store[job_id].update(
                {
                    "status": "done",
                    "progress_pct": 100,
                    "stage": done_stage,
                    "result": result,
                }
            )
        except Exception as exc:
            job_store[job_id].update(
                {
                    "status": "error",
                    "stage": fail_stage,
                    "error": str(exc),
                }
            )

    _EXECUTOR.submit(_worker)
    return {"job_id": job_id}


def _execute_backtest(
    req: BacktestRequest,
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> dict[str, object]:
    base_settings = load_settings()
    settings = replace(
        base_settings,
        trade_mode=req.trade_mode,
        screener_id=req.screener_id,
        screener_params=req.screener_params,
        strategy_id=req.strategy_id,
        strategy_params=req.strategy_params,
        sl_method=req.sl_method,
        sl_atr_mult=req.sl_atr_mult,
        sl_fixed_pct=req.sl_fixed_pct,
        total_capital=req.total_capital,
        risk_per_trade_pct=req.risk_per_trade_pct,
        max_daily_loss_pct=req.max_daily_loss_pct,
        max_trades_per_day=req.max_trades_per_day,
        max_leverage=1.0 if req.trade_mode == "swing" else req.max_leverage,
        max_open_positions=req.max_open_positions,
        max_hold_days=req.max_hold_days,
        max_new_trades_per_day=req.max_new_trades_per_day,
        allow_short_swing=req.allow_short_swing,
        zero_brokerage=req.zero_brokerage,
        slippage_pct=req.slippage_pct,
        trail_sl_enabled=req.trail_sl_enabled,
        trail_sl_mode=req.trail_sl_mode,
        trail_breakeven_r=req.trail_breakeven_r,
        trail_vwap_r=req.trail_vwap_r,
        chandelier_atr_mult=req.chandelier_atr_mult,
        profit_lock_r=req.profit_lock_r,
        entry_cutoff_enabled=req.entry_cutoff_enabled,
        entry_cutoff_time=req.entry_cutoff_time,
        nifty_regime_enabled=req.nifty_regime_enabled,
        nifty_regime_mode=req.nifty_regime_mode,
        smallcap_regime_enabled=req.smallcap_regime_enabled if req.trade_mode == "swing" else False,
        smallcap_regime_index=req.smallcap_regime_index,
        smallcap_regime_mode=req.smallcap_regime_mode,
        breakout_vol_filter_enabled=req.breakout_vol_filter_enabled,
        min_breakout_vol_ratio=req.min_breakout_vol_ratio,
        max_orb_range_enabled=req.max_orb_range_enabled,
        max_orb_range_pct=req.max_orb_range_pct,
        max_consecutive_losses_enabled=req.max_consecutive_losses_enabled,
        max_consecutive_losses=req.max_consecutive_losses,
        pit_universe_enabled=req.pit_universe_enabled,
    )

    _, resolved_universe_label = load_multi_universe_symbols(
        settings.data_dir,
        universe_names=req.universe_names,
        universe_name=req.universe_name,
        universe_limit=req.universe_limit,
    )

    if req.pit_universe_enabled and req.trade_mode == "swing":
        if progress_cb is not None:
            progress_cb(0, 100, "Loading Point-in-Time survivorship-free 1D universe...")
        candles = load_pit_daily_candles(settings.data_dir)
        resolved_universe_label = f"PIT: {resolved_universe_label or 'All (750)'}"
    else:
        candles = _load_candles_for_request(
            settings=settings,
            trade_mode=req.trade_mode,
            timeframe=req.timeframe,
            screener_id=req.screener_id,
            strategy_id=req.strategy_id,
            universe_name=req.universe_name,
            universe_limit=req.universe_limit,
            universe_names=req.universe_names,
            use_sample_if_empty=req.use_sample_if_empty,
            progress_cb=progress_cb,
        )

    start_d: date_type | None = None
    end_d: date_type | None = None
    if req.start_date:
        try:
            start_d = date_type.fromisoformat(req.start_date[:10])
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"Invalid start_date: {req.start_date}") from exc
    if req.end_date:
        try:
            end_d = date_type.fromisoformat(req.end_date[:10])
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"Invalid end_date: {req.end_date}") from exc
    if start_d is not None and end_d is not None and start_d > end_d:
        raise HTTPException(status_code=400, detail="start_date must be <= end_date")

    pit_allowed: dict[date_type, set[str]] | None = None
    if req.pit_universe_enabled and req.trade_mode == "swing":
        snaps = load_pit_snapshots(settings.data_dir)
        if snaps is None or snaps.empty:
            snaps = build_pit_snapshots(candles)
            if not snaps.empty:
                save_pit_snapshots(settings.data_dir, snaps)
        nf_df = candles.get(NIFTY50_INDEX_SYMBOL)
        if snaps is not None and not snaps.empty and nf_df is not None and not nf_df.empty:
            all_nf_dates = sorted(pd.to_datetime(nf_df["timestamp"]).dt.date.unique())
            if start_d is not None or end_d is not None:
                s_d = start_d or all_nf_dates[0]
                e_d = end_d or all_nf_dates[-1]
                eval_d = [d for d in all_nf_dates if s_d <= d <= e_d]
            elif req.lookback_days and req.lookback_days < len(all_nf_dates):
                eval_d = all_nf_dates[-req.lookback_days :]
            else:
                eval_d = all_nf_dates
            pit_keys = req.universe_names or (
                [req.universe_name] if req.universe_name else (
                    [f"nifty{req.universe_limit}"] if req.universe_limit in {50, 100, 250} else ["all"]
                )
            )
            pit_allowed = resolve_pit_allowed_by_date(snaps, eval_d, universe_keys=pit_keys)

    mis_eligible = load_mis_eligible_symbols(settings.data_dir / "mis_eligible.csv")
    engine = BacktestEngine(settings)
    trades_df, summary = engine.run(
        candles,
        mis_eligible=mis_eligible,
        lookback_days=req.lookback_days,
        progress_callback=progress_cb,
        start_date=start_d,
        end_date=end_d,
        pit_allowed_by_date=pit_allowed,
    )

    summary_dict = asdict(summary)
    if summary_dict["profit_factor"] == float("inf"):
        summary_dict["profit_factor"] = 999.0

    # Build Nifty 50 daily close lookup over the same lookback window for benchmark comparison
    nifty_daily: dict[date_type, float] = {}
    nifty_df = candles.get(NIFTY50_INDEX_SYMBOL)
    if nifty_df is not None and not nifty_df.empty and "close" in nifty_df.columns:
        nf_tmp = nifty_df[["timestamp", "close"]].copy()
        nf_tmp["_date"] = pd.to_datetime(nf_tmp["timestamp"]).dt.date
        nf_grouped = nf_tmp.sort_values("timestamp").groupby("_date")["close"].last()
        if start_d is not None or end_d is not None:
            s_d = start_d or nf_grouped.index.min()
            e_d = end_d or nf_grouped.index.max()
            nf_grouped = nf_grouped[(nf_grouped.index >= s_d) & (nf_grouped.index <= e_d)]
        elif req.lookback_days and req.lookback_days > 0 and len(nf_grouped) > req.lookback_days:
            nf_grouped = nf_grouped.iloc[-req.lookback_days :]
        nifty_daily = {d: float(c) for d, c in nf_grouped.items() if pd.notna(c) and float(c) > 0}

    nifty_dates = sorted(nifty_daily.keys())
    nifty_start_close = nifty_daily[nifty_dates[0]] if nifty_dates else None
    nifty_end_close = nifty_daily[nifty_dates[-1]] if nifty_dates else None
    if nifty_start_close and nifty_end_close and nifty_start_close > 0:
        nf_ret_pct = ((nifty_end_close / nifty_start_close) - 1.0) * 100.0
        nf_days = max(1, (nifty_dates[-1] - nifty_dates[0]).days)
        nf_years = max(nf_days / 365.25, 1.0 / 365.25)
        nf_cagr_pct = (((nifty_end_close / nifty_start_close) ** (1.0 / nf_years)) - 1.0) * 100.0
        summary_dict["nifty_return_pct"] = round(nf_ret_pct, 2)
        summary_dict["nifty_annualized_pct"] = round(max(-100.0, min(9999.0, nf_cagr_pct)), 2)

        # Recompute portfolio Annualized Return using exact Nifty window dates if trades exist
        if summary.total_trades > 0 and summary.initial_capital > 0:
            nf_ratio = summary.final_capital / summary.initial_capital
            if nf_ratio > 0:
                summary_dict["annualized_return_pct"] = round(
                    max(-100.0, min(9999.0, ((nf_ratio ** (1.0 / nf_years)) - 1.0) * 100.0)), 2
                )

    def _nifty_eq_for_date(d_str: str) -> float | None:
        if not nifty_dates or not nifty_start_close:
            return None
        try:
            target_d = date_type.fromisoformat(d_str[:10])
        except ValueError:
            return None
        prior = [d for d in nifty_dates if d <= target_d]
        c = nifty_daily[prior[-1]] if prior else nifty_start_close
        return round(req.total_capital * (c / nifty_start_close), 2)

    exp_record = ExperimentStore(settings.data_dir).save_run(
        settings=settings,
        summary=summary,
        trades_df=trades_df,
        universe_limit=None if req.universe_names else req.universe_limit,
        universe_name=resolved_universe_label,
        lookback_days=req.lookback_days,
        hypothesis=req.hypothesis,
        source="api",
    )

    trades: list[dict[str, object]] = []
    equity_curve: list[dict[str, object]] = [
        {
            "trade_num": 0,
            "date": str(nifty_dates[0]) if nifty_dates else "Start",
            "symbol": "-",
            "equity": round(req.total_capital, 2),
            "nifty_equity": round(req.total_capital, 2) if nifty_start_close else None,
            "net_pnl": 0.0,
        }
    ]

    if not trades_df.empty:
        running_equity = req.total_capital
        for idx, row in trades_df.iterrows():
            running_equity += float(row["net_pnl"])
            trade_item = {
                "date": str(row["date"]),
                "symbol": str(row["symbol"]),
                "direction": str(row["direction"]),
                "strategy": str(row["strategy"]),
                "entry_time": str(row["entry_time"]),
                "exit_time": str(row["exit_time"]),
                "entry_price": float(row["entry_price"]),
                "exit_price": float(row["exit_price"]),
                "quantity": int(row["quantity"]),
                "exit_reason": str(row["exit_reason"]),
                "gross_pnl": float(row["gross_pnl"]),
                "charges": float(row["charges"]),
                "net_pnl": float(row["net_pnl"]),
                "mfe_r": float(row.get("mfe_r", 0.0)),
                "mae_r": float(row.get("mae_r", 0.0)),
                "bars_held": int(row.get("bars_held", 0)),
                "entry_rvol": float(row.get("entry_rvol", 0.0)),
            }
            trades.append(trade_item)
            equity_curve.append(
                {
                    "trade_num": int(idx) + 1,
                    "date": str(row["date"]),
                    "symbol": str(row["symbol"]),
                    "equity": round(running_equity, 2),
                    "nifty_equity": _nifty_eq_for_date(str(row["date"])),
                    "net_pnl": float(row["net_pnl"]),
                }
            )

    return {
        "version": exp_record["version"],
        "universe_label": resolved_universe_label,
        "breakdowns": exp_record["breakdowns"],
        "summary": summary_dict,
        "equity_curve": equity_curve,
        "trades": trades,
    }


@app.post("/api/backtest/run")
def run_backtest(req: BacktestRequest) -> dict[str, object]:
    return _execute_backtest(req)


@app.post("/api/backtest/start")
def start_backtest(req: BacktestRequest) -> dict[str, str]:
    return _submit_async_job(
        _BACKTEST_JOBS,
        "Starting backtest...",
        "Backtest complete!",
        "Backtest failed",
        lambda cb: _execute_backtest(req, progress_cb=cb),
    )


@app.get("/api/backtest/status/{job_id}")
def backtest_status(job_id: str) -> dict[str, object]:
    job = _BACKTEST_JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


class ScreenerRunRequest(BaseModel):
    trade_mode: Literal["intraday", "swing"] = Field(default="intraday")
    screener_id: str = Field(default="upmoves")
    screener_params: dict[str, Any] = Field(default_factory=dict)
    universe_names: list[
        Literal["nifty50", "nifty100", "nifty250", "midcap150", "smallcap250", "microcap250", "all"]
    ] | None = Field(default=None)
    universe_name: Literal["midcap150", "smallcap250", "microcap250"] | None = Field(default=None)
    universe_limit: int | None = Field(default=50, ge=1, le=750)
    lookback_days: int | None = Field(default=60, ge=1, le=10000)
    timeframe: str = Field(default="5m")
    use_sample_if_empty: bool = Field(default=True)


def _execute_screener_run(
    req: ScreenerRunRequest,
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> dict[str, object]:
    settings = load_settings()
    candles = _load_candles_for_request(
        settings=settings,
        trade_mode=req.trade_mode,
        timeframe=req.timeframe,
        screener_id=req.screener_id,
        universe_name=req.universe_name,
        universe_limit=req.universe_limit,
        universe_names=req.universe_names,
        use_sample_if_empty=req.use_sample_if_empty,
        progress_cb=progress_cb,
    )
    mis_eligible = load_mis_eligible_symbols(settings.data_dir / "mis_eligible.csv")
    return run_screener_scan(
        screener_id=req.screener_id,
        candles_by_symbol=candles,
        trade_mode=req.trade_mode,
        screener_params=req.screener_params,
        mis_eligible=mis_eligible,
        lookback_days=req.lookback_days,
        progress_callback=progress_cb,
    )


@app.post("/api/screener/start")
def start_screener(req: ScreenerRunRequest) -> dict[str, str]:
    return _submit_async_job(
        _SCREENER_JOBS,
        "Starting screener scan...",
        "Screener scan complete!",
        "Screener scan failed",
        lambda cb: _execute_screener_run(req, progress_cb=cb),
    )


@app.get("/api/screener/status/{job_id}")
def screener_status(job_id: str) -> dict[str, object]:
    job = _SCREENER_JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


@app.get("/api/experiments")
def list_experiments(limit: int = 25) -> dict[str, object]:
    settings = load_settings()
    rows = ExperimentStore(settings.data_dir).list_experiments(limit=limit)
    return {"experiments": rows}


class SweepRequest(BaseModel):
    lookback_days: int = Field(default=125, ge=5, le=1500)
    universe_limit: int | None = Field(default=None, ge=1, le=500)
    max_workers: int = Field(default=4, ge=1, le=8)


@app.post("/api/experiments/sweep")
async def start_experiment_sweep(req: SweepRequest) -> dict[str, str]:
    """Launch a non-blocking async controlled experiment sweep in the background."""
    job_id = str(uuid4())
    _SWEEP_JOBS[job_id] = {"status": "running", "result": None, "error": None}

    async def _run_bg() -> None:
        try:
            runner = AsyncSweepRunner(load_settings(), max_workers=req.max_workers)
            payload = await runner.run_sweep(
                specs=default_6m_nse500_matrix(),
                universe_limit=req.universe_limit,
                lookback_days=req.lookback_days,
            )
            _SWEEP_JOBS[job_id] = {"status": "done", "result": payload, "error": None}
        except Exception as exc:
            _SWEEP_JOBS[job_id] = {"status": "error", "result": None, "error": str(exc)}

    asyncio.create_task(_run_bg())
    return {"sweep_job_id": job_id}


@app.get("/api/experiments/sweep/{sweep_job_id}")
def get_sweep_status(sweep_job_id: str) -> dict[str, object]:
    job = _SWEEP_JOBS.get(sweep_job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Sweep job not found")
    return job


@app.get("/api/candles/chart")
def get_chart_candles(
    symbol: str,
    date: str,
    timeframe: Literal["5m", "1d"] = "5m",
) -> dict[str, object]:
    """Return a short 5m window or a 45-session-before/after daily chart."""
    try:
        target_d = date_type.fromisoformat(date)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid date: {date}") from exc

    settings = load_settings()
    cache = ParquetCandleCache(settings.data_dir)
    df = cache.load(symbol, timeframe)
    if (df is None or df.empty) and timeframe == "1d":
        five_minute_df = cache.load(symbol, "5m")
        if five_minute_df is not None and not five_minute_df.empty:
            df = resample_5m_to_daily(five_minute_df)
    if df is None or df.empty:
        raise HTTPException(status_code=404, detail=f"No {timeframe} data cached for {symbol}")

    ts = pd.to_datetime(df["timestamp"])
    dcol = ts.dt.date
    avail_dates = sorted(dcol.unique())
    if target_d not in avail_dates:
        raise HTTPException(status_code=404, detail=f"No candles found on {date} for {symbol}")

    target_idx = avail_dates.index(target_d)
    if timeframe == "1d":
        start_idx = max(0, target_idx - 45)
        end_idx = min(len(avail_dates) - 1, target_idx + 45)
        prev_d = avail_dates[start_idx]
        next_d = avail_dates[end_idx]
        display_dates = set(avail_dates[start_idx : end_idx + 1])
        with_ind = df.copy()
        with_ind["ema_50"] = with_ind["close"].ewm(span=50, adjust=False).mean()
        with_ind["vwap"] = with_ind["close"]
    else:
        prev_d = avail_dates[target_idx - 1] if target_idx > 0 else None
        next_d = avail_dates[target_idx + 1] if target_idx + 1 < len(avail_dates) else None
        warmup_d = avail_dates[max(0, target_idx - 5)]
        display_end = next_d if next_d is not None else target_d
        sliced = df[(dcol >= warmup_d) & (dcol <= display_end)].copy()
        with_ind = add_intraday_emas(add_intraday_vwap(sliced))
        display_dates = {d for d in (prev_d, target_d, next_d) if d is not None}
    ts2 = pd.to_datetime(with_ind["timestamp"])
    with_ind["_date"] = ts2.dt.date
    with_ind["_time"] = ts2.dt.strftime("%H:%M")
    out_df = with_ind[with_ind["_date"].isin(display_dates)]

    candles = [
        {
            "timestamp": str(row["timestamp"]),
            "date": str(row["_date"]),
            "time": str(row["_time"]),
            "open": round(float(row["open"]), 2),
            "high": round(float(row["high"]), 2),
            "low": round(float(row["low"]), 2),
            "close": round(float(row["close"]), 2),
            "volume": int(row["volume"]),
            "vwap": round(float(row["vwap"]), 2),
            "ema_50": round(float(row["ema_50"]), 2),
        }
        for _, row in out_df.iterrows()
    ]
    return {
        "symbol": symbol,
        "date": str(target_d),
        "timeframe": timeframe,
        "prev_date": str(prev_d) if prev_d is not None else None,
        "next_date": str(next_d) if next_d is not None else None,
        "candles": candles,
    }


@app.get("/api/candles/trade-chart")
def get_trade_chart_candles(
    symbol: str,
    entry_time: str,
    exit_time: str,
    timeframe: Literal["5m", "1d"] = "5m",
    strategy: str = "",
    stop_loss: float | None = None,
) -> dict[str, object]:
    """Return candles spanning a trade so its entry, SL and exit can be charted."""
    try:
        entry_dt = pd.Timestamp(entry_time)
        exit_dt = pd.Timestamp(exit_time)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail="Invalid entry_time or exit_time") from exc
    entry_date = entry_dt.date()
    exit_date = exit_dt.date()
    if exit_date < entry_date:
        raise HTTPException(status_code=400, detail="exit_time must not precede entry_time")

    settings = load_settings()
    cache = ParquetCandleCache(settings.data_dir)
    df = cache.load(symbol, timeframe)
    if (df is None or df.empty) and timeframe == "1d":
        intraday_df = cache.load(symbol, "5m")
        if intraday_df is not None and not intraday_df.empty:
            df = resample_5m_to_daily(intraday_df)
    if df is None or df.empty:
        raise HTTPException(status_code=404, detail=f"No {timeframe} candles cached for {symbol}")

    ts = pd.to_datetime(df["timestamp"])
    dates = ts.dt.date
    if timeframe == "5m":
        with_ind = add_intraday_emas(add_intraday_vwap(df))
    else:
        with_ind = df.copy()
        with_ind["ema_50"] = with_ind["close"].ewm(span=50, adjust=False).mean()
        with_ind["vwap"] = with_ind["close"]
    with_ind["_date"] = dates.to_numpy()
    with_ind["_time"] = pd.to_datetime(with_ind["timestamp"]).dt.strftime("%H:%M")
    if timeframe == "1d":
        available_dates = sorted(with_ind["_date"].unique())
        entry_idx = bisect_left(available_dates, entry_date)
        exit_idx = bisect_right(available_dates, exit_date) - 1
        start_idx = max(0, entry_idx - 45)
        end_idx = min(len(available_dates) - 1, exit_idx + 45)
        chart_dates = set(available_dates[start_idx : end_idx + 1])
        out_df = with_ind[with_ind["_date"].isin(chart_dates)]
    else:
        out_df = with_ind[(with_ind["_date"] >= entry_date) & (with_ind["_date"] <= exit_date)]
    if out_df.empty:
        raise HTTPException(status_code=404, detail=f"No candles found between {entry_date} and {exit_date} for {symbol}")

    # Older saved runs predate stop-loss values in their trade records. Recover
    # the fixed day-low stop for the morning top-gainer strategy when possible.
    if stop_loss is None and strategy == "swing_morning_top_gainer_hold":
        intraday_df = cache.load(symbol, "5m")
        if intraday_df is not None and not intraday_df.empty:
            entry_ts = pd.to_datetime(intraday_df["timestamp"])
            entry_bars = intraday_df[(entry_ts.dt.date == entry_date) & (entry_ts < entry_dt)]
            if not entry_bars.empty:
                stop_loss = float(entry_bars["low"].min())

    candles = [
        {
            "timestamp": str(row["timestamp"]),
            "date": str(row["_date"]),
            "time": str(row["_time"]),
            "open": round(float(row["open"]), 2),
            "high": round(float(row["high"]), 2),
            "low": round(float(row["low"]), 2),
            "close": round(float(row["close"]), 2),
            "volume": int(row["volume"]),
            "vwap": round(float(row["vwap"]), 2),
            "ema_50": round(float(row["ema_50"]), 2),
        }
        for _, row in out_df.iterrows()
    ]
    return {
        "symbol": symbol,
        "timeframe": timeframe,
        "entry_time": entry_time,
        "exit_time": exit_time,
        "stop_loss": round(float(stop_loss), 2) if stop_loss is not None else None,
        "candles": candles,
    }
