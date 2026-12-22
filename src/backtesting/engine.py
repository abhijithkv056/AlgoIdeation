"""Isolated event-driven intraday backtesting engine using plug-and-play screeners & strategies."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta

import pandas as pd

from backtesting.metrics import BacktestSummary, compute_backtest_summary
from common.config import Settings
from common.time_utils import is_square_off_time
from data.universe import NIFTY50_INDEX_SYMBOL, is_index_symbol
from risk.costs import calculate_round_trip_charges
from risk.guardrails import DailyRiskManager
from risk.position_sizer import calculate_position_size
from screeners import ScreenerSchedule, get_screener
from strategies import get_strategy
from strategies.indicators import (
    add_adx_and_supertrend,
    add_intraday_atr,
    add_intraday_emas,
    add_intraday_vwap,
    add_rsi_and_bollinger,
    add_swing_levels,
    attach_nifty_intraday_features,
)
from strategies.signals import check_nifty_regime
from strategies.stop_loss import compute_trailed_stop_loss, resolve_initial_stop_loss


@dataclass
class _OpenPosition:
    symbol: str
    direction: str
    strategy: str
    entry_time: datetime
    entry_price: float
    stop_loss: float
    initial_stop_loss: float
    target_price: float
    quantity: int
    entry_rvol: float = 0.0
    orb_range_pct: float = 0.0
    vwap_dist_pct: float = 0.0
    breakout_vol_ratio: float = 1.0
    mfe_r: float = 0.0
    mae_r: float = 0.0
    bars_held: int = 0
    best_extreme: float = 0.0


def _parse_hhmm(hhmm: str) -> time:
    parts = hhmm.strip().split(":")
    return time(int(parts[0]), int(parts[1]))


def _schedule_times(schedule: ScreenerSchedule) -> list[time]:
    start_t = _parse_hhmm(schedule.run_time)
    if schedule.frequency == "once_daily":
        return [start_t]

    end_t = _parse_hhmm(schedule.end_time)
    step = timedelta(minutes=max(5, schedule.interval_minutes))
    cursor = datetime.combine(date(2026, 1, 1), start_t)
    end_dt = datetime.combine(date(2026, 1, 1), end_t)
    times: list[time] = []
    while cursor <= end_dt:
        times.append(cursor.time())
        cursor += step
    return times or [start_t]


def prepare_candles(
    candles_by_symbol: dict[str, pd.DataFrame],
    lookback_days: int | None = None,
    progress_callback: Callable[[int, int, str], None] | None = None,
    start_date: date | None = None,
    end_date: date | None = None,
) -> tuple[dict[str, pd.DataFrame], list[date]]:
    """Slice to lookback window (+25d warmup) and precompute VWAP, ATR, EMAs, and Swings once."""
    nifty_raw = candles_by_symbol.get(NIFTY50_INDEX_SYMBOL)
    ref_df = nifty_raw if (nifty_raw is not None and not nifty_raw.empty) else next(
        (d for d in candles_by_symbol.values() if not d.empty), None
    )
    if ref_df is None:
        return {}, []

    all_ref_dates = sorted(pd.to_datetime(ref_df["timestamp"]).dt.date.unique())
    if start_date is not None or end_date is not None:
        s_d = start_date or all_ref_dates[0]
        e_d = end_date or all_ref_dates[-1]
        eval_dates = [d for d in all_ref_dates if s_d <= d <= e_d]
        if not eval_dates:
            return {}, []
        first_idx = all_ref_dates.index(eval_dates[0])
        warmup_start = all_ref_dates[max(0, first_idx - 25)]
    elif lookback_days is not None and lookback_days > 0 and lookback_days < len(all_ref_dates):
        eval_dates = all_ref_dates[-lookback_days:]
        warmup_start = all_ref_dates[max(0, len(all_ref_dates) - lookback_days - 25)]
    else:
        eval_dates = all_ref_dates
        warmup_start = all_ref_dates[0]

    prepared: dict[str, pd.DataFrame] = {}
    total_syms = max(1, len(candles_by_symbol))
    for idx, (sym, df) in enumerate(candles_by_symbol.items(), start=1):
        if df.empty:
            continue
        ts_raw = pd.to_datetime(df["timestamp"])
        full_dates = ts_raw.dt.date
        prev_daily_ema50 = df.groupby(full_dates)["close"].last().ewm(span=50, adjust=False).mean().shift(1)
        sliced = df[full_dates >= warmup_start]
        if sliced.empty:
            continue
        with_ind = add_adx_and_supertrend(
            add_rsi_and_bollinger(add_swing_levels(add_intraday_emas(add_intraday_atr(add_intraday_vwap(sliced)))))
        )
        ts_col = pd.to_datetime(with_ind["timestamp"])
        with_ind["_date"] = ts_col.dt.date
        with_ind["_time"] = ts_col.dt.time
        daily_hl = with_ind.groupby("_date").agg(_dh=("high", "max"), _dl=("low", "min")).shift(1)
        with_ind["pdh"] = with_ind["_date"].map(daily_hl["_dh"])
        with_ind["pdl"] = with_ind["_date"].map(daily_hl["_dl"])
        prev_e50 = with_ind["_date"].map(prev_daily_ema50).fillna(with_ind["ema_50"])
        alpha50 = 2.0 / 51.0
        with_ind["daily_ema_50"] = alpha50 * with_ind["close"].astype(float) + (1.0 - alpha50) * prev_e50.astype(float)
        prepared[sym] = with_ind
        if progress_callback is not None and (idx % 10 == 0 or idx == total_syms):
            progress_callback(0, 100, f"Preparing candles ({idx}/{total_syms} symbols)...")

    attach_nifty_intraday_features(prepared, NIFTY50_INDEX_SYMBOL)
    return prepared, eval_dates


class BacktestEngine:
    """Runs plug-and-play Screener + Strategy with ₹500/trade risk & ₹2,000/day kill-switch."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def run(
        self,
        candles_by_symbol: dict[str, pd.DataFrame],
        mis_eligible: set[str] | None = None,
        lookback_days: int | None = None,
        progress_callback: Callable[[int, int, str], None] | None = None,
        prepared_data: tuple[dict[str, pd.DataFrame], list[date]] | None = None,
        start_date: date | None = None,
        end_date: date | None = None,
        pit_allowed_by_date: dict[date, set[str]] | None = None,
    ) -> tuple[pd.DataFrame, BacktestSummary]:
        """Run multi-day Intraday (5m) or Swing (1D CNC) backtest depending on `settings.trade_mode`."""
        if getattr(self.settings, "trade_mode", "intraday") == "swing":
            strategy = get_strategy(self.settings.strategy_id)
            from backtesting.swing_engine import SwingBacktestEngine
            from backtesting.swing_engine import IntradaySwingBacktestEngine

            if getattr(strategy, "engine_kind", "daily_swing") == "intraday_swing":
                return IntradaySwingBacktestEngine(self.settings).run(
                    candles_by_symbol=candles_by_symbol,
                    lookback_days=lookback_days,
                    progress_callback=progress_callback,
                    prepared_data=prepared_data,
                    start_date=start_date,
                    end_date=end_date,
                )
            return SwingBacktestEngine(self.settings).run(
                candles_by_symbol=candles_by_symbol,
                lookback_days=lookback_days,
                progress_callback=progress_callback,
                prepared_data=prepared_data,
                start_date=start_date,
                end_date=end_date,
                pit_allowed_by_date=pit_allowed_by_date,
            )

        screener = get_screener(self.settings.screener_id)
        strategy = get_strategy(self.settings.strategy_id)
        screener_params = {**screener.default_params(), **self.settings.screener_params}
        strategy_params = {**strategy.default_params(), **self.settings.strategy_params}
        optional_guards = self.settings.optional_guards_dict()
        scan_times = _schedule_times(screener.default_schedule)

        if prepared_data is not None:
            prepared, eval_dates = prepared_data
        else:
            prepared, eval_dates = prepare_candles(
                candles_by_symbol=candles_by_symbol,
                lookback_days=lookback_days,
                progress_callback=progress_callback,
                start_date=start_date,
                end_date=end_date,
            )

        if not eval_dates:
            return pd.DataFrame(), compute_backtest_summary(pd.DataFrame(), self.settings.total_capital, 0)

        nifty_df = prepared.get(NIFTY50_INDEX_SYMBOL)
        equity_candles = {k: v for k, v in prepared.items() if not is_index_symbol(k)}

        capital = self.settings.total_capital
        risk_mgr = DailyRiskManager(
            total_capital=capital,
            max_daily_loss_pct=self.settings.max_daily_loss_pct,
            max_trades_per_day=self.settings.max_trades_per_day,
            max_consecutive_losses_enabled=self.settings.max_consecutive_losses_enabled,
            max_consecutive_losses=self.settings.max_consecutive_losses,
            entry_cutoff_enabled=self.settings.entry_cutoff_enabled,
            entry_cutoff=_parse_hhmm(self.settings.entry_cutoff_time),
        )

        trade_records: list[dict[str, object]] = []
        total_days = len(eval_dates)

        for day_idx, trade_date in enumerate(eval_dates, start=1):
            if progress_callback is not None:
                progress_callback(day_idx, total_days, f"Simulating {trade_date} ({day_idx}/{total_days} days)")
            risk_mgr.reset_day(new_capital=capital)

            day_frames: dict[str, pd.DataFrame] = {}
            for sym, sdf in equity_candles.items():
                sub = sdf[sdf["_date"] == trade_date]
                if not sub.empty:
                    day_frames[sym] = sub.reset_index(drop=True)
            if not day_frames:
                continue

            nifty_day = (
                nifty_df[nifty_df["_date"] == trade_date].reset_index(drop=True)
                if nifty_df is not None
                else None
            )

            shortlist_sides: dict[str, str] = {}
            shortlist_rvol: dict[str, float] = {}
            next_scan_idx = 0

            def _run_scan(scan_t: time) -> None:
                long_list, short_list = screener.screen(
                    candles_by_symbol=equity_candles,
                    trade_date=trade_date,
                    as_of_time=scan_t,
                    mis_eligible=mis_eligible,
                    params=screener_params,
                )
                shortlist_sides.clear()
                shortlist_rvol.clear()
                for cand in long_list:
                    shortlist_sides[cand.symbol] = "LONG"
                    shortlist_rvol[cand.symbol] = cand.rvol
                for cand in short_list:
                    if cand.symbol not in shortlist_sides:
                        shortlist_sides[cand.symbol] = "SHORT"
                        shortlist_rvol[cand.symbol] = cand.rvol
                    else:
                        shortlist_sides[cand.symbol] = "BOTH"

            max_bars = max(len(df) for df in day_frames.values())
            open_positions: dict[str, _OpenPosition] = {}

            # Use a representative frame for session clock
            clock_df = next(iter(day_frames.values()))

            for bar_idx in range(3, max_bars):
                if bar_idx < len(clock_df):
                    cur_t = clock_df.iloc[bar_idx]["_time"]
                    while next_scan_idx < len(scan_times) and cur_t >= scan_times[next_scan_idx]:
                        _run_scan(scan_times[next_scan_idx])
                        next_scan_idx += 1

                # 1. Manage open positions
                for sym in list(open_positions.keys()):
                    pos = open_positions[sym]
                    sym_df = day_frames.get(sym)
                    if sym_df is None or bar_idx >= len(sym_df):
                        continue
                    bar = sym_df.iloc[bar_idx]
                    ts = pd.to_datetime(bar["timestamp"]).to_pydatetime()
                    bar_high = float(bar["high"])
                    bar_low = float(bar["low"])
                    bar_close = float(bar["close"])

                    pos.bars_held += 1
                    pos.best_extreme = (
                        max(pos.best_extreme, bar_high)
                        if pos.direction == "LONG"
                        else min(pos.best_extreme, bar_low)
                    )
                    init_risk = abs(pos.entry_price - pos.initial_stop_loss)
                    if init_risk > 0:
                        if pos.direction == "LONG":
                            pos.mfe_r = max(pos.mfe_r, (bar_high - pos.entry_price) / init_risk)
                            pos.mae_r = max(pos.mae_r, (pos.entry_price - bar_low) / init_risk)
                        else:
                            pos.mfe_r = max(pos.mfe_r, (pos.entry_price - bar_low) / init_risk)
                            pos.mae_r = max(pos.mae_r, (bar_high - pos.entry_price) / init_risk)

                    exit_price: float | None = None
                    exit_reason = ""
                    sl_enabled = getattr(strategy, "supports_sl_method", True) and self.settings.sl_method != "no_sl"
                    close_ema50_mode = sl_enabled and self.settings.sl_method == "ema_50_close"
                    d_ema50 = float(bar["daily_ema_50"]) if ("daily_ema_50" in bar and pd.notna(bar["daily_ema_50"])) else None

                    if pos.direction == "LONG":
                        trail_raised = pos.stop_loss > pos.initial_stop_loss
                        if sl_enabled and (not close_ema50_mode or trail_raised) and bar_low <= pos.stop_loss:
                            exit_price = pos.stop_loss
                            exit_reason = "TRAIL_SL" if trail_raised else "SL"
                        elif pos.target_price > 0 and bar_high >= pos.target_price:
                            exit_price = pos.target_price
                            exit_reason = "TARGET"
                        elif close_ema50_mode and d_ema50 is not None and bar_close < d_ema50:
                            exit_price = bar_close
                            exit_reason = "EMA50_CLOSE_SL"
                        else:
                            sig_exit = strategy.evaluate_exit(
                                symbol=sym,
                                df=sym_df,
                                bar_idx=bar_idx,
                                direction=pos.direction,
                                entry_price=pos.entry_price,
                                params=strategy_params,
                            )
                            if sig_exit:
                                exit_price = bar_close
                                exit_reason = sig_exit
                            elif is_square_off_time(ts):
                                exit_price = bar_close
                                exit_reason = "SQUARE_OFF"
                    else:
                        trail_lowered = pos.stop_loss < pos.initial_stop_loss
                        if sl_enabled and (not close_ema50_mode or trail_lowered) and bar_high >= pos.stop_loss:
                            exit_price = pos.stop_loss
                            exit_reason = "TRAIL_SL" if trail_lowered else "SL"
                        elif pos.target_price > 0 and bar_low <= pos.target_price:
                            exit_price = pos.target_price
                            exit_reason = "TARGET"
                        elif close_ema50_mode and d_ema50 is not None and bar_close > d_ema50:
                            exit_price = bar_close
                            exit_reason = "EMA50_CLOSE_SL"
                        else:
                            sig_exit = strategy.evaluate_exit(
                                symbol=sym,
                                df=sym_df,
                                bar_idx=bar_idx,
                                direction=pos.direction,
                                entry_price=pos.entry_price,
                                params=strategy_params,
                            )
                            if sig_exit:
                                exit_price = bar_close
                                exit_reason = sig_exit
                            elif is_square_off_time(ts):
                                exit_price = bar_close
                                exit_reason = "SQUARE_OFF"

                    if exit_price is not None:
                        gross = (
                            (exit_price - pos.entry_price) * pos.quantity
                            if pos.direction == "LONG"
                            else (pos.entry_price - exit_price) * pos.quantity
                        )
                        exit_slip = 0.0 if exit_reason in {"TARGET", "GAP_TARGET"} else self.settings.slippage_pct
                        charges = calculate_round_trip_charges(
                            pos.entry_price,
                            exit_price,
                            pos.quantity,
                            pos.direction,
                            self.settings.slippage_pct,
                            zero_brokerage=self.settings.zero_brokerage,
                            exit_slippage_pct=exit_slip,
                        )
                        net = gross - charges
                        capital += net
                        risk_mgr.record_closed_trade(net)
                        trade_records.append(
                            {
                                "date": trade_date,
                                "symbol": pos.symbol,
                                "direction": pos.direction,
                                "strategy": pos.strategy,
                                "entry_time": pos.entry_time,
                                "exit_time": ts,
                                "entry_price": pos.entry_price,
                                "stop_loss": round(pos.initial_stop_loss, 2),
                                "exit_price": exit_price,
                                "quantity": pos.quantity,
                                "exit_reason": exit_reason,
                                "gross_pnl": round(gross, 2),
                                "charges": round(charges, 2),
                                "net_pnl": round(net, 2),
                                "mfe_r": round(pos.mfe_r, 2),
                                "mae_r": round(pos.mae_r, 2),
                                "bars_held": pos.bars_held,
                                "entry_rvol": round(pos.entry_rvol, 2),
                                "orb_range_pct": pos.orb_range_pct,
                                "vwap_dist_pct": pos.vwap_dist_pct,
                                "breakout_vol_ratio": pos.breakout_vol_ratio,
                            }
                        )
                        del open_positions[sym]
                    elif self.settings.trail_sl_enabled and init_risk > 0:
                        pos.stop_loss = compute_trailed_stop_loss(
                            trail_mode=self.settings.trail_sl_mode,
                            current_sl=pos.stop_loss,
                            entry_price=pos.entry_price,
                            initial_sl=pos.initial_stop_loss,
                            direction=pos.direction,
                            bar=bar,
                            best_extreme=pos.best_extreme,
                            breakeven_r=self.settings.trail_breakeven_r,
                            trail_start_r=self.settings.trail_vwap_r,
                            chandelier_atr_mult=self.settings.chandelier_atr_mult,
                        )

                # 2. Evaluate new entries on active shortlist
                for sym, side in shortlist_sides.items():
                    if sym in open_positions:
                        continue
                    sym_df = day_frames.get(sym)
                    if sym_df is None or bar_idx >= len(sym_df):
                        continue

                    ts = pd.to_datetime(sym_df.iloc[bar_idx]["timestamp"]).to_pydatetime()
                    allowed, _ = risk_mgr.can_open_trade(ts)
                    if not allowed:
                        break

                    sides_to_try = ("LONG", "SHORT") if side == "BOTH" else (side,)
                    signal = None
                    for try_side in sides_to_try:
                        signal = strategy.evaluate_entry(
                            symbol=sym,
                            day_df=sym_df,
                            bar_idx=bar_idx,
                            allowed_side=try_side,
                            params=strategy_params,
                            optional_guards=optional_guards,
                        )
                        if signal is not None:
                            break
                    if signal is None:
                        continue
                    if self.settings.nifty_regime_enabled and not check_nifty_regime(nifty_day, ts, signal.direction):
                        continue

                    if getattr(strategy, "supports_sl_method", True):
                        final_sl = resolve_initial_stop_loss(
                            sl_method=self.settings.sl_method,
                            day_df=sym_df,
                            bar_idx=bar_idx,
                            entry_price=signal.entry_price,
                            direction=signal.direction,
                            strategy_default_sl=signal.stop_loss,
                            atr_mult=self.settings.sl_atr_mult,
                            fixed_sl_pct=self.settings.sl_fixed_pct,
                        )
                    else:
                        final_sl = signal.stop_loss
                    sl_risk = abs(signal.entry_price - final_sl)
                    if sl_risk <= 0:
                        continue
                    if "rr_ratio" in strategy_params:
                        rr_val = float(strategy_params["rr_ratio"])
                        final_target = (
                            round(signal.entry_price + sl_risk * rr_val, 2)
                            if signal.direction == "LONG"
                            else round(signal.entry_price - sl_risk * rr_val, 2)
                        )
                    elif signal.target_price > 0:
                        final_target = round(signal.target_price, 2)
                    else:
                        final_target = 0.0

                    used_margin = sum(
                        (p.entry_price * p.quantity) / self.settings.max_leverage
                        for p in open_positions.values()
                    )
                    available_capital = max(0.0, capital - used_margin)
                    qty = calculate_position_size(
                        total_capital=capital,
                        entry_price=signal.entry_price,
                        stop_loss=final_sl,
                        risk_per_trade_pct=self.settings.risk_per_trade_pct,
                        max_leverage=self.settings.max_leverage,
                        available_capital=available_capital,
                        require_full_risk_capital=True,
                    )
                    if qty <= 0:
                        continue

                    risk_mgr.register_entry()
                    open_positions[sym] = _OpenPosition(
                        symbol=sym,
                        direction=signal.direction,
                        strategy=signal.strategy,
                        entry_time=signal.timestamp,
                        entry_price=signal.entry_price,
                        stop_loss=final_sl,
                        initial_stop_loss=final_sl,
                        target_price=final_target,
                        quantity=qty,
                        entry_rvol=shortlist_rvol.get(sym, 0.0),
                        orb_range_pct=signal.orb_range_pct,
                        vwap_dist_pct=signal.vwap_dist_pct,
                        breakout_vol_ratio=signal.breakout_vol_ratio,
                        best_extreme=signal.entry_price,
                    )

        trades_df = pd.DataFrame(trade_records)
        summary = compute_backtest_summary(
            trades_df=trades_df,
            initial_capital=self.settings.total_capital,
            trading_days=total_days,
        )
        return trades_df, summary
