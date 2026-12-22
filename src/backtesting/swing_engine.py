"""Multi-day NSE Swing Trading (CNC Delivery, Long-Only) backtesting engine."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime

import pandas as pd

from backtesting.metrics import BacktestSummary, compute_backtest_summary
from common.config import Settings
from data.universe import (
    NIFTY50_INDEX_SYMBOL,
    NIFTY_SMALLCAP250_INDEX_SYMBOL,
    REGIME_INDEX_SYMBOLS,
    is_index_symbol,
)
from data.yfinance_fetcher import resample_5m_to_daily
from risk.costs import calculate_round_trip_charges
from risk.position_sizer import calculate_position_size
from screeners import get_screener
from screeners.swing_builtins import register_daily_row_cache
from strategies import get_strategy
from strategies.indicators import add_daily_swing_indicators
from strategies.stop_loss import compute_trailed_stop_loss, resolve_initial_stop_loss


@dataclass
class _SwingPosition:
    symbol: str
    direction: str
    strategy: str
    entry_date: date
    entry_time: datetime
    entry_price: float
    stop_loss: float
    initial_stop_loss: float
    target_price: float
    quantity: int
    entry_rvol: float = 0.0
    breakout_vol_ratio: float = 1.0
    mfe_r: float = 0.0
    mae_r: float = 0.0
    bars_held: int = 0
    best_extreme: float = 0.0
    extended_winner: bool = False


def _ensure_daily_df(df: pd.DataFrame) -> pd.DataFrame:
    """If cached candles are intraday (multiple rows per date), resample to 1D OHLCV."""
    if df.empty:
        return df
    ts = pd.to_datetime(df["timestamp"])
    if len(df) > ts.dt.date.nunique():
        return resample_5m_to_daily(df)
    return df


def prepare_daily_candles(
    candles_by_symbol: dict[str, pd.DataFrame],
    lookback_days: int | None = None,
    progress_callback: Callable[[int, int, str], None] | None = None,
    start_date: date | None = None,
    end_date: date | None = None,
) -> tuple[dict[str, pd.DataFrame], dict[str, dict[date, int]], list[date]]:
    """Prepare 1D OHLCV DataFrames (+260 trading-day warmup for 200-SMA/52W High) and date maps."""
    raw_daily: dict[str, pd.DataFrame] = {}
    for sym, df in candles_by_symbol.items():
        if df is not None and not df.empty:
            raw_daily[sym] = _ensure_daily_df(df)

    nifty_raw = raw_daily.get(NIFTY50_INDEX_SYMBOL)
    ref_df = nifty_raw if (nifty_raw is not None and not nifty_raw.empty) else next(
        (d for d in raw_daily.values() if not d.empty), None
    )
    if ref_df is None:
        return {}, {}, []

    all_ref_dates = sorted(pd.to_datetime(ref_df["timestamp"]).dt.date.unique())
    if start_date is not None or end_date is not None:
        s_d = start_date or all_ref_dates[0]
        e_d = end_date or all_ref_dates[-1]
        eval_dates = [d for d in all_ref_dates if s_d <= d <= e_d]
        if not eval_dates:
            return {}, {}, []
        first_idx = all_ref_dates.index(eval_dates[0])
        warmup_start = all_ref_dates[max(0, first_idx - 260)]
    elif lookback_days is not None and lookback_days > 0 and lookback_days < len(all_ref_dates):
        eval_dates = all_ref_dates[-lookback_days:]
        # Keep 260 trading days prior to eval start so 200-SMA & 52W high are warmed up
        warmup_start = all_ref_dates[max(0, len(all_ref_dates) - lookback_days - 260)]
    else:
        eval_dates = all_ref_dates
        warmup_start = all_ref_dates[0]

    nifty_ind: pd.DataFrame | None = None
    if nifty_raw is not None and not nifty_raw.empty:
        nf_slice = nifty_raw[pd.to_datetime(nifty_raw["timestamp"]).dt.date >= warmup_start]
        if not nf_slice.empty:
            nifty_ind = add_daily_swing_indicators(nf_slice, None)

    prepared: dict[str, pd.DataFrame] = {}
    date_to_idx: dict[str, dict[date, int]] = {}
    total_syms = max(1, len(raw_daily))

    for idx, (sym, df) in enumerate(raw_daily.items(), start=1):
        ts_raw = pd.to_datetime(df["timestamp"])
        sliced = df[ts_raw.dt.date >= warmup_start]
        if sliced.empty:
            continue
        if sym == NIFTY50_INDEX_SYMBOL and nifty_ind is not None:
            with_ind = nifty_ind
        elif is_index_symbol(sym):
            with_ind = add_daily_swing_indicators(sliced, None)
        else:
            with_ind = add_daily_swing_indicators(sliced, nifty_ind)
        dates_list = list(with_ind["_date"])
        idx_map = {d: i for i, d in enumerate(dates_list)}
        # Store O(1) dict lookup outside df.attrs (avoids pandas __finalize__ deepcopy overhead)
        records = with_ind.to_dict("records")
        register_daily_row_cache(with_ind, dict(zip(dates_list, records)))
        prepared[sym] = with_ind
        date_to_idx[sym] = idx_map
        if progress_callback is not None and (idx % 20 == 0 or idx == total_syms):
            progress_callback(0, 100, f"Preparing 1D swing indicators ({idx}/{total_syms} symbols)...")

    return prepared, date_to_idx, eval_dates


def _index_allows_swing_long(
    index_df: pd.DataFrame | None,
    index_map: dict[date, int] | None,
    trade_date: date,
    mode: str = "sma_200",
    sorted_dates: list[date] | None = None,
) -> bool:
    if index_df is None or index_map is None or not index_map:
        return True
    eff_date = trade_date
    if eff_date not in index_map:
        dates_seq = sorted_dates if sorted_dates is not None else sorted(index_map.keys())
        pos = bisect_right(dates_seq, trade_date) - 1
        if pos < 0:
            return True
        eff_date = dates_seq[pos]
    bar_idx = index_map[eff_date]
    row = index_df.iloc[bar_idx]
    close = float(row["close"])
    if mode == "ema_50" and "ema_50" in index_df.columns:
        return close >= float(row["ema_50"])
    if mode == "sma_50" and "sma_50" in index_df.columns:
        return close >= float(row["sma_50"])
    if mode == "ema_200" and bar_idx >= 199 and "ema_200" in index_df.columns:
        return close >= float(row["ema_200"])
    if bar_idx >= 199 and "sma_200" in index_df.columns:
        return close >= float(row["sma_200"])
    if "sma_50" in index_df.columns:
        return close >= float(row["sma_50"])
    return True


def _nifty_allows_swing_long(
    nifty_df: pd.DataFrame | None,
    nifty_map: dict[date, int] | None,
    trade_date: date,
    mode: str = "sma_200",
) -> bool:
    return _index_allows_swing_long(nifty_df, nifty_map, trade_date, mode=mode)


def _nifty_context(
    nifty_df: pd.DataFrame | None,
    nifty_map: dict[date, int] | None,
    trade_date: date,
) -> tuple[bool, float]:
    """Return (nifty_above_50sma, nifty_5d_return_pct) for `trade_date`."""
    if nifty_df is None or nifty_map is None or trade_date not in nifty_map:
        return True, 0.0
    idx = nifty_map[trade_date]
    row = nifty_df.iloc[idx]
    close = float(row["close"])
    gt_50 = close >= float(row["sma_50"]) if "sma_50" in nifty_df.columns else True
    ret_5d = 0.0
    if idx >= 5:
        prev_5 = float(nifty_df.iloc[idx - 5]["close"])
        if prev_5 > 0:
            ret_5d = ((close - prev_5) / prev_5) * 100.0
    return gt_50, ret_5d


class SwingBacktestEngine:
    """Long-Only CNC Swing Engine: 0.5% risk/trade, max 20% allocation/trade, max 5 live positions."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def run(
        self,
        candles_by_symbol: dict[str, pd.DataFrame],
        lookback_days: int | None = None,
        progress_callback: Callable[[int, int, str], None] | None = None,
        prepared_data: tuple[dict[str, pd.DataFrame], dict[str, dict[date, int]], list[date]] | None = None,
        start_date: date | None = None,
        end_date: date | None = None,
        pit_allowed_by_date: dict[date, set[str]] | None = None,
    ) -> tuple[pd.DataFrame, BacktestSummary]:
        screener = get_screener(self.settings.screener_id)
        strategy = get_strategy(self.settings.strategy_id)
        screener_params = {**screener.default_params(), **self.settings.screener_params}
        strategy_params = {**strategy.default_params(), **self.settings.strategy_params}
        optional_guards = self.settings.optional_guards_dict()

        if prepared_data is not None:
            prepared, date_to_idx, eval_dates = prepared_data
        else:
            prepared, date_to_idx, eval_dates = prepare_daily_candles(
                candles_by_symbol=candles_by_symbol,
                lookback_days=lookback_days,
                progress_callback=progress_callback,
                start_date=start_date,
                end_date=end_date,
            )
        if not eval_dates:
            return pd.DataFrame(), compute_backtest_summary(pd.DataFrame(), self.settings.total_capital, 0)

        nifty_df = prepared.get(NIFTY50_INDEX_SYMBOL)
        nifty_map = date_to_idx.get(NIFTY50_INDEX_SYMBOL)
        nifty_dates = sorted(nifty_map.keys()) if nifty_map else None

        sc_sym = REGIME_INDEX_SYMBOLS.get(
            getattr(self.settings, "smallcap_regime_index", "smallcap250"),
            NIFTY_SMALLCAP250_INDEX_SYMBOL,
        )
        smallcap_df = prepared.get(sc_sym)
        smallcap_map = date_to_idx.get(sc_sym)
        smallcap_dates = sorted(smallcap_map.keys()) if smallcap_map else None

        equity_candles = {k: v for k, v in prepared.items() if not is_index_symbol(k)}
        sym_last_date = {
            s: df["_date"].iloc[-1] for s, df in equity_candles.items() if df is not None and not df.empty
        }
        last_eval_date = eval_dates[-1]

        capital = self.settings.total_capital
        max_open = max(0, int(self.settings.max_open_positions))
        max_hold_days = int(self.settings.max_hold_days) if self.settings.max_hold_days else 0

        open_positions: dict[str, _SwingPosition] = {}
        trade_records: list[dict[str, object]] = []
        total_days = len(eval_dates)

        from datetime import time as dt_time

        scan_t = dt_time(15, 30)

        for day_idx, trade_date in enumerate(eval_dates, start=1):
            if progress_callback is not None and (day_idx % 10 == 0 or day_idx == total_days):
                progress_callback(day_idx, total_days, f"Swing simulating {trade_date} ({day_idx}/{total_days} days)")

            # 1. Manage existing overnight positions (must have opened strictly before today)
            for sym in list(open_positions.keys()):
                pos = open_positions[sym]
                sym_map = date_to_idx.get(sym)
                if sym_map is None or trade_date not in sym_map:
                    continue
                bar_idx = sym_map[trade_date]
                sym_df = equity_candles[sym]
                bar = sym_df.iloc[bar_idx]
                ts = pd.to_datetime(bar["timestamp"]).to_pydatetime()
                bar_open = float(bar["open"])
                bar_high = float(bar["high"])
                bar_low = float(bar["low"])
                bar_close = float(bar["close"])

                pos.bars_held += 1
                pos.best_extreme = max(pos.best_extreme, bar_high)
                init_risk = abs(pos.entry_price - pos.initial_stop_loss)
                if init_risk > 0:
                    pos.mfe_r = max(pos.mfe_r, (bar_high - pos.entry_price) / init_risk)
                    pos.mae_r = max(pos.mae_r, (pos.entry_price - bar_low) / init_risk)

                exit_price: float | None = None
                exit_reason = ""
                no_sl_mode = self.settings.sl_method == "no_sl"
                close_below_ema50_mode = self.settings.sl_method == "ema_50_close"
                trail_raised = pos.stop_loss > pos.initial_stop_loss

                # Realistic gap handling at market open
                sl_active = (not no_sl_mode) or pos.extended_winner
                if sl_active and (not close_below_ema50_mode or trail_raised or pos.extended_winner) and bar_open <= pos.stop_loss:
                    exit_price = bar_open
                    exit_reason = "GAP_TRAIL_SL" if trail_raised else "GAP_SL"
                elif pos.target_price > 0 and bar_open >= pos.target_price:
                    exit_price = bar_open
                    exit_reason = "GAP_TARGET"
                elif sl_active and (not close_below_ema50_mode or trail_raised or pos.extended_winner) and bar_low <= pos.stop_loss:
                    exit_price = pos.stop_loss
                    exit_reason = "TRAIL_SL" if trail_raised else "SL"
                elif pos.target_price > 0 and bar_high >= pos.target_price:
                    exit_price = pos.target_price
                    exit_reason = "TARGET"
                elif close_below_ema50_mode and "ema_50" in bar and pd.notna(bar["ema_50"]) and bar_close < float(bar["ema_50"]):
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
                    elif trade_date >= sym_last_date.get(sym, last_eval_date) and trade_date < last_eval_date:
                        exit_price = bar_close
                        exit_reason = "DELISTED_EXIT"
                    elif max_hold_days > 0 and pos.bars_held >= max_hold_days and not pos.extended_winner:
                        extend_r = float(getattr(self.settings, "extend_max_hold_r", 0.0))
                        curr_r = ((bar_close - pos.entry_price) / init_risk) if init_risk > 0 else 0.0
                        if extend_r > 0 and curr_r > extend_r:
                            pos.extended_winner = True
                            pos.stop_loss = max(pos.stop_loss, round(bar_close * 0.95, 2))
                        else:
                            exit_price = bar_close
                            exit_reason = "TIME_STOP"

                if exit_price is not None:
                    gross = (exit_price - pos.entry_price) * pos.quantity
                    exit_slip = 0.0 if exit_reason in {"TARGET", "GAP_TARGET"} else self.settings.slippage_pct
                    charges = calculate_round_trip_charges(
                        entry_price=pos.entry_price,
                        exit_price=exit_price,
                        quantity=pos.quantity,
                        direction="LONG",
                        slippage_pct=self.settings.slippage_pct,
                        zero_brokerage=True,
                        trade_segment="swing",
                        exit_slippage_pct=exit_slip,
                    )
                    net = gross - charges
                    capital += net
                    trade_records.append(
                        {
                            "date": trade_date,
                            "symbol": pos.symbol,
                            "direction": "LONG",
                            "strategy": pos.strategy,
                            "entry_time": pos.entry_time,
                            "exit_time": ts,
                            "entry_price": pos.entry_price,
                            "stop_loss": round(pos.initial_stop_loss, 2),
                            "exit_price": round(exit_price, 2),
                            "quantity": pos.quantity,
                            "exit_reason": exit_reason,
                            "gross_pnl": round(gross, 2),
                            "charges": round(charges, 2),
                            "net_pnl": round(net, 2),
                            "mfe_r": round(pos.mfe_r, 2),
                            "mae_r": round(pos.mae_r, 2),
                            "bars_held": pos.bars_held,
                            "entry_rvol": round(pos.entry_rvol, 2),
                            "orb_range_pct": 0.0,
                            "vwap_dist_pct": 0.0,
                            "breakout_vol_ratio": pos.breakout_vol_ratio,
                        }
                    )
                    del open_positions[sym]
                elif pos.extended_winner and getattr(self.settings, "extend_max_hold_trail", False):
                    pos.stop_loss = max(pos.stop_loss, round(bar_close * 0.95, 2))
                elif self.settings.trail_sl_enabled and init_risk > 0:
                    pos.stop_loss = compute_trailed_stop_loss(
                        trail_mode=self.settings.trail_sl_mode,
                        current_sl=pos.stop_loss,
                        entry_price=pos.entry_price,
                        initial_sl=pos.initial_stop_loss,
                        direction="LONG",
                        bar=bar,
                        best_extreme=pos.best_extreme,
                        breakeven_r=self.settings.trail_breakeven_r,
                        trail_start_r=self.settings.trail_vwap_r,
                        chandelier_atr_mult=self.settings.chandelier_atr_mult,
                        profit_lock_r=float(getattr(self.settings, "profit_lock_r", 0.25)),
                    )

            # 2. Screen & open new Long-Only CNC entries at daily close (skipped if slots full or bear Nifty regime)
            if max_open > 0 and len(open_positions) >= max_open:
                continue
            if self.settings.nifty_regime_enabled and not _index_allows_swing_long(
                nifty_df,
                nifty_map,
                trade_date,
                mode=getattr(self.settings, "nifty_regime_mode", "sma_200"),
                sorted_dates=nifty_dates,
            ):
                continue
            if getattr(self.settings, "smallcap_regime_enabled", False) and not _index_allows_swing_long(
                smallcap_df,
                smallcap_map,
                trade_date,
                mode=getattr(self.settings, "smallcap_regime_mode", "ema_50"),
                sorted_dates=smallcap_dates,
            ):
                continue

            nf_gt50, nf_ret5 = _nifty_context(nifty_df, nifty_map, trade_date)
            day_guards = {
                **optional_guards,
                "_nifty_gt_sma50": nf_gt50,
                "_nifty_ret_5d": nf_ret5,
            }

            long_list, _ = screener.screen(
                candles_by_symbol=equity_candles,
                trade_date=trade_date,
                as_of_time=scan_t,
                mis_eligible=None,
                params=screener_params,
            )

            allowed_today = pit_allowed_by_date.get(trade_date) if pit_allowed_by_date is not None else None
            max_new_day = max(0, int(getattr(self.settings, "max_new_trades_per_day", 0)))
            entered_today = 0
            for cand in long_list:
                if max_open > 0 and len(open_positions) >= max_open:
                    break
                if max_new_day > 0 and entered_today >= max_new_day:
                    break
                sym = cand.symbol
                if sym in open_positions or cand.side != "LONG":
                    continue
                if allowed_today is not None and sym not in allowed_today:
                    continue
                sym_map = date_to_idx.get(sym)
                if sym_map is None or trade_date not in sym_map:
                    continue
                bar_idx = sym_map[trade_date]
                sym_df = equity_candles[sym]

                signal = strategy.evaluate_entry(
                    symbol=sym,
                    day_df=sym_df,
                    bar_idx=bar_idx,
                    allowed_side="LONG",
                    params=strategy_params,
                    optional_guards=day_guards,
                )
                if signal is None or signal.direction != "LONG":
                    continue

                final_sl = resolve_initial_stop_loss(
                    sl_method=self.settings.sl_method,
                    day_df=sym_df,
                    bar_idx=bar_idx,
                    entry_price=signal.entry_price,
                    direction="LONG",
                    strategy_default_sl=signal.stop_loss,
                    atr_mult=self.settings.sl_atr_mult,
                    fixed_sl_pct=self.settings.sl_fixed_pct,
                )
                sl_risk = signal.entry_price - final_sl
                if sl_risk <= 0:
                    continue

                if "rr_ratio" in strategy_params:
                    rr_val = float(strategy_params["rr_ratio"])
                    final_target = round(signal.entry_price + sl_risk * rr_val, 2)
                elif signal.target_price > 0:
                    final_target = round(signal.target_price, 2)
                else:
                    final_target = 0.0

                deployed_cash = sum(p.entry_price * p.quantity for p in open_positions.values())
                free_cash = max(0.0, capital - deployed_cash)
                qty = calculate_position_size(
                    total_capital=capital,
                    entry_price=signal.entry_price,
                    stop_loss=final_sl,
                    risk_per_trade_pct=self.settings.risk_per_trade_pct,
                    max_leverage=1.0,  # Strict 1.0x CNC delivery cash
                    available_capital=free_cash,
                    require_full_risk_capital=True,
                )
                if qty <= 0:
                    continue

                open_positions[sym] = _SwingPosition(
                    symbol=sym,
                    direction="LONG",
                    strategy=signal.strategy,
                    entry_date=trade_date,
                    entry_time=signal.timestamp,
                    entry_price=signal.entry_price,
                    stop_loss=final_sl,
                    initial_stop_loss=final_sl,
                    target_price=final_target,
                    quantity=qty,
                    entry_rvol=cand.rvol,
                    breakout_vol_ratio=signal.breakout_vol_ratio,
                    best_extreme=signal.entry_price,
                )
                entered_today += 1

        # Mark remaining open swing trades at final evaluation day close so total return reflects full book
        last_date = eval_dates[-1]
        for sym, pos in list(open_positions.items()):
            sym_df = equity_candles[sym]
            last_idx = date_to_idx[sym].get(last_date, len(sym_df) - 1)
            bar = sym_df.iloc[last_idx]
            exit_price = float(bar["close"])
            ts = pd.to_datetime(bar["timestamp"]).to_pydatetime()
            gross = (exit_price - pos.entry_price) * pos.quantity
            charges = calculate_round_trip_charges(
                entry_price=pos.entry_price,
                exit_price=exit_price,
                quantity=pos.quantity,
                direction="LONG",
                slippage_pct=self.settings.slippage_pct,
                zero_brokerage=True,
                trade_segment="swing",
            )
            net = gross - charges
            capital += net
            trade_records.append(
                {
                    "date": last_date,
                    "symbol": pos.symbol,
                    "direction": "LONG",
                    "strategy": pos.strategy,
                    "entry_time": pos.entry_time,
                    "exit_time": ts,
                    "entry_price": pos.entry_price,
                    "stop_loss": round(pos.initial_stop_loss, 2),
                    "exit_price": round(exit_price, 2),
                    "quantity": pos.quantity,
                    "exit_reason": "END_OF_TEST",
                    "gross_pnl": round(gross, 2),
                    "charges": round(charges, 2),
                    "net_pnl": round(net, 2),
                    "mfe_r": round(pos.mfe_r, 2),
                    "mae_r": round(pos.mae_r, 2),
                    "bars_held": max(1, pos.bars_held),
                    "entry_rvol": round(pos.entry_rvol, 2),
                    "orb_range_pct": 0.0,
                    "vwap_dist_pct": 0.0,
                    "breakout_vol_ratio": pos.breakout_vol_ratio,
                }
            )

        trades_df = pd.DataFrame(trade_records)
        summary = compute_backtest_summary(
            trades_df=trades_df,
            initial_capital=self.settings.total_capital,
            trading_days=total_days,
        )
        return trades_df, summary


class IntradaySwingBacktestEngine:
    """5m-triggered swing engine for overnight strategies with intraday exits."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def run(
        self,
        candles_by_symbol: dict[str, pd.DataFrame],
        lookback_days: int | None = None,
        progress_callback: Callable[[int, int, str], None] | None = None,
        prepared_data: tuple[dict[str, pd.DataFrame], list[date]] | None = None,
        start_date: date | None = None,
        end_date: date | None = None,
        pit_allowed_by_date: dict[date, set[str]] | None = None,
    ) -> tuple[pd.DataFrame, BacktestSummary]:
        """Run an overnight swing strategy while preserving 5m entry/SL/exit timing."""
        from datetime import time as dt_time

        from backtesting.engine import prepare_candles
        from risk.guardrails import DailyRiskManager

        screener = get_screener(self.settings.screener_id)
        strategy = get_strategy(self.settings.strategy_id)
        screener_params = {**screener.default_params(), **self.settings.screener_params}
        strategy_params = {**strategy.default_params(), **self.settings.strategy_params}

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
        # Keep contiguous row ranges for each date. Re-filtering every full
        # symbol history on every simulation day is needlessly quadratic over
        # a large universe and multi-year cache.
        date_ranges: dict[str, dict[date, tuple[int, int]]] = {}
        for sym, full_df in equity_candles.items():
            dates = full_df["_date"].to_numpy()
            if len(dates) == 0:
                continue
            starts = [0]
            starts.extend((i for i in range(1, len(dates)) if dates[i] != dates[i - 1]))
            starts.append(len(dates))
            date_ranges[sym] = {
                dates[start]: (start, end)
                for start, end in zip(starts[:-1], starts[1:])
            }
        capital = self.settings.total_capital
        max_open = max(0, int(self.settings.max_open_positions))
        max_new_day = max(0, int(self.settings.max_new_trades_per_day))
        risk_mgr = DailyRiskManager(
            total_capital=capital,
            max_daily_loss_pct=self.settings.max_daily_loss_pct,
            max_trades_per_day=self.settings.max_trades_per_day,
            max_consecutive_losses_enabled=self.settings.max_consecutive_losses_enabled,
            max_consecutive_losses=self.settings.max_consecutive_losses,
            entry_cutoff_enabled=False,
            entry_cutoff=dt_time(15, 30),
        )

        @dataclass
        class _Position:
            symbol: str
            strategy: str
            entry_date: date
            entry_time: datetime
            entry_price: float
            stop_loss: float
            initial_stop_loss: float
            quantity: int
            entry_rvol: float = 0.0
            mfe_r: float = 0.0
            mae_r: float = 0.0
            bars_held: int = 0

        positions: dict[str, _Position] = {}
        trade_records: list[dict[str, object]] = []
        date_index = {d: i for i, d in enumerate(eval_dates)}
        scan_t = dt_time(12, 0)
        entry_t = dt_time(12, 5)
        exit_t = dt_time(14, 0)
        try:
            entry_t = strategy_params.get("entry_time_hhmm", 1205)
            entry_t = dt_time(int(entry_t) // 100, int(entry_t) % 100)
            exit_t = strategy_params.get("exit_time_hhmm", 1400)
            exit_t = dt_time(int(exit_t) // 100, int(exit_t) % 100)
        except (TypeError, ValueError):
            pass
        exit_after_sessions = max(1, int(strategy_params.get("exit_after_sessions", 2)))

        def _append_trade(pos: _Position, exit_time: datetime, exit_price: float, reason: str) -> None:
            nonlocal capital
            gross = (exit_price - pos.entry_price) * pos.quantity
            exit_slip = self.settings.slippage_pct if reason not in {"SL", "GAP_SL"} else self.settings.slippage_pct
            charges = calculate_round_trip_charges(
                entry_price=pos.entry_price,
                exit_price=exit_price,
                quantity=pos.quantity,
                direction="LONG",
                slippage_pct=self.settings.slippage_pct,
                zero_brokerage=True,
                trade_segment="swing",
                exit_slippage_pct=exit_slip,
            )
            net = gross - charges
            capital += net
            risk_mgr.record_closed_trade(net)
            trade_records.append(
                {
                    "date": exit_time.date(),
                    "symbol": pos.symbol,
                    "direction": "LONG",
                    "strategy": pos.strategy,
                    "entry_time": pos.entry_time,
                    "exit_time": exit_time,
                    "entry_price": round(pos.entry_price, 2),
                    "stop_loss": round(pos.initial_stop_loss, 2),
                    "exit_price": round(exit_price, 2),
                    "quantity": pos.quantity,
                    "exit_reason": reason,
                    "gross_pnl": round(gross, 2),
                    "charges": round(charges, 2),
                    "net_pnl": round(net, 2),
                    "mfe_r": round(pos.mfe_r, 2),
                    "mae_r": round(pos.mae_r, 2),
                    "bars_held": pos.bars_held,
                    "entry_rvol": round(pos.entry_rvol, 2),
                    "orb_range_pct": 0.0,
                    "vwap_dist_pct": 0.0,
                    "breakout_vol_ratio": 1.0,
                }
            )

        total_days = len(eval_dates)
        for day_idx, trade_date in enumerate(eval_dates):
            if progress_callback is not None:
                progress_callback(day_idx + 1, total_days, f"Intraday swing simulating {trade_date} ({day_idx + 1}/{total_days} days)")
            risk_mgr.reset_day(new_capital=capital)

            day_frames: dict[str, pd.DataFrame] = {}
            for sym, full_df in equity_candles.items():
                bounds = date_ranges[sym].get(trade_date)
                if bounds is not None:
                    start, end = bounds
                    day_frames[sym] = full_df.iloc[start:end].reset_index(drop=True)
            if not day_frames:
                continue

            time_rows: dict[str, dict[dt_time, pd.Series]] = {}
            all_times: set[dt_time] = set()
            for sym, frame in day_frames.items():
                rows = {
                    (row["_time"] if "_time" in frame.columns else pd.to_datetime(row["timestamp"]).time()): row
                    for row in frame.to_dict("records")
                }
                time_rows[sym] = rows
                all_times.update(rows)

            shortlist: dict[str, float] = {}
            entered_today = 0
            scanned = False
            for cur_t in sorted(all_times):
                if not scanned and cur_t >= scan_t:
                    long_list, _ = screener.screen(
                        candles_by_symbol=equity_candles,
                        trade_date=trade_date,
                        as_of_time=scan_t,
                        mis_eligible=None,
                        params=screener_params,
                    )
                    shortlist = {cand.symbol: cand.rvol for cand in long_list}
                    scanned = True

                # Manage positions first. A stop wins over the scheduled time exit.
                for sym in list(positions):
                    row = time_rows.get(sym, {}).get(cur_t)
                    if row is None:
                        continue
                    pos = positions[sym]
                    bar_open = float(row["open"])
                    bar_high = float(row["high"])
                    bar_low = float(row["low"])
                    bar_close = float(row["close"])
                    ts = pd.to_datetime(row["timestamp"]).to_pydatetime()
                    pos.bars_held += 1
                    init_risk = pos.entry_price - pos.stop_loss
                    if init_risk > 0:
                        pos.mfe_r = max(pos.mfe_r, (bar_high - pos.entry_price) / init_risk)
                        pos.mae_r = max(pos.mae_r, (pos.entry_price - bar_low) / init_risk)

                    exit_price: float | None = None
                    reason = ""
                    if bar_open <= pos.stop_loss:
                        exit_price, reason = bar_open, "GAP_SL"
                    elif bar_low <= pos.stop_loss:
                        exit_price, reason = pos.stop_loss, "SL"
                    elif (
                        date_index[trade_date] - date_index[pos.entry_date] >= exit_after_sessions
                        and cur_t >= exit_t
                    ):
                        exit_price, reason = bar_close, "TIME_EXIT"
                    if exit_price is not None:
                        _append_trade(pos, ts, exit_price, reason)
                        del positions[sym]

                # Entry is deliberately on the 12:05 bar open, after the 12:00
                # snapshot has been completed and ranked.
                if cur_t != entry_t or not shortlist:
                    continue
                for sym, entry_rvol in shortlist.items():
                    if sym in positions or sym not in day_frames:
                        continue
                    if max_open > 0 and len(positions) >= max_open:
                        break
                    if max_new_day > 0 and entered_today >= max_new_day:
                        break
                    row = time_rows[sym].get(cur_t)
                    if row is None:
                        continue
                    sym_df = day_frames[sym]
                    bar_idx = int(sym_df.index[sym_df["_time"] == cur_t][0]) if "_time" in sym_df.columns else -1
                    if bar_idx < 1:
                        continue
                    allowed, _ = risk_mgr.can_open_trade(pd.to_datetime(row["timestamp"]).to_pydatetime())
                    if not allowed:
                        break
                    signal = strategy.evaluate_entry(
                        symbol=sym,
                        day_df=sym_df,
                        bar_idx=bar_idx,
                        allowed_side="LONG",
                        params=strategy_params,
                        optional_guards={},
                    )
                    if signal is None:
                        continue
                    stop_loss = float(signal.stop_loss)
                    entry_price = float(signal.entry_price)
                    if stop_loss >= entry_price:
                        continue
                    free_cash = max(0.0, capital - sum(p.entry_price * p.quantity for p in positions.values()))
                    qty = calculate_position_size(
                        total_capital=capital,
                        entry_price=entry_price,
                        stop_loss=stop_loss,
                        risk_per_trade_pct=self.settings.risk_per_trade_pct,
                        max_leverage=1.0,
                        available_capital=free_cash,
                        require_full_risk_capital=True,
                    )
                    if qty <= 0:
                        continue
                    pos = _Position(
                        symbol=sym,
                        strategy=signal.strategy,
                        entry_date=trade_date,
                        entry_time=signal.timestamp,
                        entry_price=entry_price,
                        stop_loss=stop_loss,
                        initial_stop_loss=stop_loss,
                        quantity=qty,
                        entry_rvol=entry_rvol,
                    )
                    positions[sym] = pos
                    risk_mgr.register_entry()
                    entered_today += 1
                    # The entry bar is live after its open. Apply its low to the
                    # fixed stop without using any later bar for the stop level.
                    if float(row["low"]) <= stop_loss:
                        _append_trade(pos, pd.to_datetime(row["timestamp"]).to_pydatetime(), stop_loss, "SL")
                        del positions[sym]

        # Mark remaining positions at the final available 5m close.
        for sym, pos in list(positions.items()):
            frame = equity_candles.get(sym)
            if frame is None or frame.empty:
                continue
            row = frame.iloc[-1]
            _append_trade(pos, pd.to_datetime(row["timestamp"]).to_pydatetime(), float(row["close"]), "END_OF_TEST")

        trades_df = pd.DataFrame(trade_records)
        return trades_df, compute_backtest_summary(trades_df, self.settings.total_capital, total_days)
