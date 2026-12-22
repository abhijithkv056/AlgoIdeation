"""Live/Paper trading engine using the exact same plug-and-play Screener & Strategy plugins."""

from __future__ import annotations

import logging
from datetime import time

import pandas as pd

from common.config import Settings
from common.notifier import TelegramNotifier
from common.time_utils import IST, is_square_off_time, now_ist
from data.cache import ParquetCandleCache
from data.sample_generator import generate_synthetic_intraday
from data.universe import NIFTY50_INDEX_SYMBOL, is_index_symbol, load_mis_eligible_symbols, load_nse500_universe
from live.auth import authenticate_fyers
from live.order_manager import OrderManager, TradeJournal
from risk.guardrails import DailyRiskManager
from risk.position_sizer import calculate_position_size
from screeners import get_screener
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


class LiveTradingEngine:
    """Orchestrates daily auth, scheduled screener, shortlist monitoring, and 15:10 square-off."""

    def __init__(self, settings: Settings, logger: logging.Logger | None = None) -> None:
        self.settings = settings
        self.logger = logger or logging.getLogger(__name__)
        self.notifier = TelegramNotifier(
            bot_token=settings.telegram_bot_token,
            chat_id=settings.telegram_chat_id,
            logger=self.logger,
        )
        self.journal = TradeJournal(settings.data_dir / "trades.sqlite3")
        self.fyers_client: object | None = None
        self.order_mgr = OrderManager(
            mode=settings.trading_mode,
            journal=self.journal,
            notifier=self.notifier,
            fyers_client=None,
            slippage_pct=settings.slippage_pct,
            logger=self.logger,
        )
        cutoff_parts = settings.entry_cutoff_time.split(":")
        cutoff_t = time(int(cutoff_parts[0]), int(cutoff_parts[1]))
        self.risk_mgr = DailyRiskManager(
            total_capital=settings.total_capital,
            max_daily_loss_pct=settings.max_daily_loss_pct,
            max_trades_per_day=settings.max_trades_per_day,
            max_consecutive_losses_enabled=settings.max_consecutive_losses_enabled,
            max_consecutive_losses=settings.max_consecutive_losses,
            entry_cutoff_enabled=settings.entry_cutoff_enabled,
            entry_cutoff=cutoff_t,
        )

    def authenticate(self) -> None:
        """Authenticate with FYERS (skipped in local paper mode without credentials)."""
        if self.settings.trading_mode == "paper" and not self.settings.fyers_app_id:
            self.logger.info("Paper mode without FYERS credentials: running with local/cached data.")
            self.notifier.send("[PAPER] Engine initialized locally (no FYERS credentials).")
            return

        self.fyers_client = authenticate_fyers(self.settings, logger=self.logger)
        self.order_mgr.fyers_client = self.fyers_client
        self.notifier.send(f"[{self.settings.trading_mode.upper()}] FYERS auth succeeded. System ready.")

    def run_local_paper_session(self) -> None:
        """Run a single-day local paper simulation using cached or synthetic data."""
        self.authenticate()
        screener = get_screener(self.settings.screener_id)
        strategy = get_strategy(self.settings.strategy_id)
        screener_params = {**screener.default_params(), **self.settings.screener_params}
        strategy_params = {**strategy.default_params(), **self.settings.strategy_params}
        optional_guards = self.settings.optional_guards_dict()

        cache = ParquetCandleCache(self.settings.data_dir)
        symbols = load_nse500_universe(self.settings.data_dir / "nse500.csv")
        mis_eligible = load_mis_eligible_symbols(self.settings.data_dir / "mis_eligible.csv")

        candles: dict[str, pd.DataFrame] = {}
        for sym in [*symbols, NIFTY50_INDEX_SYMBOL]:
            df = cache.load(sym, "5m")
            if df is not None and not df.empty:
                candles[sym] = df

        if not candles:
            self.logger.info("No cached 5m candles found; generating synthetic session for local paper run.")
            candles = generate_synthetic_intraday(symbols=symbols, num_days=25, cache=cache)

        prepared = {
            sym: add_adx_and_supertrend(
                add_rsi_and_bollinger(add_swing_levels(add_intraday_emas(add_intraday_atr(add_intraday_vwap(df)))))
            )
            for sym, df in candles.items()
        }
        attach_nifty_intraday_features(prepared, NIFTY50_INDEX_SYMBOL)
        nifty_df = prepared.get(NIFTY50_INDEX_SYMBOL)
        equities = {k: v for k, v in prepared.items() if not is_index_symbol(k)}

        sample_sym = next(iter(equities.values()))
        last_date = pd.to_datetime(sample_sym["timestamp"]).dt.date.max()
        self.risk_mgr.reset_day()

        long_list, short_list = screener.screen(
            candles_by_symbol=equities,
            trade_date=last_date,
            as_of_time=time(9, 30),
            mis_eligible=mis_eligible,
            params=screener_params,
        )
        shortlist = {c.symbol: "LONG" for c in long_list}
        for c in short_list:
            shortlist.setdefault(c.symbol, "SHORT")

        self.notifier.send(
            f"[PAPER] Screener ({screener.id}) for {last_date}: {len(long_list)} Longs, {len(short_list)} Shorts"
        )
        if not shortlist:
            self.logger.info("No stocks passed opening screener for %s.", last_date)
            return

        day_frames = {
            sym: equities[sym][pd.to_datetime(equities[sym]["timestamp"]).dt.date == last_date].reset_index(drop=True)
            for sym in shortlist
        }
        nifty_day = (
            nifty_df[pd.to_datetime(nifty_df["timestamp"]).dt.date == last_date].reset_index(drop=True)
            if nifty_df is not None
            else None
        )
        max_bars = max((len(df) for df in day_frames.values()), default=0)
        initial_sls: dict[str, float] = {}

        for bar_idx in range(3, max_bars):
            for sym in list(self.order_mgr.open_positions.keys()):
                pos = self.order_mgr.open_positions[sym]
                df = day_frames[sym]
                if bar_idx >= len(df):
                    continue
                bar = df.iloc[bar_idx]
                ts = pd.to_datetime(bar["timestamp"]).to_pydatetime()
                hi, lo, cl = float(bar["high"]), float(bar["low"]), float(bar["close"])

                exit_px: float | None = None
                reason = ""
                if pos.direction == "LONG":
                    if lo <= pos.stop_loss:
                        exit_px, reason = pos.stop_loss, "SL"
                    elif hi >= pos.target_price:
                        exit_px, reason = pos.target_price, "TARGET"
                    elif is_square_off_time(ts):
                        exit_px, reason = cl, "SQUARE_OFF"
                else:
                    if hi >= pos.stop_loss:
                        exit_px, reason = pos.stop_loss, "SL"
                    elif lo <= pos.target_price:
                        exit_px, reason = pos.target_price, "TARGET"
                    elif is_square_off_time(ts):
                        exit_px, reason = cl, "SQUARE_OFF"

                if exit_px is not None:
                    net = self.order_mgr.exit(sym, ts, exit_px, reason)
                    self.risk_mgr.record_closed_trade(net)
                    initial_sls.pop(sym, None)
                elif self.settings.trail_sl_enabled:
                    pos.stop_loss = compute_trailed_stop_loss(
                        trail_mode=self.settings.trail_sl_mode,
                        current_sl=pos.stop_loss,
                        entry_price=pos.entry_price,
                        initial_sl=initial_sls.get(sym, pos.stop_loss),
                        direction=pos.direction,
                        bar=bar,
                        best_extreme=hi if pos.direction == "LONG" else lo,
                        breakeven_r=self.settings.trail_breakeven_r,
                        trail_start_r=self.settings.trail_vwap_r,
                        chandelier_atr_mult=self.settings.chandelier_atr_mult,
                    )

            for sym, side in shortlist.items():
                if sym in self.order_mgr.open_positions or bar_idx >= len(day_frames[sym]):
                    continue
                ts = pd.to_datetime(day_frames[sym].iloc[bar_idx]["timestamp"]).to_pydatetime()
                allowed, _ = self.risk_mgr.can_open_trade(ts)
                if not allowed:
                    break
                sig = strategy.evaluate_entry(
                    sym,
                    day_frames[sym],
                    bar_idx,
                    side,
                    strategy_params,
                    optional_guards=optional_guards,
                )
                if sig is None:
                    continue
                if self.settings.nifty_regime_enabled and not check_nifty_regime(nifty_day, ts, sig.direction):
                    continue
                final_sl = resolve_initial_stop_loss(
                    sl_method=self.settings.sl_method,
                    day_df=day_frames[sym],
                    bar_idx=bar_idx,
                    entry_price=sig.entry_price,
                    direction=sig.direction,
                    strategy_default_sl=sig.stop_loss,
                    atr_mult=self.settings.sl_atr_mult,
                    fixed_sl_pct=self.settings.sl_fixed_pct,
                )
                used_margin = sum(
                    (p.entry_price * p.quantity) / self.settings.max_leverage
                    for p in self.order_mgr.open_positions.values()
                )
                available_capital = max(0.0, self.settings.total_capital - used_margin)
                qty = calculate_position_size(
                    self.settings.total_capital,
                    sig.entry_price,
                    final_sl,
                    self.settings.risk_per_trade_pct,
                    max_leverage=self.settings.max_leverage,
                    available_capital=available_capital,
                    require_full_risk_capital=True,
                )
                if qty > 0 and self.order_mgr.enter(sig, qty) is not None:
                    initial_sls[sym] = final_sl
                    self.risk_mgr.register_entry()

        self.notifier.send(
            f"[PAPER] EOD Summary ({last_date}): Trades={self.risk_mgr.trades_taken} | "
            f"Net P&L=INR {self.risk_mgr.realized_pnl:.2f}"
        )

    def start_server_scheduler(self) -> None:
        """Start blocking IST scheduler for headless server execution."""
        from apscheduler.schedulers.blocking import BlockingScheduler

        scheduler = BlockingScheduler(timezone=IST)
        scheduler.add_job(self.authenticate, "cron", day_of_week="mon-fri", hour=8, minute=45)
        scheduler.add_job(self.risk_mgr.reset_day, "cron", day_of_week="mon-fri", hour=9, minute=5)
        scheduler.add_job(
            lambda: self.order_mgr.square_off_all(now_ist(), {}),
            "cron",
            day_of_week="mon-fri",
            hour=15,
            minute=10,
        )
        self.logger.info("Server scheduler started in Asia/Kolkata (IST). Waiting for market schedule...")
        scheduler.start()
