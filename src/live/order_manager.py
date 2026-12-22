"""Paper and live FYERS order managers with SQLite trade journaling."""

from __future__ import annotations

import logging
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from common.notifier import TelegramNotifier
from risk.costs import calculate_round_trip_charges
from strategies.base import TradeSignal


def _round_to_tick(price: float, tick: float = 0.05) -> float:
    """Round price to the nearest NSE equity tick size (INR 0.05)."""
    return round(round(price / tick) * tick, 2)


@dataclass
class LivePosition:
    """Active intraday position tracked by the live/paper engine."""

    symbol: str
    direction: str
    strategy: str
    entry_time: datetime
    entry_price: float
    stop_loss: float
    target_price: float
    quantity: int
    order_id: str = ""
    target_order_id: str = ""


class TradeJournal:
    """Lightweight SQLite journal for paper and live intraday trades."""

    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(db_path)
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                mode TEXT,
                symbol TEXT,
                direction TEXT,
                strategy TEXT,
                entry_time TEXT,
                exit_time TEXT,
                entry_price REAL,
                exit_price REAL,
                quantity INTEGER,
                exit_reason TEXT,
                gross_pnl REAL,
                charges REAL,
                net_pnl REAL
            )
            """
        )
        self.conn.commit()

    def record(
        self,
        mode: str,
        pos: LivePosition,
        exit_time: datetime,
        exit_price: float,
        exit_reason: str,
        slippage_pct: float = 0.00015,
    ) -> float:
        """Persist a closed trade and return net P&L."""
        gross = (
            (exit_price - pos.entry_price) * pos.quantity
            if pos.direction == "LONG"
            else (pos.entry_price - exit_price) * pos.quantity
        )
        exit_slip = 0.0 if exit_reason in {"TARGET", "GAP_TARGET"} else slippage_pct
        charges = calculate_round_trip_charges(
            pos.entry_price,
            exit_price,
            pos.quantity,
            pos.direction,
            slippage_pct,
            exit_slippage_pct=exit_slip,
        )
        net = gross - charges

        self.conn.execute(
            """
            INSERT INTO trades (
                mode, symbol, direction, strategy, entry_time, exit_time,
                entry_price, exit_price, quantity, exit_reason,
                gross_pnl, charges, net_pnl
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                mode,
                pos.symbol,
                pos.direction,
                pos.strategy,
                pos.entry_time.isoformat(),
                exit_time.isoformat(),
                pos.entry_price,
                exit_price,
                pos.quantity,
                exit_reason,
                round(gross, 2),
                round(charges, 2),
                round(net, 2),
            ),
        )
        self.conn.commit()
        return net


class OrderManager:
    """Unified paper/live MIS order execution wrapper."""

    def __init__(
        self,
        mode: str,
        journal: TradeJournal,
        notifier: TelegramNotifier,
        fyers_client: object | None = None,
        slippage_pct: float = 0.00015,
        logger: logging.Logger | None = None,
        entry_order_type: str = "limit_buffered",
        limit_buffer_pct: float = 0.0005,
    ) -> None:
        self.mode = mode
        self.journal = journal
        self.notifier = notifier
        self.fyers_client = fyers_client
        self.slippage_pct = slippage_pct
        self.logger = logger or logging.getLogger(__name__)
        self.entry_order_type = entry_order_type
        self.limit_buffer_pct = limit_buffer_pct
        self.open_positions: dict[str, LivePosition] = {}

    def _fetch_traded_price(self, order_id: str, fallback: float) -> float:
        """Fetch actual FYERS fill price from orderbook when available."""
        if not order_id or self.fyers_client is None or not hasattr(self.fyers_client, "orderbook"):
            return fallback
        try:
            ob = self.fyers_client.orderbook({"id": order_id})
            for item in ob.get("orderBook", []):
                if str(item.get("id", "")) == order_id:
                    px = float(item.get("tradedPrice", 0) or 0)
                    if px > 0:
                        return px
        except Exception as exc:
            self.logger.debug("Could not fetch tradedPrice for %s: %s", order_id, exc)
        return fallback

    def enter(self, signal: TradeSignal, quantity: int) -> LivePosition | None:
        """Place an MIS entry order (simulated in paper mode, FYERS API in live mode)."""
        if quantity <= 0 or signal.symbol in self.open_positions:
            return None

        order_id = f"PAPER-{signal.symbol}-{int(signal.timestamp.timestamp())}"
        target_order_id = ""
        fill_entry_price = signal.entry_price

        if self.mode == "live":
            if self.fyers_client is None:
                raise RuntimeError("FYERS client is required in live mode.")
            side = 1 if signal.direction == "LONG" else -1
            if self.entry_order_type == "limit_buffered":
                raw_lim = (
                    signal.entry_price * (1.0 + self.limit_buffer_pct)
                    if signal.direction == "LONG"
                    else signal.entry_price * (1.0 - self.limit_buffer_pct)
                )
                order_type = 1
                limit_px = _round_to_tick(raw_lim)
            else:
                order_type = 2
                limit_px = 0.0

            resp = self.fyers_client.place_order(
                data={
                    "symbol": signal.symbol,
                    "qty": quantity,
                    "type": order_type,
                    "side": side,
                    "productType": "INTRADAY",
                    "limitPrice": limit_px,
                    "stopPrice": 0,
                    "validity": "DAY",
                    "disclosedQty": 0,
                    "offlineOrder": False,
                }
            )
            if resp.get("s") != "ok":
                self.logger.error("Order rejected for %s: %s", signal.symbol, resp)
                self.notifier.send(f"Order REJECTED `{signal.symbol}`: {resp}")
                return None
            order_id = str(resp.get("id", order_id))
            fill_entry_price = self._fetch_traded_price(order_id, signal.entry_price)

            if signal.target_price > 0:
                try:
                    t_resp = self.fyers_client.place_order(
                        data={
                            "symbol": signal.symbol,
                            "qty": quantity,
                            "type": 1,  # Resting Limit order for 0% exit slippage
                            "side": -side,
                            "productType": "INTRADAY",
                            "limitPrice": _round_to_tick(signal.target_price),
                            "stopPrice": 0,
                            "validity": "DAY",
                            "disclosedQty": 0,
                            "offlineOrder": False,
                        }
                    )
                    if t_resp.get("s") == "ok":
                        target_order_id = str(t_resp.get("id", ""))
                except Exception as exc:
                    self.logger.warning("Failed to place resting target limit for %s: %s", signal.symbol, exc)

        pos = LivePosition(
            symbol=signal.symbol,
            direction=signal.direction,
            strategy=signal.strategy,
            entry_time=signal.timestamp,
            entry_price=fill_entry_price,
            stop_loss=signal.stop_loss,
            target_price=signal.target_price,
            quantity=quantity,
            order_id=order_id,
            target_order_id=target_order_id,
        )
        self.open_positions[signal.symbol] = pos
        slip_bps = ((fill_entry_price - signal.entry_price) / signal.entry_price * 10_000.0) if signal.entry_price > 0 else 0.0
        self.notifier.send(
            f"[{self.mode.upper()}] ENTER {pos.direction} `{pos.symbol}` x{pos.quantity} "
            f"@ {pos.entry_price:.2f} (slip {slip_bps:+.1f} bps) | SL {pos.stop_loss:.2f} | TGT {pos.target_price:.2f}"
        )
        return pos

    def exit(self, symbol: str, exit_time: datetime, exit_price: float, reason: str) -> float:
        """Close an open MIS position and log net P&L."""
        pos = self.open_positions.pop(symbol, None)
        if pos is None:
            return 0.0

        actual_exit_price = exit_price
        if self.mode == "live" and self.fyers_client is not None:
            is_target_exit = reason in {"TARGET", "GAP_TARGET"}
            if is_target_exit and pos.target_order_id:
                actual_exit_price = self._fetch_traded_price(pos.target_order_id, exit_price)
            else:
                if pos.target_order_id and hasattr(self.fyers_client, "cancel_order"):
                    try:
                        self.fyers_client.cancel_order({"id": pos.target_order_id})
                    except Exception as exc:
                        self.logger.warning("Failed to cancel target order %s: %s", pos.target_order_id, exc)
                exit_side = -1 if pos.direction == "LONG" else 1
                e_resp = self.fyers_client.place_order(
                    data={
                        "symbol": pos.symbol,
                        "qty": pos.quantity,
                        "type": 2,
                        "side": exit_side,
                        "productType": "INTRADAY",
                        "limitPrice": 0,
                        "stopPrice": 0,
                        "validity": "DAY",
                        "disclosedQty": 0,
                        "offlineOrder": False,
                    }
                )
                if isinstance(e_resp, dict) and e_resp.get("s") == "ok":
                    actual_exit_price = self._fetch_traded_price(str(e_resp.get("id", "")), exit_price)

        net_pnl = self.journal.record(
            mode=self.mode,
            pos=pos,
            exit_time=exit_time,
            exit_price=actual_exit_price,
            exit_reason=reason,
            slippage_pct=self.slippage_pct,
        )
        self.notifier.send(
            f"[{self.mode.upper()}] EXIT {pos.direction} `{pos.symbol}` ({reason}) "
            f"@ {actual_exit_price:.2f} | Net P&L: INR {net_pnl:.2f}"
        )
        return net_pnl

    def square_off_all(self, current_time: datetime, latest_prices: dict[str, float], reason: str = "SQUARE_OFF") -> float:
        """Close all open MIS positions at 3:10 PM IST or on kill-switch."""
        total_pnl = 0.0
        for sym in list(self.open_positions.keys()):
            px = latest_prices.get(sym, self.open_positions[sym].entry_price)
            total_pnl += self.exit(sym, current_time, px, reason)
        return total_pnl
