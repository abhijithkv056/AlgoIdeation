"""Daily capital protection guardrails and kill-switch state."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, time

from common.time_utils import ENTRY_CUTOFF, HARD_SQUARE_OFF, ORB_END, to_ist


@dataclass
class DailyRiskManager:
    """Tracks daily P&L, trade count, and optional streaks to enforce hard limits."""

    total_capital: float
    max_daily_loss_pct: float = 0.02
    max_trades_per_day: int = 10
    max_consecutive_losses_enabled: bool = False
    max_consecutive_losses: int = 2
    entry_cutoff_enabled: bool = False
    entry_cutoff: time = ENTRY_CUTOFF

    realized_pnl: float = 0.0
    unrealized_pnl: float = 0.0
    trades_taken: int = 0
    consecutive_losses: int = 0
    kill_switch_triggered: bool = False
    kill_reason: str = ""

    def reset_day(self, new_capital: float | None = None) -> None:
        """Reset all daily counters for a fresh trading session."""
        if new_capital is not None:
            self.total_capital = new_capital
        self.realized_pnl = 0.0
        self.unrealized_pnl = 0.0
        self.trades_taken = 0
        self.consecutive_losses = 0
        self.kill_switch_triggered = False
        self.kill_reason = ""

    @property
    def max_daily_loss_inr(self) -> float:
        """Maximum allowed daily loss in INR (positive magnitude)."""
        return self.total_capital * self.max_daily_loss_pct

    @property
    def net_daily_pnl(self) -> float:
        """Combined realized and unrealized daily P&L."""
        return self.realized_pnl + self.unrealized_pnl

    def update_unrealized(self, unrealized_pnl: float) -> bool:
        """Update unrealized P&L and check if the 2% daily loss kill-switch is breached."""
        self.unrealized_pnl = unrealized_pnl
        if self.net_daily_pnl <= -self.max_daily_loss_inr:
            self.kill_switch_triggered = True
            self.kill_reason = (
                f"Daily loss limit breached ({self.net_daily_pnl:.2f} <= -{self.max_daily_loss_inr:.2f})"
            )
        return self.kill_switch_triggered

    def record_closed_trade(self, net_pnl: float) -> None:
        """Record a completed trade's net P&L (after charges) and update loss streaks."""
        self.realized_pnl += net_pnl
        self.unrealized_pnl = 0.0
        if net_pnl < 0:
            self.consecutive_losses += 1
        else:
            self.consecutive_losses = 0

        if self.realized_pnl <= -self.max_daily_loss_inr:
            self.kill_switch_triggered = True
            self.kill_reason = (
                f"Daily loss limit breached ({self.realized_pnl:.2f} <= -{self.max_daily_loss_inr:.2f})"
            )
        elif self.max_consecutive_losses_enabled and self.consecutive_losses >= self.max_consecutive_losses:
            self.kill_switch_triggered = True
            self.kill_reason = f"Consecutive loss limit reached ({self.consecutive_losses})"

    def can_open_trade(self, current_time: datetime) -> tuple[bool, str]:
        """Return (allowed, reason) indicating whether a new entry is permitted."""
        if self.kill_switch_triggered:
            return False, self.kill_reason
        if self.trades_taken >= self.max_trades_per_day:
            return False, f"Max daily trades reached ({self.trades_taken}/{self.max_trades_per_day})"
        t = to_ist(current_time).time()
        upper_bound = self.entry_cutoff if self.entry_cutoff_enabled else time(15, 0)
        if not (ORB_END <= t < HARD_SQUARE_OFF and t <= upper_bound):
            return False, f"Outside entry window (09:30 - {upper_bound.strftime('%H:%M')} IST)"
        return True, "OK"

    def register_entry(self) -> None:
        """Increment daily trade counter when a new position is opened."""
        self.trades_taken += 1
