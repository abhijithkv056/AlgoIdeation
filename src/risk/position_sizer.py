"""Position sizing calculator anchored to fixed capital risk per trade."""

from __future__ import annotations

import math


def calculate_position_size(
    total_capital: float,
    entry_price: float,
    stop_loss: float,
    risk_per_trade_pct: float = 0.005,
    max_leverage: float = 5.0,
    available_capital: float | None = None,
    max_open_positions: int | None = None,
    require_full_risk_capital: bool = False,
) -> int:
    """Compute share quantity anchored to `risk_per_trade_pct` of current capital.

    If `require_full_risk_capital` is True (Swing CNC), returns 0 when remaining
    `available_capital * max_leverage` cannot fund the full risk-sized quantity,
    rather than shrinking the position size or capping per-stock capital by slot.
    Returns 0 if stop distance is invalid or free capital is insufficient.
    """
    _ = max_open_positions  # Retained for signature compatibility; live trade count is enforced by the engine.
    margin_capital = total_capital if available_capital is None else max(0.0, available_capital)
    if total_capital <= 0 or margin_capital <= 0 or entry_price <= 0 or risk_per_trade_pct <= 0:
        return 0

    stop_distance = abs(entry_price - stop_loss)
    if stop_distance <= 0:
        return 0

    risk_amount = total_capital * risk_per_trade_pct
    qty_by_risk = math.floor(risk_amount / stop_distance)
    qty_by_margin = math.floor((margin_capital * max_leverage) / entry_price)
    if require_full_risk_capital:
        if qty_by_risk <= 0 or qty_by_margin < qty_by_risk:
            return 0
        return qty_by_risk
    return max(0, min(qty_by_risk, qty_by_margin))
