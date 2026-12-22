"""NSE Equity Intraday (MIS) and Delivery Swing (CNC) statutory charges & slippage model."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ChargeBreakdown:
    """Itemized statutory charges for an intraday or delivery round-trip/leg."""

    brokerage: float
    stt: float
    exchange_txn: float
    sebi_fee: float
    stamp_duty: float
    gst: float
    slippage: float
    dp_charge: float = 0.0
    auto_square_off: float = 0.0

    @property
    def total(self) -> float:
        """Total transaction + slippage cost in INR."""
        return (
            self.brokerage
            + self.stt
            + self.exchange_txn
            + self.sebi_fee
            + self.stamp_duty
            + self.gst
            + self.slippage
            + self.dp_charge
            + self.auto_square_off
        )


def calculate_leg_charges(
    price: float,
    quantity: int,
    side: str,
    slippage_pct: float = 0.0003,
    zero_brokerage: bool = False,
    trade_segment: str = "intraday",
    dp_charge_inr: float = 21.83,
) -> ChargeBreakdown:
    """Calculate NSE charges for a single leg ('BUY' or 'SELL') in MIS ('intraday') or CNC ('swing')."""
    if quantity <= 0 or price <= 0:
        return ChargeBreakdown(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    side_upper = side.upper()
    if side_upper not in {"BUY", "SELL"}:
        raise ValueError(f"side must be 'BUY' or 'SELL', got {side!r}")

    turnover = price * quantity
    is_swing = trade_segment == "swing"

    if is_swing:
        # NSE Equity Delivery (CNC): ₹0 brokerage at FYERS/discount brokers, 0.1% STT both sides, 0.015% stamp on BUY
        brokerage = 0.0
        stt = turnover * 0.001
        stamp_duty = turnover * 0.00015 if side_upper == "BUY" else 0.0
        dp_charge = dp_charge_inr if side_upper == "SELL" else 0.0
    else:
        brokerage = 0.0 if zero_brokerage else min(20.0, turnover * 0.0003)
        stt = turnover * 0.00025 if side_upper == "SELL" else 0.0
        stamp_duty = turnover * 0.00003 if side_upper == "BUY" else 0.0
        dp_charge = 0.0

    exchange_txn = turnover * 0.0000322
    sebi_fee = turnover * 0.000001
    gst = 0.18 * (brokerage + exchange_txn + sebi_fee)
    slippage = turnover * slippage_pct

    return ChargeBreakdown(
        brokerage=brokerage,
        stt=stt,
        exchange_txn=exchange_txn,
        sebi_fee=sebi_fee,
        stamp_duty=stamp_duty,
        gst=gst,
        slippage=slippage,
        dp_charge=dp_charge,
    )


def calculate_round_trip_charges(
    entry_price: float,
    exit_price: float,
    quantity: int,
    direction: str,
    slippage_pct: float = 0.00015,
    is_admin_square_off: bool = False,
    admin_square_off_fee: float = 59.0,
    zero_brokerage: bool = False,
    trade_segment: str = "intraday",
    dp_charge_inr: float = 21.83,
    exit_slippage_pct: float | None = None,
) -> float:
    """Calculate total round-trip charges (entry + exit) for a LONG or SHORT trade."""
    dir_upper = direction.upper()
    if dir_upper == "LONG":
        entry_side, exit_side = "BUY", "SELL"
    elif dir_upper == "SHORT":
        entry_side, exit_side = "SELL", "BUY"
    else:
        raise ValueError(f"direction must be 'LONG' or 'SHORT', got {direction!r}")

    entry_cost = calculate_leg_charges(
        entry_price,
        quantity,
        entry_side,
        slippage_pct,
        zero_brokerage,
        trade_segment=trade_segment,
        dp_charge_inr=dp_charge_inr,
    ).total
    exit_slip = slippage_pct if exit_slippage_pct is None else exit_slippage_pct
    exit_cost = calculate_leg_charges(
        exit_price,
        quantity,
        exit_side,
        exit_slip,
        zero_brokerage,
        trade_segment=trade_segment,
        dp_charge_inr=dp_charge_inr,
    ).total
    penalty = admin_square_off_fee if is_admin_square_off else 0.0
    return entry_cost + exit_cost + penalty
