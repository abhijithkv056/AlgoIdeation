"""Performance metrics and summary reporting for backtest runs."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import pandas as pd


@dataclass(frozen=True)
class BacktestSummary:
    """Aggregate backtest statistics after NSE MIS charges and slippage."""

    initial_capital: float
    final_capital: float
    total_trades: int
    trading_days: int
    avg_trades_per_day: float
    win_rate_pct: float
    profit_factor: float
    gross_pnl: float
    total_charges: float
    net_pnl: float
    max_drawdown_pct: float
    annualized_return_pct: float = 0.0
    xirr_pct: float = 0.0


def _compute_xirr_pct(cashflows: list[tuple[float, float]], fallback_pct: float) -> float:
    """Solve annualized XIRR (%) via bisection over time-in-years cashflows."""
    if len(cashflows) < 2:
        return round(fallback_pct, 2)

    def npv(rate: float) -> float:
        base = 1.0 + rate
        if base <= 0:
            return float("inf")
        return sum(cf / (base ** t) for t, cf in cashflows)

    lo, hi = -0.99, 99.0
    f_lo, f_hi = npv(lo), npv(hi)
    if f_lo * f_hi > 0:
        return round(fallback_pct, 2)

    for _ in range(60):
        mid = 0.5 * (lo + hi)
        f_mid = npv(mid)
        if abs(f_mid) < 1e-6:
            lo = hi = mid
            break
        if f_lo * f_mid <= 0:
            hi, f_hi = mid, f_mid
        else:
            lo, f_lo = mid, f_mid
    return round(max(-100.0, min(9999.0, 0.5 * (lo + hi) * 100.0)), 2)


def compute_backtest_summary(
    trades_df: pd.DataFrame,
    initial_capital: float,
    trading_days: int,
    start_date: date | None = None,
    end_date: date | None = None,
) -> BacktestSummary:
    """Compute portfolio metrics from a completed trades DataFrame."""
    if trades_df.empty:
        return BacktestSummary(
            initial_capital=initial_capital,
            final_capital=initial_capital,
            total_trades=0,
            trading_days=trading_days,
            avg_trades_per_day=0.0,
            win_rate_pct=0.0,
            profit_factor=0.0,
            gross_pnl=0.0,
            total_charges=0.0,
            net_pnl=0.0,
            max_drawdown_pct=0.0,
        )

    total_trades = len(trades_df)
    wins = trades_df[trades_df["net_pnl"] > 0]
    losses = trades_df[trades_df["net_pnl"] <= 0]
    win_rate = (len(wins) / total_trades) * 100.0

    gross_profit = float(wins["net_pnl"].sum())
    gross_loss = abs(float(losses["net_pnl"].sum()))
    profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else float("inf")

    gross_pnl = float(trades_df["gross_pnl"].sum())
    total_charges = float(trades_df["charges"].sum())
    net_pnl = float(trades_df["net_pnl"].sum())
    final_capital = initial_capital + net_pnl

    equity_curve = initial_capital + trades_df["net_pnl"].cumsum()
    peak = equity_curve.cummax().clip(lower=initial_capital)
    drawdown_pct = ((peak - equity_curve) / peak) * 100.0
    max_dd = float(drawdown_pct.max()) if not drawdown_pct.empty else 0.0

    avg_trades = total_trades / trading_days if trading_days > 0 else 0.0

    def _naive_ts(val: object) -> pd.Timestamp:
        ts = pd.to_datetime(val)
        if not isinstance(ts, pd.Series) and pd.notna(ts) and getattr(ts, "tzinfo", None) is not None:
            return ts.tz_localize(None)
        return ts

    # Annualized return (CAGR) over backtest calendar span
    s_dt = _naive_ts(start_date) if start_date is not None else _naive_ts(
        pd.to_datetime(trades_df["entry_time"]).min() if "entry_time" in trades_df.columns else pd.to_datetime(trades_df["date"]).min()
    )
    e_dt = _naive_ts(end_date) if end_date is not None else _naive_ts(
        pd.to_datetime(trades_df["exit_time"]).max() if "exit_time" in trades_df.columns else pd.to_datetime(trades_df["date"]).max()
    )
    if getattr(s_dt, "tzinfo", None) is not None:
        s_dt = s_dt.tz_localize(None)
    if getattr(e_dt, "tzinfo", None) is not None:
        e_dt = e_dt.tz_localize(None)
    cal_days = float((e_dt - s_dt).total_seconds() / 86400.0) if pd.notna(s_dt) and pd.notna(e_dt) else 0.0
    if cal_days <= 0:
        cal_days = max(1.0, trading_days * (365.25 / 252.0))
    years = max(cal_days / 365.25, 1.0 / 365.25)
    ratio = (final_capital / initial_capital) if initial_capital > 0 else 1.0
    if ratio > 0:
        cagr_pct = max(-100.0, min(9999.0, ((ratio ** (1.0 / years)) - 1.0) * 100.0))
    else:
        cagr_pct = -100.0

    # Cashflow-weighted XIRR across trade entries and exits
    cashflows: list[tuple[float, float]] = []
    if {"entry_price", "quantity", "net_pnl"}.issubset(trades_df.columns):
        t0 = s_dt if pd.notna(s_dt) else _naive_ts(trades_df["date"]).min()
        if getattr(t0, "tzinfo", None) is not None:
            t0 = t0.tz_localize(None)
        for _, row in trades_df.iterrows():
            notional = float(row["entry_price"]) * float(row["quantity"])
            if notional <= 0:
                continue
            en_dt = _naive_ts(row["entry_time"] if "entry_time" in row else row["date"])
            ex_dt = _naive_ts(row["exit_time"] if "exit_time" in row else row["date"])
            t_en = max(0.0, float((en_dt - t0).total_seconds()) / (365.25 * 86400.0))
            t_ex = max(t_en + (1.0 / (365.25 * 24.0)), float((ex_dt - t0).total_seconds()) / (365.25 * 86400.0))
            cashflows.append((t_en, -notional))
            cashflows.append((t_ex, notional + float(row["net_pnl"])))
    xirr_pct = _compute_xirr_pct(cashflows, cagr_pct)

    return BacktestSummary(
        initial_capital=initial_capital,
        final_capital=round(final_capital, 2),
        total_trades=total_trades,
        trading_days=trading_days,
        avg_trades_per_day=round(avg_trades, 2),
        win_rate_pct=round(win_rate, 2),
        profit_factor=round(profit_factor, 2) if profit_factor != float("inf") else float("inf"),
        gross_pnl=round(gross_pnl, 2),
        total_charges=round(total_charges, 2),
        net_pnl=round(net_pnl, 2),
        max_drawdown_pct=round(max_dd, 2),
        annualized_return_pct=round(cagr_pct, 2),
        xirr_pct=xirr_pct,
    )
