"""Plug-and-play Initial Stop-Loss and Trailing Stop-Loss strategies."""

from __future__ import annotations

from typing import Any

import pandas as pd

from strategies.indicators import compute_opening_range

INITIAL_SL_METHODS: list[dict[str, Any]] = [
    {
        "id": "strategy_default",
        "name": "Strategy Default (Structural / Native)",
        "description": "Uses the execution strategy's native structural SL (OR Midpoint/Wick for Intraday, Swing/EMA for Swing).",
        "modes": ["intraday", "swing"],
    },
    {
        "id": "orb_opposite",
        "name": "Opening Range Opposite (ORL / ORH)",
        "description": "Widest ORB structural SL placed at the opposite boundary of the 15-min opening range.",
        "modes": ["intraday"],
    },
    {
        "id": "ema_20",
        "name": "20 EMA + ATR Buffer",
        "description": "Places SL beyond 20 EMA ± 0.15×ATR (classic trend pullback stop).",
        "modes": ["intraday", "swing"],
    },
    {
        "id": "ema_9",
        "name": "9 EMA + ATR Buffer",
        "description": "Tighter momentum SL placed beyond 9 EMA ± 0.1×ATR.",
        "modes": ["intraday"],
    },
    {
        "id": "ema_50",
        "name": "50 EMA + ATR Buffer",
        "description": "Trend SL placed below 50 EMA - 0.25×ATR (intraday base support or daily swing trend).",
        "modes": ["intraday", "swing"],
    },
    {
        "id": "swing_atr",
        "name": "Swing Structure + ATR Buffer",
        "description": "Anchors SL beyond recent Swing Low/High ± 0.3×ATR to avoid stop hunts.",
        "modes": ["intraday", "swing"],
    },
    {
        "id": "atr_multiple",
        "name": "Pure ATR Volatility Stop",
        "description": "Entry ± (ATR Mult × ATR); adapts stop width to each stock's volatility.",
        "modes": ["intraday", "swing"],
    },
    {
        "id": "pct_stop",
        "name": "Fixed % Swing Stop (5%)",
        "description": "Places CNC delivery stop at fixed 5% below entry price.",
        "modes": ["swing"],
    },
    {
        "id": "vwap_atr",
        "name": "VWAP + ATR Buffer",
        "description": "Places SL beyond session VWAP ± 0.25×ATR.",
        "modes": ["intraday"],
    },
    {
        "id": "day_low",
        "name": "Day Low / High",
        "description": "Places SL at the intraday Day Low (Long) or Day High (Short) formed up to entry.",
        "modes": ["intraday"],
    },
    {
        "id": "ema_50_close",
        "name": "Close Below 50 EMA (Daily)",
        "description": "Squares off at bar close if price closes below Daily 50 EMA (ignores intraday wicks; uses Daily 50 EMA for sizing).",
        "modes": ["swing", "intraday"],
    },
    {
        "id": "fixed_pct",
        "name": "Fixed % Stop-Loss",
        "description": "Places SL at a configurable fixed % drawdown below entry (Long) or above entry (Short).",
        "modes": ["swing", "intraday"],
    },
    {
        "id": "no_sl",
        "name": "No Stop-Loss",
        "description": "Disables stop-loss exits; trades exit only on strategy exit signals, target, or time stop.",
        "modes": ["swing", "intraday"],
    },
]

TRAIL_SL_MODES: list[dict[str, Any]] = [
    {"id": "vwap", "name": "VWAP Trail", "modes": ["intraday"]},
    {"id": "ema_20", "name": "20 EMA Trail", "modes": ["intraday", "swing"]},
    {"id": "ema_9", "name": "9 EMA Trail", "modes": ["intraday"]},
    {"id": "ema_50", "name": "50 EMA Trail", "modes": ["intraday", "swing"]},
    {"id": "supertrend", "name": "Supertrend(10,3) Trail", "modes": ["intraday", "swing"]},
    {"id": "chandelier_atr", "name": "Chandelier Exit (ATR)", "modes": ["intraday", "swing"]},
    {"id": "profit_lock", "name": "Profit-Lock Trail (+0.25R)", "modes": ["swing", "intraday"]},
    {"id": "swing_trail", "name": "Swing High/Low Trail", "modes": ["intraday", "swing"]},
]


def resolve_initial_stop_loss(
    sl_method: str,
    day_df: pd.DataFrame,
    bar_idx: int,
    entry_price: float,
    direction: str,
    strategy_default_sl: float,
    atr_mult: float = 2.0,
    fixed_sl_pct: float = 4.0,
) -> float:
    """Compute initial SL using the selected stop-loss method, falling back safely if invalid."""
    if sl_method in {"strategy_default", "no_sl"} or bar_idx >= len(day_df):
        return strategy_default_sl

    bar = day_df.iloc[bar_idx]
    atr = float(bar["atr"]) if "atr" in day_df.columns else max(0.05, float(bar["high"] - bar["low"]))
    sl = strategy_default_sl

    if sl_method == "orb_opposite":
        orb = compute_opening_range(day_df)
        if orb is not None:
            orh, orl, _ = orb
            sl = orl if direction == "LONG" else orh
    elif sl_method == "ema_20" and "ema_20" in day_df.columns:
        ema = float(bar["ema_20"])
        sl = (ema - 0.15 * atr) if direction == "LONG" else (ema + 0.15 * atr)
    elif sl_method == "ema_9" and "ema_9" in day_df.columns:
        ema = float(bar["ema_9"])
        sl = (ema - 0.10 * atr) if direction == "LONG" else (ema + 0.10 * atr)
    elif sl_method == "ema_50" and "ema_50" in day_df.columns:
        ema = float(bar["ema_50"])
        sl = (ema - 0.25 * atr) if direction == "LONG" else (ema + 0.25 * atr)
    elif sl_method == "pct_stop":
        sl = entry_price * (1.0 - 0.05) if direction == "LONG" else entry_price * (1.0 + 0.05)
    elif sl_method == "fixed_pct":
        pct = max(0.001, float(fixed_sl_pct) / 100.0)
        sl = entry_price * (1.0 - pct) if direction == "LONG" else entry_price * (1.0 + pct)
    elif sl_method == "swing_atr" and "swing_low" in day_df.columns:
        if direction == "LONG":
            sl = float(bar["swing_low"]) - 0.30 * atr
        else:
            sl = float(bar["swing_high"]) + 0.30 * atr
    elif sl_method == "atr_multiple":
        dist = max(0.05, atr * atr_mult)
        sl = (entry_price - dist) if direction == "LONG" else (entry_price + dist)
    elif sl_method == "vwap_atr" and "vwap" in day_df.columns:
        vwap = float(bar["vwap"])
        sl = (vwap - 0.25 * atr) if direction == "LONG" else (vwap + 0.25 * atr)
    elif sl_method == "ema_50_close":
        col = "daily_ema_50" if "daily_ema_50" in day_df.columns else "ema_50"
        if col in day_df.columns and pd.notna(bar[col]):
            sl = float(bar[col])
    elif sl_method == "day_low":
        if direction == "LONG":
            sl = float(day_df["low"].iloc[: bar_idx + 1].min())
        else:
            sl = float(day_df["high"].iloc[: bar_idx + 1].max())

    # Guard: ensure SL is on the protective side of entry; otherwise fall back to strategy default
    if direction == "LONG" and sl >= entry_price:
        return strategy_default_sl
    if direction == "SHORT" and sl <= entry_price:
        return strategy_default_sl
    return round(sl, 2)


def compute_trailed_stop_loss(
    trail_mode: str,
    current_sl: float,
    entry_price: float,
    initial_sl: float,
    direction: str,
    bar: pd.Series,
    best_extreme: float,
    breakeven_r: float = 1.5,
    trail_start_r: float = 2.0,
    chandelier_atr_mult: float = 2.5,
    profit_lock_r: float = 0.25,
) -> float:
    """Return updated (monotonically tightened) stop-loss according to `trail_mode`."""
    init_risk = abs(entry_price - initial_sl)
    if init_risk <= 0:
        return current_sl

    bar_high = float(bar["high"])
    bar_low = float(bar["low"])
    bar_close = float(bar["close"])
    atr = float(bar.get("atr", max(0.05, bar_high - bar_low)))

    effective_high = max(bar_high, best_extreme) if direction == "LONG" else bar_high
    effective_low = min(bar_low, best_extreme) if direction == "SHORT" else bar_low
    r_mult = (
        ((effective_high - entry_price) / init_risk)
        if direction == "LONG"
        else ((entry_price - effective_low) / init_risk)
    )

    new_sl = current_sl
    if r_mult >= breakeven_r:
        if trail_mode == "profit_lock":
            lock_lvl = (
                entry_price + profit_lock_r * init_risk
                if direction == "LONG"
                else entry_price - profit_lock_r * init_risk
            )
            if direction == "LONG":
                if lock_lvl < bar_close:
                    new_sl = max(new_sl, lock_lvl)
                elif entry_price < bar_close:
                    new_sl = max(new_sl, entry_price)
            else:
                if lock_lvl > bar_close:
                    new_sl = min(new_sl, lock_lvl)
                elif entry_price > bar_close:
                    new_sl = min(new_sl, entry_price)
            return round(new_sl, 2)
        new_sl = max(new_sl, entry_price) if direction == "LONG" else min(new_sl, entry_price)

    if r_mult < trail_start_r:
        return round(new_sl, 2)

    candidate: float | None = None
    if trail_mode == "vwap" and "vwap" in bar:
        candidate = float(bar["vwap"])
    elif trail_mode == "ema_20" and "ema_20" in bar:
        candidate = float(bar["ema_20"])
    elif trail_mode == "ema_9" and "ema_9" in bar:
        candidate = float(bar["ema_9"])
    elif trail_mode == "ema_50" and "ema_50" in bar:
        candidate = float(bar["ema_50"])
    elif trail_mode == "supertrend" and "supertrend_line" in bar:
        candidate = float(bar["supertrend_line"])
    elif trail_mode == "chandelier_atr":
        candidate = (
            best_extreme - chandelier_atr_mult * atr
            if direction == "LONG"
            else best_extreme + chandelier_atr_mult * atr
        )
    elif trail_mode == "swing_trail":
        candidate = float(bar.get("swing_low", bar_low)) if direction == "LONG" else float(bar.get("swing_high", bar_high))

    if candidate is not None:
        if direction == "LONG" and candidate < bar_close:
            new_sl = max(new_sl, candidate)
        elif direction == "SHORT" and candidate > bar_close:
            new_sl = min(new_sl, candidate)

    return round(new_sl, 2)
