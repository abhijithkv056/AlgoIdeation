"""Synthetic 5-minute NSE intraday OHLCV generator for offline local testing."""

from __future__ import annotations

from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

from common.time_utils import IST
from data.cache import ParquetCandleCache
from data.universe import DEFAULT_LIQUID_SYMBOLS, NIFTY50_INDEX_SYMBOL


def generate_synthetic_intraday(
    symbols: list[str] | None = None,
    num_days: int = 30,
    start_date: date | None = None,
    seed: int = 42,
    cache: ParquetCandleCache | None = None,
) -> dict[str, pd.DataFrame]:
    """Generate realistic 5-min NSE session (09:15-15:25 IST) candles with opening volume spikes."""
    rng = np.random.default_rng(seed)
    target_symbols = list(symbols or DEFAULT_LIQUID_SYMBOLS)
    if NIFTY50_INDEX_SYMBOL not in target_symbols:
        target_symbols.append(NIFTY50_INDEX_SYMBOL)

    start = start_date or date(2026, 1, 5)
    trading_days: list[date] = []
    cur = start
    while len(trading_days) < num_days:
        if cur.weekday() < 5:
            trading_days.append(cur)
        cur += timedelta(days=1)

    result: dict[str, pd.DataFrame] = {}
    bars_per_day = 75  # 09:15 to 15:25 in 5-min bars

    for sym in target_symbols:
        base_price = 22500.0 if sym == NIFTY50_INDEX_SYMBOL else float(rng.uniform(350, 3500))
        rows: list[dict[str, object]] = []
        price = base_price

        for day_idx, d in enumerate(trading_days):
            # Occasional 1-3% opening gap + intraday trend regime
            gap_pct = float(rng.choice([-0.02, -0.012, 0.0, 0.0, 0.012, 0.02]))
            price = price * (1.0 + gap_pct)
            day_drift = float(rng.normal(0.0, 0.0005))
            vol_mult = 2.2 if abs(gap_pct) >= 0.01 else 1.0

            bar_time = datetime(d.year, d.month, d.day, 9, 15, tzinfo=IST)
            for bar_idx in range(bars_per_day):
                step_ret = day_drift + float(rng.normal(0.0, 0.0022))
                open_p = price
                close_p = max(10.0, open_p * (1.0 + step_ret))
                wick_up = abs(float(rng.normal(0.0, 0.0012))) * open_p
                wick_dn = abs(float(rng.normal(0.0, 0.0012))) * open_p
                high_p = max(open_p, close_p) + wick_up
                low_p = max(5.0, min(open_p, close_p) - wick_dn)

                # U-shaped intraday volume profile (high at open and close)
                u_shape = 2.8 if bar_idx < 3 else (1.8 if bar_idx > 68 else 1.0)
                volume = int(rng.integers(15_000, 50_000) * u_shape * vol_mult)

                rows.append(
                    {
                        "timestamp": bar_time,
                        "open": round(open_p, 2),
                        "high": round(high_p, 2),
                        "low": round(low_p, 2),
                        "close": round(close_p, 2),
                        "volume": volume,
                    }
                )
                price = close_p
                bar_time += timedelta(minutes=5)

        df = pd.DataFrame(rows)
        result[sym] = df
        if cache is not None:
            cache.save(sym, "5m", df)

    return result
