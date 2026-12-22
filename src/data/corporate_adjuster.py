"""Corporate action (split/bonus) continuity adjustment for unadjusted NSE Bhavcopy OHLCV data."""

from __future__ import annotations

import pandas as pd


def adjust_unadjusted_splits(
    df: pd.DataFrame,
    split_ratio_threshold: float = 1.80,
    reverse_split_threshold: float = 4.0,
) -> pd.DataFrame:
    """Backward-adjust OHLCV across sudden overnight split/bonus price discontinuities."""
    if df.empty or len(df) < 2:
        return df.copy()

    out = df.sort_values("timestamp").reset_index(drop=True).copy()
    opens = out["open"].astype(float).tolist()
    highs = out["high"].astype(float).tolist()
    lows = out["low"].astype(float).tolist()
    closes = out["close"].astype(float).tolist()
    vols = out["volume"].astype(float).tolist()

    cum_price_mult = 1.0
    for i in range(len(out) - 1, 0, -1):
        prev_c = closes[i - 1]
        curr_o = opens[i]
        # Apply cumulative adjustment from future dates only to compare unadjusted vs already-adjusted?
        # Compare adjacent raw bars i-1 and i BEFORE modifying i-1:
        if prev_c <= 0 or curr_o <= 0:
            continue
        down_ratio = prev_c / curr_o
        up_ratio = curr_o / prev_c
        step_factor = 1.0
        if down_ratio >= split_ratio_threshold:
            step_factor = curr_o / prev_c  # < 1.0 (scales older pre-split prices down)
        elif up_ratio >= reverse_split_threshold:
            step_factor = curr_o / prev_c  # > 1.0 (scales older pre-consolidation prices up)

        if step_factor != 1.0:
            for j in range(0, i):
                opens[j] *= step_factor
                highs[j] *= step_factor
                lows[j] *= step_factor
                closes[j] *= step_factor
                if step_factor > 0:
                    vols[j] /= step_factor
            cum_price_mult *= step_factor

    out["open"] = [round(x, 2) for x in opens]
    out["high"] = [round(x, 2) for x in highs]
    out["low"] = [round(x, 2) for x in lows]
    out["close"] = [round(x, 2) for x in closes]
    out["volume"] = [int(round(max(0.0, v))) for v in vols]
    return out
