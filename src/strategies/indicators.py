"""Intraday indicators: daily-reset VWAP, 15-min Opening Range, and candle patterns."""

from __future__ import annotations

from datetime import time

import numpy as np
import pandas as pd


def add_intraday_vwap(df: pd.DataFrame) -> pd.DataFrame:
    """Compute session-anchored VWAP (resets each trading date)."""
    out = df.copy()
    ts = pd.to_datetime(out["timestamp"])
    out["_date"] = ts.dt.date
    typical_price = (out["high"] + out["low"] + out["close"]) / 3.0
    tp_vol = typical_price * out["volume"]
    cum_tp_vol = tp_vol.groupby(out["_date"]).cumsum()
    cum_vol = out["volume"].groupby(out["_date"]).cumsum().replace(0, np.nan)
    out["vwap"] = (cum_tp_vol / cum_vol).fillna(typical_price)
    return out.drop(columns=["_date"])


def add_intraday_atr(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """Compute rolling Average True Range (ATR) across 5-minute bars."""
    out = df.copy()
    prev_close = out["close"].shift(1).fillna(out["open"])
    tr1 = out["high"] - out["low"]
    tr2 = (out["high"] - prev_close).abs()
    tr3 = (out["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    out["atr"] = tr.rolling(window=period, min_periods=1).mean()
    return out


def add_intraday_emas(df: pd.DataFrame, fast: int = 9, slow: int = 20, trend: int = 50) -> pd.DataFrame:
    """Compute fast (9), slow (20), and trend (50) Exponential Moving Averages on close."""
    out = df.copy()
    out["ema_9"] = out["close"].ewm(span=fast, adjust=False).mean()
    out["ema_20"] = out["close"].ewm(span=slow, adjust=False).mean()
    out["ema_50"] = out["close"].ewm(span=trend, adjust=False).mean()
    return out


def attach_nifty_intraday_features(
    prepared: dict[str, pd.DataFrame],
    nifty_symbol: str,
) -> dict[str, pd.DataFrame]:
    """Map Nifty 50 intraday VWAP, 50 EMA, open, prev-close, and day return % onto equity frames."""
    nifty_df = prepared.get(nifty_symbol)
    if nifty_df is None or nifty_df.empty:
        return prepared

    ndf = nifty_df.copy()
    ts_n = pd.to_datetime(ndf["timestamp"])
    dates_n = ndf["_date"] if "_date" in ndf.columns else ts_n.dt.date
    if "ema_50" not in ndf.columns:
        ndf["ema_50"] = ndf["close"].ewm(span=50, adjust=False).mean()
    n_open = ndf.groupby(dates_n)["open"].transform("first")
    prev_c_map = ndf.groupby(dates_n)["close"].last().shift(1)
    n_prev_c = dates_n.map(prev_c_map).fillna(n_open)
    n_day_ret = np.where(n_prev_c > 0, ((ndf["close"] - n_prev_c) / n_prev_c) * 100.0, 0.0)
    n_intraday_ret = np.where(n_open > 0, ((ndf["close"] - n_open) / n_open) * 100.0, 0.0)

    n_lookup = pd.DataFrame(
        {
            "nifty_close": ndf["close"].to_numpy(dtype=float),
            "nifty_vwap": ndf["vwap"].to_numpy(dtype=float) if "vwap" in ndf.columns else ndf["close"].to_numpy(dtype=float),
            "nifty_ema_50": ndf["ema_50"].to_numpy(dtype=float),
            "nifty_day_open": n_open.to_numpy(dtype=float),
            "nifty_prev_close": n_prev_c.to_numpy(dtype=float),
            "nifty_day_ret_pct": n_day_ret,
            "nifty_intraday_ret_pct": n_intraday_ret,
        },
        index=ts_n,
    )
    n_lookup = n_lookup[~n_lookup.index.duplicated(keep="last")]

    for sym, df in list(prepared.items()):
        if sym == nifty_symbol or df.empty:
            continue
        out = df.copy()
        ts_e = pd.to_datetime(out["timestamp"])
        mapped = n_lookup.reindex(ts_e)
        for col in n_lookup.columns:
            out[col] = mapped[col].to_numpy()
        prepared[sym] = out
    return prepared


def add_swing_levels(df: pd.DataFrame, lookback: int = 5) -> pd.DataFrame:
    """Compute rolling swing high/low over the last `lookback` bars."""
    out = df.copy()
    out["swing_low"] = out["low"].rolling(window=lookback, min_periods=1).min()
    out["swing_high"] = out["high"].rolling(window=lookback, min_periods=1).max()
    return out


def add_rsi_and_bollinger(df: pd.DataFrame, rsi_period: int = 14, bb_period: int = 20, bb_std: float = 2.0) -> pd.DataFrame:
    """Compute RSI(14) and Bollinger Bands(20, 2.0) on close."""
    out = df.copy()
    delta = out["close"].diff()
    gain = delta.clip(lower=0.0).rolling(window=rsi_period, min_periods=1).mean()
    loss = (-delta.clip(upper=0.0)).rolling(window=rsi_period, min_periods=1).mean()
    rs = gain / loss.replace(0.0, np.nan)
    out["rsi_14"] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

    mid = out["close"].rolling(window=bb_period, min_periods=1).mean()
    std = out["close"].rolling(window=bb_period, min_periods=1).std().fillna(0.0)
    out["bb_mid"] = mid
    out["bb_upper"] = mid + bb_std * std
    out["bb_lower"] = mid - bb_std * std
    return out


def add_adx_and_supertrend(
    df: pd.DataFrame,
    adx_period: int = 14,
    st_period: int = 10,
    st_mult: float = 3.0,
) -> pd.DataFrame:
    """Compute ADX(14) and Supertrend(10, 3) direction (+1 bullish, -1 bearish) & band."""
    out = df.copy()
    high = out["high"].astype(float)
    low = out["low"].astype(float)
    close = out["close"].astype(float)
    prev_close = close.shift(1).fillna(out["open"].astype(float))

    tr = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    up_move = high.diff().fillna(0.0)
    down_move = (-low.diff()).fillna(0.0)
    plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)

    atr_adx = tr.ewm(alpha=1.0 / adx_period, adjust=False).mean().replace(0.0, np.nan)
    plus_di = 100.0 * plus_dm.ewm(alpha=1.0 / adx_period, adjust=False).mean() / atr_adx
    minus_di = 100.0 * minus_dm.ewm(alpha=1.0 / adx_period, adjust=False).mean() / atr_adx
    dx = (100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)).fillna(0.0)
    out["adx_14"] = dx.ewm(alpha=1.0 / adx_period, adjust=False).mean().fillna(0.0)

    # Supertrend
    st_atr = tr.rolling(window=st_period, min_periods=1).mean().to_numpy()
    hl2 = ((high + low) / 2.0).to_numpy()
    c_arr = close.to_numpy()
    n = len(out)
    final_upper = hl2 + st_mult * st_atr
    final_lower = hl2 - st_mult * st_atr
    st_dir = np.ones(n, dtype=int)
    st_line = np.zeros(n, dtype=float)

    for i in range(1, n):
        if final_upper[i] < final_upper[i - 1] or c_arr[i - 1] > final_upper[i - 1]:
            pass
        else:
            final_upper[i] = final_upper[i - 1]

        if final_lower[i] > final_lower[i - 1] or c_arr[i - 1] < final_lower[i - 1]:
            pass
        else:
            final_lower[i] = final_lower[i - 1]

        if st_dir[i - 1] == 1:
            st_dir[i] = -1 if c_arr[i] < final_lower[i] else 1
        else:
            st_dir[i] = 1 if c_arr[i] > final_upper[i] else -1

        st_line[i] = final_lower[i] if st_dir[i] == 1 else final_upper[i]

    out["supertrend_dir"] = st_dir
    out["supertrend_line"] = st_line
    return out


def compute_opening_range(day_df: pd.DataFrame, orb_end: time = time(9, 30)) -> tuple[float, float, float] | None:
    """Return (ORH, ORL, OR_mid) from bars strictly before `orb_end` (09:15-09:29)."""
    ts = pd.to_datetime(day_df["timestamp"])
    orb_bars = day_df[ts.dt.time < orb_end]
    if orb_bars.empty:
        return None
    orh = float(orb_bars["high"].max())
    orl = float(orb_bars["low"].min())
    return orh, orl, (orh + orl) / 2.0


def is_bullish_confirmation(bar: pd.Series, prev_bar: pd.Series) -> bool:
    """Detect hammer, bullish engulfing, or strong bullish close."""
    body = bar["close"] - bar["open"]
    rng = bar["high"] - bar["low"]
    if rng <= 0:
        return False
    lower_wick = min(bar["open"], bar["close"]) - bar["low"]
    is_hammer = (lower_wick >= 0.5 * rng) and (bar["close"] >= bar["open"])
    is_engulfing = (
        prev_bar["close"] < prev_bar["open"]
        and bar["close"] > bar["open"]
        and bar["close"] >= prev_bar["open"]
        and bar["open"] <= prev_bar["close"]
    )
    is_strong_bull = body > 0 and (body / rng) >= 0.6
    return bool(is_hammer or is_engulfing or is_strong_bull)


def is_bearish_confirmation(bar: pd.Series, prev_bar: pd.Series) -> bool:
    """Detect shooting star, bearish engulfing, or strong bearish close."""
    body = bar["open"] - bar["close"]
    rng = bar["high"] - bar["low"]
    if rng <= 0:
        return False
    upper_wick = bar["high"] - max(bar["open"], bar["close"])
    is_shooting_star = (upper_wick >= 0.5 * rng) and (bar["close"] <= bar["open"])
    is_engulfing = (
        prev_bar["close"] > prev_bar["open"]
        and bar["close"] < bar["open"]
        and bar["close"] <= prev_bar["open"]
        and bar["open"] >= prev_bar["close"]
    )
    is_strong_bear = body > 0 and (body / rng) >= 0.6
    return bool(is_shooting_star or is_engulfing or is_strong_bear)


def add_daily_swing_indicators(
    df: pd.DataFrame,
    nifty_daily_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Compute Daily (1D) indicators for NSE swing screening, entries, and exits."""
    if df.empty:
        return df.copy()

    out = df.copy()
    ts = pd.to_datetime(out["timestamp"])
    out["_date"] = ts.dt.date
    out = out.sort_values("_date").reset_index(drop=True)

    close = out["close"].astype(float)
    high = out["high"].astype(float)
    low = out["low"].astype(float)
    vol = out["volume"].astype(float)

    # Moving averages (Minervini Stage-2 + Connors 5-SMA + 20/50 EMA)
    out["sma_5"] = close.rolling(5, min_periods=1).mean()
    out["sma_20"] = close.rolling(20, min_periods=1).mean()
    out["sma_50"] = close.rolling(50, min_periods=1).mean()
    out["sma_150"] = close.rolling(150, min_periods=1).mean()
    out["sma_200"] = close.rolling(200, min_periods=1).mean()
    out["sma_200_slope_20d"] = out["sma_200"] - out["sma_200"].shift(20)
    out["ema_20"] = close.ewm(span=20, adjust=False).mean()
    out["ema_50"] = close.ewm(span=50, adjust=False).mean()
    out["ema_200"] = close.ewm(span=200, adjust=False).mean()
    out["ema_200_slope_20d"] = out["ema_200"] - out["ema_200"].shift(20)
    above_200 = close > out["ema_200"]
    out["above_ema200_days"] = above_200.astype(int).groupby((~above_200).cumsum()).cumsum()

    # ATR(14), RSI(2), RSI(14), ADX(14), Supertrend(10, 3)
    out = add_intraday_atr(out, period=14)
    out["atr_pct"] = ((out["atr"] / close.replace(0.0, np.nan)) * 100.0).fillna(0.0)
    delta = close.diff()
    for p in (2, 14):
        gain = delta.clip(lower=0.0).rolling(window=p, min_periods=1).mean()
        loss = (-delta.clip(upper=0.0)).rolling(window=p, min_periods=1).mean()
        rs = gain / loss.replace(0.0, np.nan)
        out[f"rsi_{p}"] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)
    out = add_adx_and_supertrend(out, adx_period=14, st_period=10, st_mult=3.0)

    # Swing levels, Donchian channels & 52W High (~252 trading days)
    out["swing_low"] = low.rolling(10, min_periods=1).min()
    out["swing_high"] = high.rolling(10, min_periods=1).max()
    out["donchian_high_20"] = high.shift(1).rolling(20, min_periods=1).max()
    out["donchian_low_10"] = low.shift(1).rolling(10, min_periods=1).min()
    out["high_52w"] = high.rolling(252, min_periods=20).max()
    out["low_52w"] = low.rolling(252, min_periods=20).min()

    # Volume & 20-day Relative Volume
    out["vol_sma_20"] = vol.shift(1).rolling(20, min_periods=5).mean().replace(0.0, np.nan)
    out["rvol_20d"] = (vol / out["vol_sma_20"]).fillna(1.0)

    # Institutional OBV accumulation (OBV > 10D SMA of OBV) & Higher-Low structure (10D > prev 10D)
    obv_signed = np.where(delta > 0, vol, np.where(delta < 0, -vol, 0.0))
    obv_series = pd.Series(obv_signed, index=out.index).cumsum()
    out["obv_gt_10"] = (obv_series > obv_series.rolling(10, min_periods=1).mean()).fillna(True)
    lo10 = low.shift(1).rolling(10, min_periods=1).min()
    lo10_prev = low.shift(11).rolling(10, min_periods=1).min()
    out["higher_low_10v20"] = (lo10 > lo10_prev) | lo10_prev.isna()

    # 63-day Relative Strength excess return vs Nifty 50 (if available)
    stock_ret_63 = close.pct_change(63).fillna(0.0)
    if nifty_daily_df is not None and not nifty_daily_df.empty:
        nf = nifty_daily_df.copy()
        nf["_date"] = pd.to_datetime(nf["timestamp"]).dt.date
        nf_ret = nf.set_index("_date")["close"].astype(float).pct_change(63)
        mapped_nf = out["_date"].map(nf_ret).fillna(0.0)
        out["rs_nifty_63d"] = (stock_ret_63 - mapped_nf) * 100.0
    else:
        out["rs_nifty_63d"] = stock_ret_63 * 100.0

    return out
