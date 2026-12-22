"""Point-in-Time (PIT) semi-annual NSE universe reconstitution to prevent index migration & survivorship bias."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Iterable

import pandas as pd

from data.cache import ParquetCandleCache
from data.universe import NIFTY50_INDEX_SYMBOL, is_index_symbol

PIT_RANK_RANGES: dict[str, tuple[int, int]] = {
    "nifty50": (1, 50),
    "nifty100": (1, 100),
    "nifty250": (1, 250),
    "midcap150": (101, 250),
    "smallcap250": (251, 500),
    "microcap250": (501, 750),
    "all": (1, 750),
}


def _rebalance_dates(start_d: date, end_d: date) -> list[date]:
    """Generate semi-annual NSE rebalance dates (Mar 31 & Sep 30) spanning [start_d, end_d]."""
    dates: list[date] = [start_d]
    for yr in range(start_d.year, end_d.year + 1):
        for m, d in ((3, 31), (9, 30)):
            rd = date(yr, m, d)
            if start_d < rd <= end_d:
                dates.append(rd)
    return sorted(set(dates))


def build_pit_snapshots(
    candles_by_symbol: dict[str, pd.DataFrame],
    min_history_bars: int = 60,
    lookback_window: int = 126,
) -> pd.DataFrame:
    """Rank active equities on each semi-annual rebalance date by trailing median daily turnover."""
    series_map: dict[str, tuple[pd.Series, pd.Series]] = {}
    all_dates: list[date] = []

    for sym, df in candles_by_symbol.items():
        if is_index_symbol(sym) or df is None or df.empty:
            continue
        work = df.copy()
        d_col = work["_date"] if "_date" in work.columns else pd.to_datetime(work["timestamp"]).dt.date
        close = work["close"].astype(float)
        vol = work["volume"].astype(float)
        turnover = close * vol
        tmp = pd.DataFrame({"_d": d_col, "_turn": turnover}).sort_values("_d").drop_duplicates("_d")
        series_map[sym] = (tmp["_d"].reset_index(drop=True), tmp["_turn"].reset_index(drop=True))
        if not tmp.empty:
            all_dates.append(tmp["_d"].iloc[0])
            all_dates.append(tmp["_d"].iloc[-1])

    if not all_dates:
        return pd.DataFrame(columns=["rebalance_date", "symbol", "rank", "median_turnover"])

    r_dates = _rebalance_dates(min(all_dates), max(all_dates))
    snapshot_rows: list[dict[str, object]] = []

    for rd in r_dates:
        candidates: list[tuple[float, str]] = []
        for sym, (d_ser, t_ser) in series_map.items():
            # Active around rd: must have traded within last 20 calendar days before rd and have min history
            mask = d_ser <= rd
            cnt = int(mask.sum())
            if cnt < min_history_bars:
                continue
            last_d = d_ser.iloc[cnt - 1]
            if (rd - last_d).days > 20:
                continue
            tail = t_ser.iloc[max(0, cnt - lookback_window) : cnt]
            med_turn = float(tail.median()) if not tail.empty else 0.0
            if med_turn > 0:
                candidates.append((med_turn, sym))

        candidates.sort(key=lambda x: x[0], reverse=True)
        for rank_idx, (med_turn, sym) in enumerate(candidates, start=1):
            snapshot_rows.append(
                {
                    "rebalance_date": rd,
                    "symbol": sym,
                    "rank": rank_idx,
                    "median_turnover": round(med_turn, 2),
                }
            )

    return pd.DataFrame(snapshot_rows)


def resolve_pit_allowed_by_date(
    snapshots_df: pd.DataFrame,
    eval_dates: list[date],
    universe_keys: Iterable[str] | None = None,
) -> dict[date, set[str]]:
    """Map every evaluation date to the active PIT universe symbol set."""
    if snapshots_df.empty or not eval_dates:
        return {}

    keys = [k.strip().lower() for k in (universe_keys or ["all"]) if k and k.strip()]
    if not keys:
        keys = ["all"]

    ranges = [PIT_RANK_RANGES[k] for k in keys if k in PIT_RANK_RANGES]
    if not ranges:
        ranges = [PIT_RANK_RANGES["all"]]

    work = snapshots_df.copy()
    work["rebalance_date"] = pd.to_datetime(work["rebalance_date"]).dt.date
    r_dates = sorted(work["rebalance_date"].unique())

    bucket_by_rdate: dict[date, set[str]] = {}
    for rd, grp in work.groupby("rebalance_date"):
        mask = pd.Series(False, index=grp.index)
        for lo, hi in ranges:
            mask = mask | ((grp["rank"] >= lo) & (grp["rank"] <= hi))
        bucket_by_rdate[rd] = set(grp.loc[mask, "symbol"].astype(str))

    allowed: dict[date, set[str]] = {}
    r_idx = 0
    for ed in sorted(eval_dates):
        while r_idx + 1 < len(r_dates) and r_dates[r_idx + 1] <= ed:
            r_idx += 1
        allowed[ed] = bucket_by_rdate.get(r_dates[r_idx], set())
    return allowed


def save_pit_snapshots(data_dir: Path, df: pd.DataFrame) -> Path:
    path = data_dir / "pit_universe_snapshots.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return path


def load_pit_snapshots(data_dir: Path) -> pd.DataFrame | None:
    path = data_dir / "pit_universe_snapshots.parquet"
    if not path.exists():
        return None
    return pd.read_parquet(path)


def load_pit_daily_candles(data_dir: Path) -> dict[str, pd.DataFrame]:
    """Load surviving 1D candles plus archived delisted/historical symbols from candles/1d_pit."""
    cache = ParquetCandleCache(data_dir)
    candles: dict[str, pd.DataFrame] = {}
    for sym in cache.list_symbols("1d"):
        df = cache.load(sym, "1d")
        if df is not None and not df.empty:
            candles[sym] = df

    pit_dir = data_dir / "candles" / "1d_pit"
    if pit_dir.exists():
        for p in sorted(pit_dir.glob("*.parquet")):
            sym = p.stem.replace("__", ":")
            if sym not in candles:
                df = pd.read_parquet(p)
                if not df.empty:
                    if "timestamp" in df.columns:
                        df["timestamp"] = pd.to_datetime(df["timestamp"])
                    candles[sym] = df
    return candles
