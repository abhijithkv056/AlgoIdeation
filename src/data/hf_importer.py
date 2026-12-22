"""Import multi-year 1-min NSE data from Hugging Face, resample to 5m, and merge into cache."""

from __future__ import annotations

import logging
import shutil
import tempfile
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from common.time_utils import IST
from data.cache import ParquetCandleCache
from data.universe import NIFTY50_INDEX_SYMBOL

HF_DATASET_REPO = "Shanky5215/indian-stock-market-minute-data"
HF_MINUTE_SHARDS = [f"minute/train-{i:05d}.parquet" for i in range(10)]


def _to_raw_symbol(fyers_symbol: str) -> str:
    if fyers_symbol == NIFTY50_INDEX_SYMBOL:
        return "NIFTY"
    return fyers_symbol.replace("NSE:", "").replace("-EQ", "")


def _to_fyers_symbol(raw_symbol: str) -> str:
    if raw_symbol == "NIFTY":
        return NIFTY50_INDEX_SYMBOL
    return f"NSE:{raw_symbol}-EQ"


def resample_1m_to_5m(df: pd.DataFrame) -> pd.DataFrame:
    """Resample 1-minute IST OHLCV DataFrame into 5-minute NSE session bars."""
    if df.empty:
        return df

    work = df.copy()
    ts = pd.to_datetime(work["timestamp"])
    if ts.dt.tz is None:
        ts = ts.dt.tz_localize("UTC").dt.tz_convert(IST)
    else:
        ts = ts.dt.tz_convert(IST)

    work["timestamp"] = ts.dt.floor("5min")
    work = work.sort_values("timestamp")

    agg = (
        work.groupby("timestamp", as_index=False)
        .agg(
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            volume=("volume", "sum"),
        )
    )
    # Keep standard NSE continuous session bars (09:15 - 15:25 IST)
    t = agg["timestamp"].dt.time
    from datetime import time

    agg = agg[(t >= time(9, 15)) & (t <= time(15, 25))].reset_index(drop=True)
    for col in ("open", "high", "low", "close"):
        agg[col] = agg[col].astype(float).round(2)
    agg["volume"] = agg["volume"].astype(int)
    return agg


def import_hf_minute_dataset(
    target_fyers_symbols: list[str],
    cache: ParquetCandleCache,
    shards: list[str] | None = None,
    repo_id: str = HF_DATASET_REPO,
    logger: logging.Logger | None = None,
) -> int:
    """Download HF 1m Parquet shards one by one, filter to target symbols, resample 1m->5m, and merge."""
    from huggingface_hub import hf_hub_download

    log = logger or logging.getLogger(__name__)
    raw_targets = sorted({_to_raw_symbol(s) for s in target_fyers_symbols})
    shard_list = shards or HF_MINUTE_SHARDS
    updated_symbols: set[str] = set()

    tmp_dir = Path(tempfile.mkdtemp(prefix="hf_nse_"))
    try:
        for idx, shard_path in enumerate(shard_list, start=1):
            log.info("[%d/%d] Downloading %s from %s...", idx, len(shard_list), shard_path, repo_id)
            local_file = Path(
                hf_hub_download(
                    repo_id=repo_id,
                    repo_type="dataset",
                    filename=shard_path,
                    local_dir=str(tmp_dir),
                    cache_dir=str(tmp_dir / ".hf_cache"),
                )
            )
            try:
                table = pq.read_table(
                    local_file,
                    columns=["symbol", "timestamp", "open", "high", "low", "close", "volume"],
                    filters=[("symbol", "in", raw_targets)],
                )
                if table.num_rows == 0:
                    log.info("[%d/%d] No matching symbols in %s.", idx, len(shard_list), shard_path)
                    continue

                df_shard = table.to_pandas()
                for raw_sym, group in df_shard.groupby("symbol"):
                    fyers_sym = _to_fyers_symbol(str(raw_sym))
                    bars_5m = resample_1m_to_5m(group.drop(columns=["symbol"]))
                    if bars_5m.empty:
                        continue

                    existing = cache.load(fyers_sym, "5m")
                    if existing is not None and not existing.empty:
                        # Combine and prefer existing (newer Yahoo) bars on overlapping timestamps
                        combined = pd.concat([bars_5m, existing], ignore_index=True)
                        combined["timestamp"] = pd.to_datetime(combined["timestamp"], utc=True).dt.tz_convert(IST)
                        combined = (
                            combined.drop_duplicates(subset=["timestamp"], keep="last")
                            .sort_values("timestamp")
                            .reset_index(drop=True)
                        )
                    else:
                        combined = bars_5m

                    cache.save(fyers_sym, "5m", combined)
                    updated_symbols.add(fyers_sym)

                log.info(
                    "[%d/%d] Processed %s (%d rows matched, %d total symbols updated).",
                    idx,
                    len(shard_list),
                    shard_path,
                    table.num_rows,
                    len(updated_symbols),
                )
            finally:
                if local_file.exists():
                    local_file.unlink()
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return len(updated_symbols)
