"""Local Parquet cache for OHLCV intraday and daily candle data."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


class ParquetCandleCache:
    """Store and load per-symbol OHLCV DataFrames in data_store/candles/<timeframe>/."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir

    def _path_for(self, symbol: str, timeframe: str) -> Path:
        safe_symbol = symbol.replace(":", "_").replace("-", "_")
        folder = self.data_dir / "candles" / timeframe
        folder.mkdir(parents=True, exist_ok=True)
        return folder / f"{safe_symbol}.parquet"

    def save(self, symbol: str, timeframe: str, df: pd.DataFrame) -> Path:
        """Persist OHLCV DataFrame sorted by timestamp with duplicates removed."""
        path = self._path_for(symbol, timeframe)
        out = df.copy()
        if "timestamp" in out.columns:
            out["timestamp"] = pd.to_datetime(out["timestamp"])
            out = out.drop_duplicates(subset=["timestamp"]).sort_values("timestamp")
        out.to_parquet(path, index=False)
        return path

    def load(self, symbol: str, timeframe: str) -> pd.DataFrame | None:
        """Load cached OHLCV DataFrame for a symbol, or None if not cached."""
        path = self._path_for(symbol, timeframe)
        if not path.exists():
            return None
        df = pd.read_parquet(path)
        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"])
        return df

    def list_symbols(self, timeframe: str) -> list[str]:
        """List cached symbol filenames (with ':'/'-' restored where possible)."""
        folder = self.data_dir / "candles" / timeframe
        if not folder.exists():
            return []
        symbols: list[str] = []
        for p in sorted(folder.glob("*.parquet")):
            stem = p.stem
            if stem.startswith("NSE_") and stem.endswith("_EQ"):
                ticker = stem[len("NSE_") : -len("_EQ")]
                symbols.append(f"NSE:{ticker}-EQ")
            elif stem.startswith("NSE_") and stem.endswith("_INDEX"):
                ticker = stem[len("NSE_") : -len("_INDEX")]
                symbols.append(f"NSE:{ticker}-INDEX")
            else:
                symbols.append(stem)
        return symbols
