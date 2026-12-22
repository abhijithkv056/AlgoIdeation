"""NSE 500 universe & MIS-eligibility symbol helpers."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests

NIFTY500_CSV_URL = "https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv"
NIFTY_MIDCAP150_CSV_URL = "https://www.niftyindices.com/IndexConstituent/ind_niftymidcap150list.csv"
NIFTY_SMALLCAP250_CSV_URL = "https://www.niftyindices.com/IndexConstituent/ind_niftysmallcap250list.csv"
NIFTY_MICROCAP250_CSV_URL = "https://www.niftyindices.com/IndexConstituent/ind_niftymicrocap250_list.csv"

# Starter liquid NSE 500 / Nifty 50 symbols in FYERS format for quick local runs.
# Full NSE 500 list can be loaded from data_store/nse500.csv (downloaded from NSE).
DEFAULT_LIQUID_SYMBOLS: list[str] = [
    "NSE:RELIANCE-EQ",
    "NSE:TCS-EQ",
    "NSE:HDFCBANK-EQ",
    "NSE:ICICIBANK-EQ",
    "NSE:INFY-EQ",
    "NSE:SBIN-EQ",
    "NSE:BHARTIARTL-EQ",
    "NSE:ITC-EQ",
    "NSE:LT-EQ",
    "NSE:AXISBANK-EQ",
    "NSE:KOTAKBANK-EQ",
    "NSE:TATAMOTORS-EQ",
    "NSE:MARUTI-EQ",
    "NSE:SUNPHARMA-EQ",
    "NSE:TITAN-EQ",
    "NSE:BAJFINANCE-EQ",
    "NSE:ADANIENT-EQ",
    "NSE:TATASTEEL-EQ",
    "NSE:HINDALCO-EQ",
    "NSE:WIPRO-EQ",
]

NIFTY50_INDEX_SYMBOL = "NSE:NIFTY50-INDEX"
NIFTY_SMALLCAP250_INDEX_SYMBOL = "NSE:NIFTYSMLCAP250-INDEX"
NIFTY500_INDEX_SYMBOL = "NSE:NIFTY500-INDEX"
REGIME_INDEX_SYMBOLS: dict[str, str] = {
    "nifty50": NIFTY50_INDEX_SYMBOL,
    "smallcap250": NIFTY_SMALLCAP250_INDEX_SYMBOL,
    "nifty500": NIFTY500_INDEX_SYMBOL,
}
ALL_INDEX_SYMBOLS: tuple[str, ...] = (
    NIFTY50_INDEX_SYMBOL,
    NIFTY_SMALLCAP250_INDEX_SYMBOL,
    NIFTY500_INDEX_SYMBOL,
)


def is_index_symbol(symbol: str) -> bool:
    """Return True if symbol represents a benchmark/regime index rather than a tradable stock."""
    return symbol.endswith("-INDEX") or symbol in REGIME_INDEX_SYMBOLS.values()


def to_fyers_equity_symbol(nse_symbol: str) -> str:
    """Convert raw NSE ticker (e.g. 'RELIANCE') to FYERS format ('NSE:RELIANCE-EQ')."""
    clean = nse_symbol.strip().upper()
    if clean.startswith("NSE:") and (clean.endswith("-EQ") or clean.endswith("-INDEX")):
        return clean
    return f"NSE:{clean}-EQ"


def download_nse500_csv(dest_path: Path, url: str = NIFTY500_CSV_URL) -> Path:
    """Download official Nifty 500 constituent CSV into `dest_path`."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
    resp.raise_for_status()
    dest_path.write_text(resp.text, encoding="utf-8")
    return dest_path


def load_nse500_universe(csv_path: Path | None = None) -> list[str]:
    """Load NSE 500 symbols from CSV if present, else fall back to starter liquid list."""
    if csv_path is not None and csv_path.exists():
        df = pd.read_csv(csv_path)
        col = "Symbol" if "Symbol" in df.columns else df.columns[0]
        return [to_fyers_equity_symbol(str(sym)) for sym in df[col].dropna().unique()]
    return list(DEFAULT_LIQUID_SYMBOLS)


def load_mis_eligible_symbols(csv_path: Path | None = None) -> set[str] | None:
    """Load FYERS MIS-eligible symbols from CSV. Returns None if no filter file is provided."""
    if csv_path is None or not csv_path.exists():
        return None
    df = pd.read_csv(csv_path)
    col = "Symbol" if "Symbol" in df.columns else df.columns[0]
    return {to_fyers_equity_symbol(str(sym)) for sym in df[col].dropna().unique()}


def fetch_and_save_market_caps(symbols: list[str], dest_path: Path, max_workers: int = 12) -> pd.DataFrame:
    """Fetch marketCap via yfinance fast_info in parallel and save sorted descending."""
    import yfinance as yf

    def _one(sym: str) -> tuple[str, float]:
        yf_sym = f"{sym.replace('NSE:', '').replace('-EQ', '')}.NS"
        try:
            mc = yf.Ticker(yf_sym).fast_info.get("marketCap")
            return sym, float(mc) if mc else 0.0
        except Exception:
            return sym, 0.0

    rows: list[dict[str, object]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_one, s) for s in symbols if s != NIFTY50_INDEX_SYMBOL]
        for fut in as_completed(futures):
            sym, mc = fut.result()
            rows.append({"symbol": sym, "market_cap": mc})

    df = pd.DataFrame(rows).sort_values("market_cap", ascending=False).reset_index(drop=True)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(dest_path, index=False)
    return df


def load_symbols_by_market_cap(data_dir: Path, limit: int | None = None) -> list[str]:
    """Return cached equity symbols sorted by market_cap descending, optionally sliced to top `limit`."""
    mc_path = data_dir / "market_cap.csv"
    if not mc_path.exists():
        symbols = load_nse500_universe(data_dir / "nse500.csv")
        return symbols[:limit] if limit else symbols

    df = pd.read_csv(mc_path).sort_values("market_cap", ascending=False)
    symbols = [str(s) for s in df["symbol"].tolist()]
    return symbols[:limit] if limit else symbols


def load_universe_symbols(
    data_dir: Path,
    universe_name: str | None = None,
    limit: int | None = None,
) -> list[str]:
    """Load symbols for a named NSE index slice ('midcap150', 'smallcap250', 'microcap250') or top-N / all 750."""
    if universe_name in {"midcap150", "smallcap250", "microcap250"}:
        csv_map = {
            "midcap150": (data_dir / "nifty_midcap150.csv", NIFTY_MIDCAP150_CSV_URL, (100, 250)),
            "smallcap250": (data_dir / "nifty_smallcap250.csv", NIFTY_SMALLCAP250_CSV_URL, (250, 500)),
            "microcap250": (data_dir / "nifty_microcap250.csv", NIFTY_MICROCAP250_CSV_URL, (500, 750)),
        }
        csv_path, url, (start_idx, end_idx) = csv_map[universe_name]
        if not csv_path.exists():
            try:
                download_nse500_csv(csv_path, url=url)
            except Exception:
                pass
        if csv_path.exists():
            df = pd.read_csv(csv_path)
            col = "Symbol" if "Symbol" in df.columns else df.columns[0]
            index_syms = [to_fyers_equity_symbol(str(s)) for s in df[col].dropna().unique()]
            # Preserve market-cap ordering if market_cap.csv is available
            mc_ordered = load_symbols_by_market_cap(data_dir, limit=None)
            mc_rank = {s: idx for idx, s in enumerate(mc_ordered)}
            index_syms.sort(key=lambda s: mc_rank.get(s, 999999))
            return index_syms[:limit] if limit else index_syms
        all_mc = load_symbols_by_market_cap(data_dir, limit=None)
        return all_mc[start_idx:end_idx]

    return load_symbols_by_market_cap(data_dir, limit=limit)


_UNIVERSE_LABELS: dict[str, str] = {
    "nifty50": "Nifty 50",
    "nifty100": "Nifty 100",
    "nifty250": "Nifty 250",
    "midcap150": "Midcap 150",
    "smallcap250": "Smallcap 250",
    "microcap250": "Microcap 250",
    "all": "All (750)",
}


def load_multi_universe_symbols(
    data_dir: Path,
    universe_names: list[str] | None = None,
    universe_name: str | None = None,
    universe_limit: int | None = None,
) -> tuple[list[str], str | None]:
    """Resolve union of selected NSE index buckets (deduplicated, market-cap ordered)."""
    if not universe_names:
        syms = load_universe_symbols(data_dir, universe_name=universe_name, limit=universe_limit)
        return syms, universe_name

    clean = [u.strip().lower() for u in universe_names if u and u.strip()]
    clean_set = set(clean)
    all_keys = {"nifty50", "nifty100", "nifty250", "midcap150", "smallcap250", "microcap250"}
    covers_all = (
        not clean
        or "all" in clean_set
        or all_keys <= clean_set
        or (({"nifty250"} <= clean_set or {"nifty100", "midcap150"} <= clean_set) and {"smallcap250", "microcap250"} <= clean_set)
    )
    if covers_all:
        return load_symbols_by_market_cap(data_dir, limit=None), None

    mc_ordered = load_symbols_by_market_cap(data_dir, limit=None)
    mc_rank = {s: idx for idx, s in enumerate(mc_ordered)}

    combined: list[str] = []
    seen: set[str] = set()
    for key in clean:
        if key == "nifty50":
            bucket = load_symbols_by_market_cap(data_dir, limit=50)
        elif key == "nifty100":
            bucket = load_symbols_by_market_cap(data_dir, limit=100)
        elif key == "nifty250":
            bucket = load_symbols_by_market_cap(data_dir, limit=250)
        elif key in {"midcap150", "smallcap250", "microcap250"}:
            bucket = load_universe_symbols(data_dir, universe_name=key)
        else:
            raise ValueError(f"Unknown universe selection: {key!r}")
        for sym in bucket:
            if sym not in seen:
                seen.add(sym)
                combined.append(sym)

    combined.sort(key=lambda s: mc_rank.get(s, 999999))
    if mc_ordered and set(mc_ordered).issubset(seen):
        return mc_ordered, None

    ordered_keys = [k for k in ("nifty50", "nifty100", "nifty250", "midcap150", "smallcap250", "microcap250") if k in clean]
    label = " + ".join(_UNIVERSE_LABELS[k] for k in ordered_keys) + f" ({len(combined)})"
    return combined, label
