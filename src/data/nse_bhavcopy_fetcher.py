"""Resumable NSE Historical Equity Bhavcopy downloader & parser for survivorship-free 1D archives."""

from __future__ import annotations

import io
import logging
import time
import zipfile
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

from common.time_utils import IST
from data.cache import ParquetCandleCache
from data.corporate_adjuster import adjust_unadjusted_splits
from data.pit_universe import build_pit_snapshots, load_pit_daily_candles, save_pit_snapshots
from data.universe import is_index_symbol

NSE_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.nseindia.com/",
}

UDIFF_CUTOFF = date(2024, 7, 8)
_MONTH_ABBR = ("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC")


def bhavcopy_url(target_date: date) -> tuple[str, str]:
    """Return (url, kind) for NSE Equity Bhavcopy on `target_date`."""
    if target_date >= UDIFF_CUTOFF:
        ymd = target_date.strftime("%Y%m%d")
        return f"https://nsearchives.nseindia.com/content/cm/BhavCopy_NSE_CM_0_0_0_{ymd}_F_0000.csv.zip", "udiff_zip"
    mon = _MONTH_ABBR[target_date.month - 1]
    ddmonyyyy = f"{target_date.day:02d}{mon}{target_date.year}"
    return (
        f"https://nsearchives.nseindia.com/content/historical/EQUITIES/{target_date.year}/{mon}/cm{ddmonyyyy}bhav.csv.zip",
        "legacy_zip",
    )


def parse_bhavcopy_bytes(raw_bytes: bytes, kind: str, trade_date: date) -> pd.DataFrame:
    """Parse zipped NSE CM Bhavcopy into standardized EQ-series OHLCV rows."""
    with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
        csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if not csv_names:
            return pd.DataFrame()
        with zf.open(csv_names[0]) as fh:
            df = pd.read_csv(fh)

    df.columns = [str(c).strip() for c in df.columns]
    if kind == "udiff_zip":
        sym_col = "TckrSymb"
        ser_col = "SctySrs"
        o_col, h_col, l_col, c_col, v_col = "OpnPric", "HghPric", "LwPric", "ClsPric", "TtlTradgVol"
    else:
        sym_col = "SYMBOL"
        ser_col = "SERIES"
        o_col, h_col, l_col, c_col, v_col = "OPEN", "HIGH", "LOW", "CLOSE", "TOTTRDQTY"

    required = {sym_col, ser_col, o_col, h_col, l_col, c_col, v_col}
    if not required.issubset(df.columns):
        return pd.DataFrame()

    eq = df[df[ser_col].astype(str).str.strip().isin({"EQ", "BE"})].copy()
    if eq.empty:
        return pd.DataFrame()

    ts = pd.Timestamp(trade_date).tz_localize(IST)
    out = pd.DataFrame(
        {
            "symbol": "NSE:" + eq[sym_col].astype(str).str.strip().str.upper() + "-EQ",
            "timestamp": ts,
            "open": pd.to_numeric(eq[o_col], errors="coerce").round(2),
            "high": pd.to_numeric(eq[h_col], errors="coerce").round(2),
            "low": pd.to_numeric(eq[l_col], errors="coerce").round(2),
            "close": pd.to_numeric(eq[c_col], errors="coerce").round(2),
            "volume": pd.to_numeric(eq[v_col], errors="coerce").fillna(0).astype(int),
        }
    ).dropna(subset=["open", "high", "low", "close"])
    return out.drop_duplicates(subset=["symbol"], keep="first").reset_index(drop=True)


def fetch_bhavcopy_range(
    data_dir: Path,
    start_date: date,
    end_date: date,
    sleep_sec: float = 0.6,
    logger: logging.Logger | None = None,
) -> dict[str, int]:
    """Download NSE Bhavcopy zip files for weekdays in [start_date, end_date] (resumable)."""
    log = logger or logging.getLogger(__name__)
    raw_dir = data_dir / "bhavcopy_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    missing_marker_dir = raw_dir / "_holidays"
    missing_marker_dir.mkdir(parents=True, exist_ok=True)

    session = requests.Session()
    session.headers.update(NSE_HEADERS)

    downloaded = 0
    cached = 0
    holidays_404 = 0
    errors = 0

    cur = start_date
    total_bdays = 0
    while cur <= end_date:
        if cur.weekday() < 5:
            total_bdays += 1
            ymd = cur.strftime("%Y%m%d")
            zip_path = raw_dir / f"{ymd}.zip"
            hol_path = missing_marker_dir / f"{ymd}.404"
            if zip_path.exists():
                cached += 1
            elif hol_path.exists():
                holidays_404 += 1
            else:
                url, _ = bhavcopy_url(cur)
                try:
                    resp = session.get(url, timeout=20)
                    if resp.status_code == 404:
                        hol_path.write_text("404", encoding="utf-8")
                        holidays_404 += 1
                    elif resp.status_code == 200 and resp.content[:2] == b"PK":
                        zip_path.write_bytes(resp.content)
                        downloaded += 1
                    else:
                        errors += 1
                        log.warning("Bhavcopy %s HTTP %s (len=%d)", ymd, resp.status_code, len(resp.content))
                except Exception as exc:
                    errors += 1
                    log.warning("Bhavcopy %s failed: %s", ymd, exc)
                if sleep_sec > 0:
                    time.sleep(sleep_sec)

            if total_bdays % 100 == 0:
                log.info(
                    "Bhavcopy progress (%s): downloaded=%d cached=%d holidays=%d errors=%d",
                    ymd,
                    downloaded,
                    cached,
                    holidays_404,
                    errors,
                )
        cur += timedelta(days=1)

    return {"downloaded": downloaded, "cached": cached, "holidays": holidays_404, "errors": errors}


def build_pit_cache_from_bhavcopy(
    data_dir: Path,
    min_trading_days: int = 120,
    logger: logging.Logger | None = None,
) -> dict[str, int]:
    """Parse cached Bhavcopy zips, save missing/delisted equities into 1d_pit/, and rebuild PIT snapshots."""
    log = logger or logging.getLogger(__name__)
    raw_dir = data_dir / "bhavcopy_raw"
    pit_dir = data_dir / "candles" / "1d_pit"
    pit_dir.mkdir(parents=True, exist_ok=True)

    surviving_1d = set(ParquetCandleCache(data_dir).list_symbols("1d"))
    per_symbol: dict[str, list[pd.DataFrame]] = {}

    zip_files = sorted(raw_dir.glob("*.zip"))
    for idx, zp in enumerate(zip_files, start=1):
        ymd = zp.stem
        try:
            td = date(int(ymd[:4]), int(ymd[4:6]), int(ymd[6:8]))
            kind = "udiff_zip" if td >= UDIFF_CUTOFF else "legacy_zip"
            parsed = parse_bhavcopy_bytes(zp.read_bytes(), kind=kind, trade_date=td)
            if parsed.empty:
                continue
            # Keep symbols not already in clean Yahoo-adjusted 1d cache
            missing_df = parsed[~parsed["symbol"].isin(surviving_1d)]
            for sym, grp in missing_df.groupby("symbol"):
                per_symbol.setdefault(str(sym), []).append(
                    grp[["timestamp", "open", "high", "low", "close", "volume"]]
                )
        except Exception as exc:
            log.warning("Failed parsing %s: %s", zp.name, exc)
        if idx % 250 == 0:
            log.info("Parsed %d/%d Bhavcopy archives (%d historical-only symbols)...", idx, len(zip_files), len(per_symbol))

    saved_pit = 0
    for sym, parts in per_symbol.items():
        merged = pd.concat(parts, ignore_index=True).drop_duplicates(subset=["timestamp"]).sort_values("timestamp")
        if len(merged) < min_trading_days:
            continue
        adjusted = adjust_unadjusted_splits(merged)
        safe_name = sym.replace(":", "__").replace("/", "_") + ".parquet"
        adjusted.to_parquet(pit_dir / safe_name, index=False)
        saved_pit += 1

    all_candles = load_pit_daily_candles(data_dir)
    snapshots = build_pit_snapshots(all_candles)
    save_pit_snapshots(data_dir, snapshots)
    return {
        "bhavcopy_files": len(zip_files),
        "pit_only_symbols": saved_pit,
        "total_pit_universe": len([k for k in all_candles if not is_index_symbol(k)]),
        "snapshot_rows": len(snapshots),
    }
