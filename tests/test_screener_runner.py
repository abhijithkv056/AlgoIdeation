"""Tests for standalone /screener runner and FastAPI /api/screener endpoints."""

from __future__ import annotations

from datetime import date
import time as pytime

from fastapi.testclient import TestClient

from api.server import app
from data.universe import NIFTY50_INDEX_SYMBOL
from screeners.runner import run_screener_scan
from tests.test_base_over_base import _build_two_day_5m


def test_run_screener_scan_returns_day_by_day_hits_with_time_and_price() -> None:
    d1, d2 = date(2026, 12, 3), date(2026, 12, 4)
    candles = {
        "NSE:WIN-EQ": _build_two_day_5m("NSE:WIN-EQ", d1, d2, weak_afternoon=False),
        "NSE:WEAK-EQ": _build_two_day_5m("NSE:WEAK-EQ", d1, d2, weak_afternoon=True),
        NIFTY50_INDEX_SYMBOL: _build_two_day_5m(NIFTY50_INDEX_SYMBOL, d1, d2, nifty=True),
    }

    res = run_screener_scan(
        screener_id="upmoves",
        candles_by_symbol=candles,
        trade_mode="intraday",
        screener_params={"yday_mode": "off", "top_n": 20},
        lookback_days=2,
    )
    assert res["screener_id"] == "upmoves"
    assert res["summary"]["trading_days"] == 2
    assert len(res["days"]) == 2
    # Newest day first (d2)
    day2 = res["days"][0]
    assert day2["date"] == str(d2)
    assert day2["unique_stocks"] == 1
    assert day2["total_triggers"] >= 1
    hit = day2["hits"][0]
    assert hit["symbol"] == "NSE:WIN-EQ"
    assert hit["time"] == "12:00"
    assert hit["price"] > 0.0


def test_screener_api_endpoints_with_mock_loader(monkeypatch) -> None:
    d1, d2 = date(2026, 12, 3), date(2026, 12, 4)
    candles = {
        "NSE:WIN-EQ": _build_two_day_5m("NSE:WIN-EQ", d1, d2, weak_afternoon=False),
        NIFTY50_INDEX_SYMBOL: _build_two_day_5m(NIFTY50_INDEX_SYMBOL, d1, d2, nifty=True),
    }
    monkeypatch.setattr("api.server._load_candles_for_request", lambda **kwargs: candles)

    client = TestClient(app)
    start = client.post(
        "/api/screener/start",
        json={
            "trade_mode": "intraday",
            "screener_id": "upmoves",
            "screener_params": {"yday_mode": "off", "top_n": 20},
            "universe_limit": 50,
            "lookback_days": 2,
        },
    )
    assert start.status_code == 200
    job_id = start.json()["job_id"]

    status_payload = {}
    for _ in range(30):
        st = client.get(f"/api/screener/status/{job_id}")
        assert st.status_code == 200
        status_payload = st.json()
        if status_payload["status"] in {"done", "error"}:
            break
        pytime.sleep(0.05)

    assert status_payload["status"] == "done"
    result = status_payload["result"]
    assert result["days"][0]["unique_stocks"] == 1
    assert result["days"][0]["hits"][0]["symbol"] == "NSE:WIN-EQ"


def test_chart_candles_endpoint_returns_day_and_prev_day(monkeypatch) -> None:
    d1, d2, d3 = date(2026, 12, 3), date(2026, 12, 4), date(2026, 12, 7)
    import pandas as pd
    df12 = _build_two_day_5m("NSE:WIN-EQ", d1, d2, weak_afternoon=False)
    df3 = _build_two_day_5m("NSE:WIN-EQ", d2, d3, weak_afternoon=False)
    df3 = df3[pd.to_datetime(df3["timestamp"]).dt.date == d3]
    df = pd.concat([df12, df3], ignore_index=True)
    monkeypatch.setattr("api.server.ParquetCandleCache.load", lambda self, sym, tf: df)

    res = TestClient(app).get("/api/candles/chart", params={"symbol": "NSE:WIN-EQ", "date": str(d2), "timeframe": "5m"})
    assert res.status_code == 200
    payload = res.json()
    assert payload["symbol"] == "NSE:WIN-EQ"
    assert payload["prev_date"] == str(d1)
    assert payload["date"] == str(d2)
    assert payload["next_date"] == str(d3)
    assert len(payload["candles"]) == 225
    first = payload["candles"][0]
    assert {"open", "high", "low", "close", "vwap", "ema_50", "time", "date"}.issubset(first.keys())
