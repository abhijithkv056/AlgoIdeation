# 01 — Strategy Research & Playbooks (NSE 500 Intraday)

## Objective
Generate **2–3 high-probability intraday trades per day** across **NSE 500** equities with **capital protection** as the #1 priority, supporting both **Buying (Long)** and **Shorting (Short)** under MIS (Margin Intraday Square-off).

---

## 1. Two-Stage Funnel: Scheduled Screener → Live Monitor

Scanning 500 stocks tick-by-tick causes noise, WebSocket overload, and slippage. Instead, we use a scheduled funnel:

### Stage A: Pre-Market Prep (`09:05 AM IST`)
1. Load the **NSE 500** constituent list.
2. Intersect with **FYERS MIS-eligible symbol list** (critical for Shorting).
3. Load cached **20-day Average Daily Volume**, **20-day Average Turnover**, and **14-day ATR** for each symbol.
4. **Hard Liquidity Filter:** Exclude stocks with low average turnover or wide bid-ask spreads.

### Stage B: Opening Range + RVOL Screener (`09:30 AM IST`)
After the first 15-minute candle (`09:15–09:30 AM IST`) closes:
1. Compute **Relative Volume (RVOL)** = `(First 15-min Volume) / (20-day Avg 15-min Opening Volume)`. Require **RVOL ≥ 1.5x**.
2. Filter **Opening Gap**: Prefer `1%` to `3%` gap-up/gap-down (or strong opening drive). **Reject extreme gaps (>4.5%)** as they frequently trap breakouts and mean-revert violently.
3. Rank and shortlist:
   - **Top 10–15 Long Candidates** (above VWAP, positive opening drive)
   - **Top 10–15 Short Candidates** (below VWAP, negative opening drive, MIS-shortable)
4. Hand off only these **20–30 shortlisted symbols** to the `live` WebSocket monitor.

---

## 2. Market Regime Filter (Nifty 50 Alignment)
Trading with the broader index tide dramatically improves intraday win rates:
- **Long Bias Allowed:** Nifty 50 Spot/Futures is trading **above VWAP** (or not in a sharp breakdown).
- **Short Bias Allowed:** Nifty 50 Spot/Futures is trading **below VWAP** (or not in a sharp breakout).

---

## 3. Dual-Side Strategy Playbooks

### Strategy A: 15-Min ORB + VWAP Filter (Momentum Days)
Best for clean trending days driven by institutional opening volume.

| Rule | Long (Buying) | Short (Shorting) |
| :--- | :--- | :--- |
| **Opening Range** | `09:15–09:30 AM` High (`ORH`) & Low (`ORL`) | `09:15–09:30 AM` High (`ORH`) & Low (`ORL`) |
| **VWAP Filter** | Breakout candle must be **strictly above VWAP** | Breakdown candle must be **strictly below VWAP** |
| **Entry Trigger** | 5-min candle **closes above `ORH`** | 5-min candle **closes below `ORL`** |
| **Stop Loss (SL)** | Tighter of: OR Midpoint or just below VWAP | Tighter of: OR Midpoint or just above VWAP |
| **Target / Trail** | Minimum **1:2 R:R**, or trail SL below rising VWAP | Minimum **1:2 R:R**, or trail SL above falling VWAP |

### Strategy B: VWAP Pullback Continuation (Higher Win-Rate Variant)
Avoids chasing initial breakouts that immediately retest.

| Rule | Long (Buying) | Short (Shorting) |
| :--- | :--- | :--- |
| **Setup** | Stock broke `ORH` with volume, then retraces toward **VWAP / ORH** | Stock broke `ORL` with volume, then bounces toward **VWAP / ORL** |
| **Confirmation** | Bullish candle at VWAP (hammer, bullish engulfing, narrow range) | Bearish candle at VWAP (shooting star, bearish engulfing, narrow range) |
| **Entry Trigger** | Break above confirmation candle high | Break below confirmation candle low |
| **Stop Loss (SL)** | Just below VWAP / confirmation low (tight SL) | Just above VWAP / confirmation high (tight SL) |
| **Target** | **1:2.5 to 1:3 R:R** | **1:2.5 to 1:3 R:R** |

---

## 4. Universal Time & Execution Rules
- **Trading Window:** `09:30 AM` to `01:30 PM IST` for fresh entries (afternoon chop degrades breakout win rates).
- **Max Trades/Day:** Cap at **3–4 trades/day** (target 2–3 quality trades).
- **Mandatory Square-Off:** `03:10 PM IST` hard exit on all open MIS positions (well ahead of broker auto-square-off penalties at 3:15–3:20 PM).
