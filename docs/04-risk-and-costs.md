# 04 — Risk Management & NSE Intraday Cost Model

## 1. Capital Protection Rules (Hard Guardrails)

| Parameter | Value | Rule |
| :--- | :--- | :--- |
| **Risk Per Trade** | **0.5%** of Total Capital | Never risk more than 0.5% on a single stop-loss. |
| **Max Daily Loss** | **2.0%** of Total Capital | Hard **Kill Switch**: immediately halt new entries for the day if realized + unrealized loss hits 2.0%. |
| **Consecutive Loss Pause** | **2 consecutive SLs** *(recommended)* | Optional stricter circuit breaker to protect against choppy/news-driven days. |
| **Max Trades / Day** | **3–4 trades** | Target 2–3 quality trades; prevents overtrading and brokerage drag. |
| **Entry Cutoff** | **1:30 PM IST** | No fresh entries after 1:30 PM. |
| **Hard Square-Off** | **3:10 PM IST** | Close all MIS positions before broker auto-square-off (3:15–3:20 PM). |

### Position Sizing Formula
$$\text{Risk Amount (₹)} = \text{Total Capital} \times 0.005$$

$$\text{Quantity} = \left\lfloor \frac{\text{Risk Amount (₹)}}{|\text{Entry Price} - \text{Stop Loss Price}|} \right\rfloor$$

*Also cap single-position notional value so it never exceeds available MIS margin (and never risk > 0.5% even with leverage).*

---

## 2. NSE Equity Intraday (MIS) Cost Model

Every backtest **must** deduct realistic statutory charges and slippage. Ignoring these turns thin intraday edges into losing live strategies.

| Charge Component | Rate | Applied On |
| :--- | :--- | :--- |
| **Brokerage (FYERS Equity Intraday)** | Lower of **₹20** or **0.03%** per executed order | Both Buy & Sell legs |
| **STT (Securities Transaction Tax)** | **0.025%** | **Sell leg only** |
| **NSE Exchange Transaction Charge** | **~0.00322%** | Both Buy & Sell legs |
| **SEBI Turnover Fee** | **0.0001%** (₹10 / Crore) | Both Buy & Sell legs |
| **Stamp Duty** | **0.003%** | **Buy leg only** |
| **GST** | **18%** | On `(Brokerage + Exchange Txn + SEBI Fee)` |
| **Auto / Admin Square-Off (FYERS)** | **₹50 + 18% GST (₹59)** per order | Only if FYERS RMS closes MIS position after cutoff (avoided by our 3:10 PM IST algo exit) |
| **Slippage (Backtest Assumption)** | **0.02% – 0.05%** | Per leg (models bid-ask spread & execution delay) |

### Quick Rule of Thumb
On a ₹1,00,000 turnover per leg (₹2,00,000 round-trip), statutory + brokerage fees total roughly **₹90–₹115 (~0.045%–0.058% of round-trip value)** before slippage. Including `0.03%` slippage per leg keeps backtests honest.
