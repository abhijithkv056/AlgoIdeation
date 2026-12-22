# 02 — Goal Sheet & Execution Roadmap

> **Philosophy:** *Ship fast — tangible, tested results over perfection. Validate every phase before moving to the next.*

---

## Your Side of Steps to Do (User Action Checklist)

You don't need to complete all of these at once—follow them phase-by-phase:

- [ ] **Phase 0–1 (FYERS Account & API):**
  - [ ] Confirm your **FYERS** trading + demat account is active.
  - [ ] Create an app on the [FYERS Developer Portal](https://myapi.fyers.in/) (`App ID`, `Secret ID`, Redirect URI `https://127.0.0.1`).
  - [ ] Enable **External TOTP** on FYERS and save the **Base32 TOTP Secret** + **4-digit PIN** (required for headless server login).
- [ ] **Phase 3 (Self-Hosted Server & Alerts):**
  - [ ] Provision a small Ubuntu 24.04 VPS in **Mumbai** (2 vCPU, 2–4 GB RAM, **Static IPv4** — e.g., AWS Lightsail/EC2 `ap-south-1`, DigitalOcean `BLR1`, or Vultr Mumbai).
  - [ ] Note the Static IP (for FYERS/SEBI algo IP whitelisting if required).
  - [ ] Create a **Telegram Bot** via `@BotFather` and save `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID`.
- [ ] **Phase 4 (Live Capital):**
  - [ ] Decide initial live capital allocation only *after* 2+ weeks of clean server-hosted paper trading.

---

## Project Milestones

### Phase 0: Foundation & Planning *(Current)*
- [x] Define core goals: Capital protection (`0.5%` risk/trade, `2.0%` max daily loss), 2–3 trades/day, NSE 500.
- [x] Select stack: **FYERS API v3** + **Custom Python** + **Self-Hosted Mumbai Linux Server**.
- [x] Create modular repo structure (`src/data`, `src/strategies`, `src/risk`, `src/backtesting`, `src/live`).
- [x] Document strategy rules, architecture, and NSE MIS cost model.
- **Definition of Done:** Repo structure and `docs/` complete and reviewed.

### Phase 1: Data Pipeline & NSE 500 Screener
- [ ] Implement `src/data/` FYERS historical downloader (1-min & daily candles) + local Parquet cache.
- [ ] Download 6–12 months of 1-min data for NSE 500 + Nifty 50 index.
- [ ] Implement `src/strategies/screener.py` (liquidity, MIS-eligibility, RVOL ≥ 1.5x, 1–3% gap filter).
- **Definition of Done:** Running `fetch_data` populates local Parquet cache; screener outputs realistic daily 20–30 stock shortlists.

### Phase 2: Isolated Backtesting & Cost Validation
- [ ] Implement `src/risk/` (`0.5%` position sizer, `2.0%` daily loss circuit breaker, exact NSE MIS charges + slippage).
- [ ] Implement `src/strategies/` (Long & Short rules for 15-min ORB+VWAP and VWAP Pullback + Nifty 50 filter).
- [ ] Implement `src/backtesting/` simulator and performance report (Win Rate, Expectancy, Profit Factor, Max Drawdown, Net P&L *after* costs).
- [ ] Tune parameters across out-of-sample months (avoid overfitting).
- **Definition of Done:** Strategy shows positive net expectancy *after* full NSE MIS taxes + `0.03%` slippage, averaging 2–3 trades/day with controlled drawdown.

### Phase 3: Server Deployment & Paper Trading
- [ ] Implement `src/live/` headless FYERS TOTP auto-login (`08:45 AM IST`), scheduled screener (`09:30 AM IST`), and WebSocket monitor.
- [ ] Implement paper-order simulator + SQLite trade journal + Telegram alerts.
- [ ] Deploy to Mumbai Ubuntu VPS (`systemd` / Docker, `Asia/Kolkata` timezone).
- [ ] Run **Paper Trading** live for **10–15 trading days** without manual intervention.
- **Definition of Done:** Zero missed market days, accurate token refresh, Telegram alerts working, paper fills match backtest logic.

### Phase 4: Live Micro-Capital Deployment
- [ ] Switch `TRADING_MODE=live` with small starting capital (1x micro-allocation).
- [ ] Verify real order placement, SL/target orders, `2%` kill-switch, and `3:10 PM` hard square-off.
- [ ] Review weekly slippage vs. backtest assumptions before scaling capital.
- **Definition of Done:** Live execution matches paper behavior with acceptable slippage and zero risk-guardrail breaches.
