# AlgoIdeation — NSE 500 Intraday Algo Trading System

A modular, capital-protection-first algorithmic trading system for **NSE Equity Intraday (MIS)** built on **FYERS API v3**, designed to run headlessly on a self-hosted Linux server.

> **Guiding Philosophy:** *Ship fast — tangible, tested results over perfection.*

---

## Core Objectives
1. **Capital Protection First:** `0.5%` risk per trade, `2.0%` max daily loss kill-switch, and realistic NSE statutory cost + slippage modeling.
2. **2–3 Quality Trades/Day:** Scheduled pre-market & opening-range screeners filter **NSE 500** down to 20–30 high-RVOL MIS-eligible stocks for live WebSocket monitoring.
3. **Dual-Side Playbook:** Symmetric **Long (Buying)** and **Short (Shorting)** setups aligned with Nifty 50 market regime.
4. **Strict Separation of Concerns:** `data`, `strategies`, `risk`, `backtesting`, and `live` live in isolated modules so backtest logic and live execution share the exact same strategy/risk core without coupling.

---

## Repository Structure

```text
AlgoIdeation/
├── docs/                               # Plans, strategy research, goal sheet & risk math
│   ├── 01-strategy-research.md         # NSE 500 screener + Long/Short ORB & VWAP playbooks
│   ├── 02-goal-sheet.md                # Phased milestone tracker & your setup checklist
│   ├── 03-architecture-and-broker-plan.md # FYERS API v3, server deployment & module design
│   └── 04-risk-and-costs.md            # 0.5%/2% risk rules & NSE MIS statutory charges
├── src/
│   ├── common/                         # Config, IST time utils, logging, Telegram alerts
│   ├── data/                           # NSE 500 list, FYERS historical fetcher & local cache
│   ├── strategies/                     # Screener + Long/Short signals (shared by backtest & live)
│   ├── risk/                           # Position sizing (0.5%), 2% kill-switch, NSE cost model
│   ├── backtesting/                    # Isolated backtest engine, metrics & trade reports
│   └── live/                           # Isolated live/paper engine (TOTP auth, WS, orders)
├── scripts/                            # CLI entrypoints (fetch_data, run_backtest, run_live)
├── tests/                              # Unit tests for risk, costs, and strategy rules
├── deploy/                             # Server deployment templates (systemd / Docker)
├── .env.example                        # Secrets template (FYERS & Telegram)
├── .gitignore
└── pyproject.toml
```

---

## Documentation Index
- **[01 - Strategy Research](docs/01-strategy-research.md)** — Scheduled screener, MIS-eligibility, Nifty 50 regime filter, and Long/Short setups.
- **[02 - Goal Sheet](docs/02-goal-sheet.md)** — Phase 0–4 roadmap, Definition of Done, and **User Action Items**.
- **[03 - Architecture & Broker Plan](docs/03-architecture-and-broker-plan.md)** — FYERS API v3 headless TOTP auth, Screener → WebSocket Monitor, and Mumbai VPS deployment.
- **[04 - Risk & Costs](docs/04-risk-and-costs.md)** — Position sizing formula, 2% daily circuit breaker, and exact NSE MIS charges.
