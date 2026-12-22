# 03 — Architecture, Broker & Server Deployment Plan

## 1. Module Separation (`src/`)
To keep **backtesting** and **live trading** strictly decoupled while guaranteeing zero strategy drift:

```text
           ┌──────────────────────┐
           │     src/data/        │  NSE 500 list, FYERS historical API, Parquet cache
           └──────────┬───────────┘
                      │
      ┌───────────────┴───────────────┐
      ▼                               ▼
┌───────────────────┐           ┌───────────────────┐
│  src/strategies/  │◄──────────│    src/risk/      │
│ Screener, ORB,    │           │ 0.5% Sizing, 2%   │
│ VWAP, Regime      │           │ Kill-Switch, Costs│
└─────────┬─────────┘           └─────────┬─────────┘
          │                               │
    ┌─────┴─────────────┐           ┌─────┴─────────────┐
    ▼                   ▼           ▼                   ▼
┌─────────────┐   ┌───────────────────────────────────────┐
│src/backtesting/ │             src/live/                 │
│ Historical Sim  │  TOTP Auth, Scheduler, WebSocket,     │
│ & Metrics       │  Paper/Live Orders, Telegram Alerts   │
└─────────────────┘ └─────────────────────────────────────┘
```

- **`src/backtesting/`** never imports `src/live/`.
- **`src/live/`** never imports `src/backtesting/`.
- Both consume the exact same signal & risk functions from **`src/strategies/`** and **`src/risk/`**.

---

## 2. Broker Selection: FYERS API v3
- **Why FYERS:** Free trading API + free multi-year 1-minute NSE historical data + WebSocket (`fyers-apiv3` SDK).
- **Rate Limits & WebSocket Hygiene:** Because we shortlist **20–30 stocks** at 09:30 AM instead of streaming all 500, we stay comfortably inside FYERS WebSocket symbol limits and REST rate limits.
- **MIS Shorting:** Ensure the pre-market loader checks FYERS' intraday/MIS allowed symbol list before shortlisting any stock for shorting.

---

## 3. Self-Hosted Server Deployment (Mumbai Linux VPS)

### Server Specs & OS
- **Location:** Mumbai (`ap-south-1` / `BLR1` / Vultr Mumbai) for minimal latency to NSE/FYERS and a **Static IPv4** (important for SEBI static-IP algo compliance).
- **Specs:** 2 vCPU, 2–4 GB RAM, Ubuntu 24.04 LTS, timezone set to **`Asia/Kolkata` (IST)**.

### Daily Automated Market Schedule (IST)
| Time (IST) | Job | Action |
| :--- | :--- | :--- |
| **08:45 AM** | `auth_job` | Programmatic FYERS OAuth + `pyotp` TOTP login; refresh daily `access_token`; send Telegram "System Ready" alert. |
| **09:05 AM** | `premarket_job` | Load NSE 500 + MIS list + cached 20-day volume/ATR; verify Nifty 50 feed. |
| **09:30 AM** | `screener_job` | Pull 09:15–09:30 AM 15-min candles; shortlist Top 10–15 Long & Top 10–15 Short stocks; send shortlist to Telegram. |
| **09:30–13:30** | `live_monitor` | Stream WebSocket ticks for shortlisted stocks; aggregate 5-min candles + VWAP; execute entries (respecting 0.5% risk & 2% kill-switch). |
| **13:30–15:10** | `manage_only` | No new entries; manage trailing SLs and targets on open positions. |
| **15:10 PM** | `square_off_job` | Hard market square-off of all remaining open MIS positions. |
| **15:15 PM** | `eod_report` | Log trades to SQLite/Parquet, send EOD P&L summary to Telegram. |

### Process Supervision & Security
- Run the engine as a **`systemd` service** (or Docker Compose with `restart: always`) so it auto-restarts on failure or reboot.
- Store all credentials (`FYERS_APP_ID`, `FYERS_TOTP_SECRET`, `FYERS_PIN`, `TELEGRAM_BOT_TOKEN`) in `.env` (`chmod 600 .env`), never in Git.
- Lock down server with UFW firewall (SSH key-only, no unnecessary open ports).
