"""Configuration management loaded from environment variables (.env)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None


@dataclass(frozen=True)
class Settings:
    """Runtime settings for both local runs and headless server runs."""

    # Runtime mode
    trading_mode: str = "paper"  # "paper" | "live"
    trade_mode: str = "swing"  # "intraday" | "swing"
    run_env: str = "local"  # "local" | "server"

    # Capital protection core (10L capital, 0.5% = 5,000 risk/trade, Swing CNC slot = capital/x)
    total_capital: float = 1_000_000.0
    risk_per_trade_pct: float = 0.005  # 0.5% (INR 500 on 1L)
    max_daily_loss_pct: float = 0.02  # 2.0% (INR 2,000 on 1L -> 4 full SLs)
    max_trades_per_day: int = 3
    max_leverage: float = 1.0
    max_open_positions: int = 20  # Swing CNC max live trades (x); slot capital = total_capital / x
    max_hold_days: int = 120  # Best 750-stock Swing time-stop
    extend_max_hold_r: float = 0.0  # If > 0 (e.g. 5.0), skip TIME_STOP when open R > threshold & adjust SL to -5%
    extend_max_hold_trail: bool = False  # If True, keep trailing -5% SL monotonically on extended winners
    max_new_trades_per_day: int = 0  # Optional daily entry throttle to limit correlated slot shifts (0=Off)
    allow_short_swing: bool = False  # NSE Cash Delivery CNC is Long-Only
    slippage_pct: float = 0.00015  # 0.015% per leg (Limit-assisted NSE MIS/CNC)
    zero_brokerage: bool = False

    # Plug-and-play Screener & Execution Strategy selection (Best 750-stock Swing defaults)
    screener_id: str = "swing_ema200_strength"
    screener_params: dict[str, Any] = field(default_factory=dict)
    strategy_id: str = "swing_ema50_cross"
    strategy_params: dict[str, Any] = field(default_factory=dict)
    sl_method: str = "fixed_pct"
    sl_atr_mult: float = 2.5
    sl_fixed_pct: float = 4.0

    # Optional tweaks
    trail_sl_enabled: bool = False
    trail_sl_mode: str = "profit_lock"
    trail_breakeven_r: float = 0.80
    trail_vwap_r: float = 2.0
    chandelier_atr_mult: float = 2.5
    profit_lock_r: float = 0.25

    entry_cutoff_enabled: bool = False
    entry_cutoff_time: str = "11:30"

    nifty_regime_enabled: bool = False
    nifty_regime_mode: str = "sma_200"
    smallcap_regime_enabled: bool = True
    smallcap_regime_index: str = "smallcap250"  # "smallcap250" | "nifty500"
    smallcap_regime_mode: str = "ema_50"  # "ema_50" | "sma_200" | "ema_200" | "sma_50"
    pit_universe_enabled: bool = False

    breakout_vol_filter_enabled: bool = False
    min_breakout_vol_ratio: float = 1.2

    max_orb_range_enabled: bool = False
    max_orb_range_pct: float = 2.5

    max_consecutive_losses_enabled: bool = False
    max_consecutive_losses: int = 2

    # FYERS API v3 credentials
    fyers_app_id: str = ""
    fyers_secret_id: str = ""
    fyers_redirect_uri: str = "https://127.0.0.1"
    fyers_user_id: str = ""
    fyers_pin: str = ""
    fyers_totp_secret: str = ""

    # Notifications
    telegram_bot_token: str = ""
    telegram_chat_id: str = ""

    # Paths
    base_dir: Path = Path(".")
    data_dir: Path = Path("data_store")
    log_dir: Path = Path("logs")
    reports_dir: Path = Path("reports")

    def optional_guards_dict(self) -> dict[str, Any]:
        """Return optional guard flags & values passed into strategies/engine."""
        return {
            "sl_method": self.sl_method,
            "sl_atr_mult": self.sl_atr_mult,
            "sl_fixed_pct": self.sl_fixed_pct,
            "trail_sl_enabled": self.trail_sl_enabled,
            "trail_sl_mode": self.trail_sl_mode,
            "trail_breakeven_r": self.trail_breakeven_r,
            "trail_vwap_r": self.trail_vwap_r,
            "chandelier_atr_mult": self.chandelier_atr_mult,
            "profit_lock_r": self.profit_lock_r,
            "max_new_trades_per_day": self.max_new_trades_per_day,
            "entry_cutoff_enabled": self.entry_cutoff_enabled,
            "entry_cutoff_time": self.entry_cutoff_time,
            "nifty_regime_enabled": self.nifty_regime_enabled,
            "nifty_regime_mode": self.nifty_regime_mode,
            "smallcap_regime_enabled": self.smallcap_regime_enabled,
            "smallcap_regime_index": self.smallcap_regime_index,
            "smallcap_regime_mode": self.smallcap_regime_mode,
            "breakout_vol_filter_enabled": self.breakout_vol_filter_enabled,
            "min_breakout_vol_ratio": self.min_breakout_vol_ratio,
            "max_orb_range_enabled": self.max_orb_range_enabled,
            "max_orb_range_pct": self.max_orb_range_pct,
            "max_consecutive_losses_enabled": self.max_consecutive_losses_enabled,
            "max_consecutive_losses": self.max_consecutive_losses,
        }


def _env_bool(name: str, default: str = "false") -> bool:
    return os.getenv(name, default).lower() in {"1", "true", "yes"}


def load_settings(env_path: str | Path | None = None) -> Settings:
    """Load settings from .env (if present) and environment variables."""
    if load_dotenv is not None:
        load_dotenv(dotenv_path=env_path)

    base_dir = Path(os.getenv("ALGO_BASE_DIR", ".")).resolve()

    return Settings(
        trading_mode=os.getenv("TRADING_MODE", "paper").lower(),
        trade_mode=os.getenv("TRADE_MODE", "swing").lower(),
        run_env=os.getenv("RUN_ENV", "local").lower(),
        total_capital=float(os.getenv("TOTAL_CAPITAL", "1000000")),
        risk_per_trade_pct=float(os.getenv("RISK_PER_TRADE_PCT", "0.005")),
        max_daily_loss_pct=float(os.getenv("MAX_DAILY_LOSS_PCT", "0.02")),
        max_trades_per_day=int(os.getenv("MAX_TRADES_PER_DAY", "3")),
        max_leverage=float(os.getenv("MAX_LEVERAGE", "1.0")),
        max_open_positions=int(os.getenv("MAX_OPEN_POSITIONS", "20")),
        max_hold_days=int(os.getenv("MAX_HOLD_DAYS", "120")),
        max_new_trades_per_day=int(os.getenv("MAX_NEW_TRADES_PER_DAY", "0")),
        allow_short_swing=_env_bool("ALLOW_SHORT_SWING", "false"),
        slippage_pct=float(os.getenv("SLIPPAGE_PCT", "0.00015")),
        zero_brokerage=_env_bool("ZERO_BROKERAGE", "false"),
        screener_id=os.getenv("SCREENER_ID", "swing_ema200_strength"),
        strategy_id=os.getenv("STRATEGY_ID", "swing_ema50_cross"),
        sl_method=os.getenv("SL_METHOD", "fixed_pct"),
        sl_atr_mult=float(os.getenv("SL_ATR_MULT", "2.5")),
        sl_fixed_pct=float(os.getenv("SL_FIXED_PCT", "4.0")),
        trail_sl_enabled=_env_bool("TRAIL_SL_ENABLED", "false"),
        trail_sl_mode=os.getenv("TRAIL_SL_MODE", "profit_lock"),
        trail_breakeven_r=float(os.getenv("TRAIL_BREAKEVEN_R", "0.80")),
        trail_vwap_r=float(os.getenv("TRAIL_VWAP_R", "2.0")),
        chandelier_atr_mult=float(os.getenv("CHANDELIER_ATR_MULT", "2.5")),
        profit_lock_r=float(os.getenv("PROFIT_LOCK_R", "0.25")),
        entry_cutoff_enabled=_env_bool("ENTRY_CUTOFF_ENABLED", "false"),
        entry_cutoff_time=os.getenv("ENTRY_CUTOFF_TIME", "11:30"),
        nifty_regime_enabled=_env_bool("NIFTY_REGIME_ENABLED", "false"),
        smallcap_regime_enabled=_env_bool("SMALLCAP_REGIME_ENABLED", "true"),
        smallcap_regime_index=os.getenv("SMALLCAP_REGIME_INDEX", "smallcap250"),
        smallcap_regime_mode=os.getenv("SMALLCAP_REGIME_MODE", "ema_50"),
        breakout_vol_filter_enabled=_env_bool("BREAKOUT_VOL_FILTER_ENABLED", "false"),
        min_breakout_vol_ratio=float(os.getenv("MIN_BREAKOUT_VOL_RATIO", "1.2")),
        max_orb_range_enabled=_env_bool("MAX_ORB_RANGE_ENABLED", "false"),
        max_orb_range_pct=float(os.getenv("MAX_ORB_RANGE_PCT", "2.5")),
        max_consecutive_losses_enabled=_env_bool("MAX_CONSECUTIVE_LOSSES_ENABLED", "false"),
        max_consecutive_losses=int(os.getenv("MAX_CONSECUTIVE_LOSSES", "2")),
        fyers_app_id=os.getenv("FYERS_APP_ID", ""),
        fyers_secret_id=os.getenv("FYERS_SECRET_ID", ""),
        fyers_redirect_uri=os.getenv("FYERS_REDIRECT_URI", "https://127.0.0.1"),
        fyers_user_id=os.getenv("FYERS_USER_ID", ""),
        fyers_pin=os.getenv("FYERS_PIN", ""),
        fyers_totp_secret=os.getenv("FYERS_TOTP_SECRET", ""),
        telegram_bot_token=os.getenv("TELEGRAM_BOT_TOKEN", ""),
        telegram_chat_id=os.getenv("TELEGRAM_CHAT_ID", ""),
        base_dir=base_dir,
        data_dir=base_dir / os.getenv("DATA_DIR", "data_store"),
        log_dir=base_dir / os.getenv("LOG_DIR", "logs"),
        reports_dir=base_dir / os.getenv("REPORTS_DIR", "reports"),
    )
