"""Base interface and plugin registry for plug-and-play execution strategies."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal

import pandas as pd

from screeners.base import ParamSpec


@dataclass(frozen=True)
class TradeSignal:
    """Actionable intraday trade setup produced by an execution strategy."""

    symbol: str
    direction: str  # "LONG" | "SHORT"
    strategy: str
    timestamp: datetime
    entry_price: float
    stop_loss: float
    target_price: float
    orb_range_pct: float = 0.0
    vwap_dist_pct: float = 0.0
    breakout_vol_ratio: float = 1.0


class BaseStrategy(ABC):
    """Abstract base class for plug-and-play entry/SL/target execution strategies."""

    id: str
    name: str
    description: str
    mode: Literal["intraday", "swing"] = "intraday"
    # Daily swing strategies use daily bars; intraday_swing strategies use 5m
    # bars for entry/SL/exit while still holding positions overnight.
    engine_kind: Literal["intraday", "daily_swing", "intraday_swing"] = "intraday"
    supports_sl_method: bool = True

    @classmethod
    def param_schema(cls) -> dict[str, ParamSpec]:
        return {}

    @classmethod
    def default_params(cls) -> dict[str, Any]:
        return {k: spec.default for k, spec in cls.param_schema().items()}

    @abstractmethod
    def evaluate_entry(
        self,
        symbol: str,
        day_df: pd.DataFrame,
        bar_idx: int,
        allowed_side: str,
        params: dict[str, Any],
        optional_guards: dict[str, Any] | None = None,
    ) -> TradeSignal | None:
        """Evaluate bar `bar_idx` and return a TradeSignal with strategy-defined SL, or None."""

    def evaluate_exit(
        self,
        symbol: str,
        df: pd.DataFrame,
        bar_idx: int,
        direction: str,
        entry_price: float,
        params: dict[str, Any],
    ) -> str | None:
        """Optional indicator-based exit signal (used by daily swing mean-reversion/trend exits)."""
        return None


_STRATEGY_REGISTRY: dict[str, type[BaseStrategy]] = {}


def register_strategy(cls: type[BaseStrategy]) -> type[BaseStrategy]:
    """Class decorator registering a BaseStrategy subclass in the global catalog."""
    _STRATEGY_REGISTRY[cls.id] = cls
    return cls


def get_strategy(strategy_id: str) -> BaseStrategy:
    """Instantiate a registered execution strategy by ID."""
    cls = _STRATEGY_REGISTRY.get(strategy_id)
    if cls is None:
        raise ValueError(f"Unknown strategy {strategy_id!r}. Available: {sorted(_STRATEGY_REGISTRY)}")
    return cls()


def list_strategies() -> list[dict[str, Any]]:
    """Return catalog metadata for all registered execution strategies."""
    items: list[dict[str, Any]] = []
    for cls in _STRATEGY_REGISTRY.values():
        items.append(
            {
                "id": cls.id,
                "name": cls.name,
                "description": cls.description,
                "mode": getattr(cls, "mode", "intraday"),
                "engine_kind": getattr(cls, "engine_kind", "intraday"),
                "supports_sl_method": getattr(cls, "supports_sl_method", True),
                "params": {
                    k: {
                        "label": spec.label,
                        "type": spec.type,
                        "default": spec.default,
                        "min": spec.min,
                        "max": spec.max,
                        "step": spec.step,
                        "options": spec.options,
                    }
                    for k, spec in cls.param_schema().items()
                },
            }
        )
    return items
