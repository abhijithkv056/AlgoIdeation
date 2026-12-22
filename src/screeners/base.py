"""Base interfaces, schedule definition, and plugin registry for plug-and-play screeners."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import date, time
from typing import Any, Literal

import pandas as pd


@dataclass(frozen=True)
class ParamSpec:
    """Metadata describing a configurable parameter for dynamic UI rendering."""

    label: str
    type: Literal["number", "integer", "boolean", "select"]
    default: Any
    min: float | None = None
    max: float | None = None
    step: float | None = None
    options: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class ScreenerSchedule:
    """Defines when and how often a screener runs during the NSE intraday session."""

    run_time: str = "09:30"  # HH:MM IST
    frequency: Literal["once_daily", "interval"] = "once_daily"
    interval_minutes: int = 30
    end_time: str = "13:00"  # Used when frequency == "interval"


@dataclass(frozen=True)
class ScreenerCandidate:
    """Shortlisted stock with opening/scan metrics."""

    symbol: str
    side: str  # "LONG" | "SHORT"
    rvol: float
    gap_pct: float
    orb_volume: float
    last_close: float
    vwap: float


class BaseScreener(ABC):
    """Abstract base class for all plug-and-play NSE stock screeners."""

    id: str
    name: str
    description: str
    mode: Literal["intraday", "swing"] = "intraday"
    # Most swing screeners consume end-of-day candles. A swing setup that
    # makes an intraday entry can opt into the overnight 5m engine instead.
    engine_kind: Literal["intraday", "daily_swing", "intraday_swing"] = "intraday"
    default_schedule: ScreenerSchedule = ScreenerSchedule()

    @classmethod
    def param_schema(cls) -> dict[str, ParamSpec]:
        """Return parameter metadata used by API & UI to render controls."""
        return {}

    @classmethod
    def default_params(cls) -> dict[str, Any]:
        return {k: spec.default for k, spec in cls.param_schema().items()}

    @abstractmethod
    def screen(
        self,
        candles_by_symbol: dict[str, pd.DataFrame],
        trade_date: date,
        as_of_time: time,
        mis_eligible: set[str] | None,
        params: dict[str, Any],
    ) -> tuple[list[ScreenerCandidate], list[ScreenerCandidate]]:
        """Return (long_candidates, short_candidates) ranked by conviction."""


_SCREENER_REGISTRY: dict[str, type[BaseScreener]] = {}


def register_screener(cls: type[BaseScreener]) -> type[BaseScreener]:
    """Class decorator registering a BaseScreener subclass in the global catalog."""
    _SCREENER_REGISTRY[cls.id] = cls
    return cls


def get_screener(screener_id: str) -> BaseScreener:
    """Instantiate a registered screener by ID."""
    cls = _SCREENER_REGISTRY.get(screener_id)
    if cls is None:
        raise ValueError(f"Unknown screener {screener_id!r}. Available: {sorted(_SCREENER_REGISTRY)}")
    return cls()


def list_screeners() -> list[dict[str, Any]]:
    """Return catalog metadata for all registered screeners."""
    items: list[dict[str, Any]] = []
    for cls in _SCREENER_REGISTRY.values():
        sched = cls.default_schedule
        items.append(
            {
                "id": cls.id,
                "name": cls.name,
                "description": cls.description,
                "mode": getattr(cls, "mode", "intraday"),
                "engine_kind": getattr(cls, "engine_kind", "intraday"),
                "schedule": {
                    "run_time": sched.run_time,
                    "frequency": sched.frequency,
                    "interval_minutes": sched.interval_minutes,
                    "end_time": sched.end_time,
                },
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
