"""Plug-and-play screener registry and built-in screeners."""

from screeners.base import (
    BaseScreener,
    ParamSpec,
    ScreenerCandidate,
    ScreenerSchedule,
    get_screener,
    list_screeners,
    register_screener,
)
from screeners.builtins import (
    AdxTrendMoversScreener,
    LiquidRvolLeadersScreener,
    Nr7CompressionScreener,
    Opening30mRvolScreener,
    OpeningRvolVwapScreener,
    PeriodicMomentumScreener,
    RangeBoundFadeScreener,
    SwingMorningTopGainersScreener,
    TopGapMoversScreener,
)
from screeners.swing_builtins import (
    SwingEmaTrendScreener,
    SwingMomentumLeadersScreener,
    SwingTrendTemplateScreener,
    SwingUptrendOversoldScreener,
)

__all__ = [
    "BaseScreener",
    "ParamSpec",
    "ScreenerCandidate",
    "ScreenerSchedule",
    "OpeningRvolVwapScreener",
    "TopGapMoversScreener",
    "PeriodicMomentumScreener",
    "Nr7CompressionScreener",
    "LiquidRvolLeadersScreener",
    "Opening30mRvolScreener",
    "RangeBoundFadeScreener",
    "SwingMorningTopGainersScreener",
    "AdxTrendMoversScreener",
    "SwingTrendTemplateScreener",
    "SwingUptrendOversoldScreener",
    "SwingEmaTrendScreener",
    "SwingMomentumLeadersScreener",
    "register_screener",
    "get_screener",
    "list_screeners",
]
