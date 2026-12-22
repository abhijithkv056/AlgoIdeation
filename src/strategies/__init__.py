"""Plug-and-play execution strategies registry and built-in strategies."""

from strategies.base import (
    BaseStrategy,
    TradeSignal,
    get_strategy,
    list_strategies,
    register_strategy,
)
from strategies.builtins import (
    BollingerRsiReversionStrategy,
    Nr7PrevDayBreakoutStrategy,
    OrbAtrBreakoutStrategy,
    OrbRetestStrategy,
    OrbVwapBreakoutStrategy,
    SupertrendAdxInsideBarStrategy,
    SupertrendAdxTrendStrategy,
    SwingMorningTopGainerHoldStrategy,
    VwapPullbackStrategy,
    VwapRsiConfluenceStrategy,
)
from strategies.swing_builtins import (
    Swing20dBreakoutStrategy,
    SwingEmaPullbackStrategy,
    SwingRsi2ReversionStrategy,
    SwingSupertrendAdxStrategy,
    SwingVcpContractionStrategy,
    SwingVcpV2Strategy,
    SwingVcpV3Strategy,
    SwingVcpV4DualStrategy,
    SwingVcpV5Strategy,
)

__all__ = [
    "BaseStrategy",
    "TradeSignal",
    "OrbVwapBreakoutStrategy",
    "VwapPullbackStrategy",
    "OrbAtrBreakoutStrategy",
    "Nr7PrevDayBreakoutStrategy",
    "OrbRetestStrategy",
    "VwapRsiConfluenceStrategy",
    "BollingerRsiReversionStrategy",
    "SupertrendAdxInsideBarStrategy",
    "SupertrendAdxTrendStrategy",
    "SwingMorningTopGainerHoldStrategy",
    "Swing20dBreakoutStrategy",
    "SwingRsi2ReversionStrategy",
    "SwingEmaPullbackStrategy",
    "SwingSupertrendAdxStrategy",
    "SwingVcpContractionStrategy",
    "SwingVcpV2Strategy",
    "SwingVcpV3Strategy",
    "SwingVcpV4DualStrategy",
    "SwingVcpV5Strategy",
    "register_strategy",
    "get_strategy",
    "list_strategies",
]
