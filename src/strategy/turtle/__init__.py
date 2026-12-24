"""Turtle strategy package — classic Turtle money management (advisory).

Backtested entry/exit signals live in :mod:`src.signals.turtle`,
:mod:`src.signals.turtle_trend`, and :mod:`src.signals.turtle_ema_gate`;
this package adds the classic sizing / stop layer and the ADX regime
machine the equity engine cannot express (ATR-based unit sizing, 2N
stops, Wilder ADX chop/trend regimes) as an advisory CLI — see
``.agents/skills/turtle/SKILL.md``.
"""

from src.strategy.turtle.planner import (
    REGIME_CHOP,
    REGIME_NEUTRAL,
    REGIME_TREND,
    TRADE_BREAKOUT,
    TRADE_CHANNEL,
    BreakoutRecord,
    TickerProposal,
    TurtleConfig,
    TurtlePlanner,
    classify_regime,
)

__all__ = [
    "REGIME_CHOP",
    "REGIME_NEUTRAL",
    "REGIME_TREND",
    "TRADE_BREAKOUT",
    "TRADE_CHANNEL",
    "BreakoutRecord",
    "TickerProposal",
    "TurtleConfig",
    "TurtlePlanner",
    "classify_regime",
]