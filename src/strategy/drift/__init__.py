"""Drift strategy — SPYM bear-accumulation tree (advisory engine).

Production port of the unified strategy tree in
``docs/spym_strategy_tree.md`` (design reference:
``src/strategy/notebooks/spym_exploration.ipynb``).

Structure:

* :mod:`~src.strategy.drift.context` — daily bar + indicator snapshot
  (EMA30/200, IBS, regime z via the production ``RegimeEngine``).
* :mod:`~src.strategy.drift.models` — position classes (each carrying its
  own stop / take-profit), ``Proposal``, ``PortfolioState`` with atomic
  JSON persistence.
* :mod:`~src.strategy.drift.nodes` — one class per tree node, strictly
  acyclic; entry tree routes the day, each open position owns an exit tree.
* :mod:`~src.strategy.drift.engine` — daily walk, t+1 fill anchoring,
  proposal application, replay.

Advisory only — the engine proposes; the operator decides and applies
(AGENTS.md: no auto-trading).
"""

from src.strategy.drift.context import Bar, DayContext
from src.strategy.drift.engine import DriftEngine
from src.strategy.drift.models import (
    AccumSharePosition,
    AssignedSharePosition,
    CcOverlayPosition,
    CspPosition,
    NakedCallPosition,
    NormalSharePosition,
    PortfolioState,
    Position,
    Proposal,
    Sleeve,
)

__all__ = [
    "Bar",
    "DayContext",
    "DriftEngine",
    "AccumSharePosition",
    "AssignedSharePosition",
    "CcOverlayPosition",
    "CspPosition",
    "NakedCallPosition",
    "NormalSharePosition",
    "PortfolioState",
    "Position",
    "Proposal",
    "Sleeve",
]