"""The strategy interface.

Strategies are order emitters: ``on_bar`` receives a read-only context
and returns the orders to place (they fill at the *next* close). Roll
and exit rules live in the strategy; strike selection is delegated to
the builders in :mod:`src.sandbox.strategies.builders`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from src.sandbox.core.types import Order


class Strategy(ABC):
    """Base class for sandbox strategies.

    Subclasses take a params dict and implement :meth:`on_bar`. They may
    import ``core``, the builders and the read-only context — nothing
    else. Only the engine changes cash or positions.
    """

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        """Store parameters.

        Args:
            params: Strategy parameters (strategy-specific).
        """
        self.params: dict[str, Any] = params or {}

    @abstractmethod
    def on_bar(self, ctx: Any) -> list[Order]:
        """Decide today's orders.

        Args:
            ctx: Read-only :class:`src.sandbox.engine.harness.Context`
                with ``date``, ``history``, ``chain()``, ``quote()`` and
                the read-only portfolio.

        Returns:
            Orders to place (filled at the next close); empty to stand aside.
        """