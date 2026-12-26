"""PromotionManifest: frozen record binding a validated strategy to a ticker."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import date as date_type
from typing import Any

from src.sandbox.strategies.base import Strategy


@dataclass(frozen=True)
class RiskLimits:
    """Per-manifest caps enforced before any placement."""

    max_contracts_per_order: int = 10
    max_total_contracts: int = 50
    max_single_leg_premium_usd: float = 10_000.0
    allow_multi_leg: bool = False  # Q9: off until account reaches option_level_3
    dry_run: bool = True


@dataclass(frozen=True)
class PromotionManifest:
    """A sandbox-validated strategy ready for live promotion, per ticker.

    Attributes:
        strategy_cls: Strategy class (unmodified sandbox strategy).
        params: Strategy parameters.
        symbol: Ticker.
        validated_window: (start, end) sandbox backtest window.
        final_equity: Sandbox Result final equity.
        risk: Risk caps.
        created: Manifest creation date.
    """

    strategy_cls: type[Strategy]
    params: dict[str, Any]
    symbol: str
    validated_window: tuple[date_type, date_type]
    final_equity: float = 0.0
    risk: RiskLimits = field(default_factory=RiskLimits)
    created: date_type = field(default_factory=date_type.today)

    @property
    def hash(self) -> str:
        """Short stable hash of strategy+params+symbol (for ref_ids)."""
        payload = json.dumps(
            {
                "strategy": self.strategy_cls.__module__ + "." + self.strategy_cls.__name__,
                "params": self.params,
                "symbol": self.symbol,
                "window": [str(d) for d in self.validated_window],
            },
            sort_keys=True, default=str,
        )
        return hashlib.sha256(payload.encode()).hexdigest()[:12]

    def make_strategy(self) -> Strategy:
        """Instantiate a fresh strategy for this ticker."""
        return self.strategy_cls(dict(self.params))

    def to_dict(self) -> dict:
        """JSON-friendly snapshot for the audit store."""
        return {
            "strategy": self.strategy_cls.__module__ + "." + self.strategy_cls.__name__,
            "params": self.params, "symbol": self.symbol,
            "validated_window": [str(d) for d in self.validated_window],
            "final_equity": self.final_equity, "hash": self.hash,
            "risk": {
                "max_contracts_per_order": self.risk.max_contracts_per_order,
                "max_total_contracts": self.risk.max_total_contracts,
                "max_single_leg_premium_usd": self.risk.max_single_leg_premium_usd,
                "allow_multi_leg": self.risk.allow_multi_leg,
                "dry_run": self.risk.dry_run,
            },
            "created": str(self.created),
        }
