"""PromotionProposal: SleeveProposal-shaped advisory record.

Carries the legacy etf_regime SleeveProposal field shape (structure,
regime, strikes, premium, pop, size, rationale) plus the RH order it
maps to. Written to the audit log before every placement.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date as date_type
from typing import Any

from src.sandbox.promotion.manifest import PromotionManifest
from src.sandbox.promotion.rh_types import RHOrder


@dataclass
class PromotionProposal:
    """One advisory promotion proposal for one RHOrder."""

    structure: str  # 'single_leg_option' | 'equity' | 'multi_leg'
    symbol: str
    manifest_hash: str
    tag: str
    rh_order: RHOrder
    regime: str = ""
    strike: float | None = None
    long_strike: float | None = None
    width: float | None = None
    max_loss: float | None = None
    expiration: str = ""
    dte: float = 0.0
    target_delta: float | None = None
    est_delta: float | None = None
    est_premium: float | None = None
    pop: float | None = None
    pop_profit: float | None = None
    size_pct: float = 0.0
    rationale: str = ""
    notes: str = ""
    created: date_type = field(default_factory=date_type.today)

    def to_dict(self) -> dict[str, Any]:
        """JSON-friendly dict (RHOrder flattened)."""
        o = self.rh_order
        return {
            "structure": self.structure, "symbol": self.symbol,
            "manifest_hash": self.manifest_hash, "tag": self.tag,
            "regime": self.regime, "strike": self.strike,
            "long_strike": self.long_strike, "width": self.width,
            "max_loss": self.max_loss, "expiration": self.expiration,
            "dte": self.dte, "target_delta": self.target_delta,
            "est_delta": self.est_delta, "est_premium": self.est_premium,
            "pop": self.pop, "pop_profit": self.pop_profit,
            "size_pct": self.size_pct, "rationale": self.rationale,
            "notes": self.notes, "created": str(self.created),
            "rh_order": {
                "legs": [{"option_id": l.option_id, "side": l.side,
                          "position_effect": l.position_effect,
                          "ratio_quantity": l.ratio_quantity} for l in o.legs],
                "symbol": o.symbol, "side": o.side, "quantity": o.quantity,
                "price": o.price, "direction": o.direction, "type": o.type,
                "time_in_force": o.time_in_force, "ref_id": o.ref_id, "tag": o.tag,
            },
        }


def build_proposal(order: RHOrder, manifest: PromotionManifest, d: date_type) -> PromotionProposal:
    """Shape an RHOrder into a PromotionProposal (structure from legs)."""
    if order.is_equity:
        structure = "equity"
    elif len(order.legs) == 1:
        structure = "single_leg_option"
    else:
        structure = "multi_leg"
    return PromotionProposal(
        structure=structure, symbol=order.symbol or manifest.symbol,
        manifest_hash=manifest.hash, tag=order.tag, rh_order=order,
        rationale=f"{manifest.strategy_cls.__name__} ({manifest.hash}) on {d.isoformat()}",
        created=d,
    )
