"""OrderTranslator: sandbox Order -> RHOrder (pure, unit-testable).

Rules (decisions Q5/Q9):
- side/position_effect from signed qty + fresh live positions.
- limit = net premium (bid for buys, ask for sells, single-leg; net of
  leg mids for multi-leg), type=limit.
- ref_id = sandbox-{manifest_hash}-{order_tag}-{bar_date}.
- Multi-leg opening orders rejected unless manifest allows (option_level_3).
- Risk caps enforced; closing beyond held qty rejected.
"""

from __future__ import annotations

import hashlib
from datetime import date as date_type

from src.sandbox.core.types import Instrument, Leg, Option, Order, Stock
from src.sandbox.promotion.manifest import PromotionManifest
from src.sandbox.promotion.rh_types import LivePosition, RHLeg, RHOrder
from src.sandbox.promotion.sources import LiveQuoteSource


class TranslationError(ValueError):
    """Order cannot be translated safely."""


def _ref_id(manifest: PromotionManifest, tag: str, d: date_type) -> str:
    raw = f"sandbox-{manifest.hash}-{tag}-{d.isoformat()}"
    return raw if len(raw.encode()) <= 256 else hashlib.sha256(raw.encode()).hexdigest()


def _leg_side_effect(qty: int, held: int) -> tuple[str, str]:
    """(side, position_effect) for a signed qty given current holding."""
    if qty > 0:
        return ("buy", "close" if held < 0 else "open")
    return ("sell", "close" if held > 0 else "open")


def translate(
    order: Order,
    manifest: PromotionManifest,
    quote_source: LiveQuoteSource,
    live_positions: list[LivePosition],
    d: date_type,
) -> RHOrder:
    """Translate one Order. Raises TranslationError on unsafe shapes."""
    if not order.legs:
        raise TranslationError("empty order")
    if len(order.legs) > 1 and not manifest.risk.allow_multi_leg:
        raise TranslationError(
            "multi-leg order rejected: manifest allow_multi_leg=False "
            "(account not option_level_3 yet; Q9)"
        )
    if len(order.legs) > 1 and any(isinstance(l.instrument, Stock) for l in order.legs):
        raise TranslationError("combo (stock+option) orders not supported")

    held: dict[str, int] = {}
    for p in live_positions:
        held[p.instrument_key] = held.get(p.instrument_key, 0) + p.qty

    total_qty = sum(abs(l.qty) for l in order.legs)
    if total_qty > manifest.risk.max_contracts_per_order:
        raise TranslationError(f"order exceeds max_contracts_per_order={manifest.risk.max_contracts_per_order}")

    if len(order.legs) == 1 and isinstance(order.legs[0].instrument, Stock):
        leg = order.legs[0]
        if abs(leg.qty) > manifest.risk.max_contracts_per_order:
            raise TranslationError("equity qty exceeds cap")
        q = quote_source.quote(leg.instrument, d)
        price = q.ask if leg.qty > 0 else q.bid
        if leg.qty < 0 and held.get(leg.instrument.symbol, 0) < abs(leg.qty):
            raise TranslationError("equity sell exceeds live position")
        return RHOrder(
            symbol=leg.instrument.symbol, side="buy" if leg.qty > 0 else "sell",
            quantity=str(abs(leg.qty)), price=f"{price:.4f}",
            ref_id=_ref_id(manifest, order.tag, d), tag=order.tag,
        )

    rh_legs: list[RHLeg] = []
    net = 0.0
    for leg in order.legs:
        if not isinstance(leg.instrument, Option):
            raise TranslationError("unsupported instrument type")
        oid = quote_source.resolve(leg.instrument)
        h = held.get(oid, 0)
        if _leg_side_effect(leg.qty, h)[1] == "close" and abs(leg.qty) > abs(h):
            raise TranslationError(f"closing qty {leg.qty} exceeds live holding {h} for {leg.instrument}")
        side, effect = _leg_side_effect(leg.qty, h)
        q = quote_source.quote(leg.instrument, d)
        # Single-leg: price at the executable edge (ask to buy, bid to sell).
        # Multi-leg: net of mids (RH net premium), direction carries the sign.
        edge = q.ask if leg.qty > 0 else q.bid
        net += -leg.qty * (edge if len(order.legs) == 1 else q.mid)  # cash received +
        rh_legs.append(RHLeg(option_id=oid, side=side, position_effect=effect, ratio_quantity=1))

    if manifest.risk.max_single_leg_premium_usd and len(rh_legs) == 1:
        if abs(net) * 100 > manifest.risk.max_single_leg_premium_usd:
            raise TranslationError("single-leg premium exceeds cap")
    direction = None
    if len(rh_legs) > 1:
        direction = "credit" if net > 0 else "debit"
    qty = min(abs(l.qty) for l in order.legs)
    # RH price is per contract (single) / per strategy unit (multi-leg).
    per_unit = net / qty if qty else net
    return RHOrder(
        legs=tuple(rh_legs), quantity=str(qty),
        price=f"{abs(per_unit):.4f}", direction=direction,
        ref_id=_ref_id(manifest, order.tag, d), tag=order.tag,
    )
