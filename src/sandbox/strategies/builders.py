"""Order builders: pick strikes by delta and assemble spread orders.

Builders are pure functions of the context — they select strikes from
the chain and return :class:`Order`s. Roll and exit rules stay in the
strategies.
"""

from __future__ import annotations

from src.sandbox.core.types import Leg, Order, Option, Right
from src.sandbox.pricing.chain import ChainBuilder, find_strike_by_delta


def put_credit_spread(
    chain: ChainBuilder,
    as_of,
    *,
    short_delta: float = 0.30,
    width: float | None = None,
    contracts: int = 1,
    min_dte: int = 25,
    max_dte: int = 45,
    tag: str = "pcs",
) -> Order | None:
    """Build a put credit spread: short put at target delta, long put one
    grid step (or ``width``) lower.

    Args:
        chain: Chain builder for the underlying.
        as_of: Pricing date.
        short_delta: Target absolute delta for the short put (default 0.30).
        width: Spread width in dollars; defaults to one strike-grid step.
        contracts: Number of spreads.
        min_dte: DTE window lower bound for the short strike search.
        max_dte: DTE window upper bound.
        tag: Order tag (P&L grouping).

    Returns:
        The all-or-none spread order, or None when no strike matches.
    """
    found = find_strike_by_delta(chain, as_of, Right.PUT, short_delta, min_dte, max_dte)
    if found is None:
        return None
    short_opt, _ = found
    if width is None:
        from src.sandbox.pricing.chain import strike_step

        width = strike_step(chain.market.spot(as_of))
    long_strike = round(short_opt.strike - width, 2)
    long_opt = Option(short_opt.symbol, short_opt.expiry, long_strike, Right.PUT)
    return Order(
        legs=(
            Leg(short_opt, -contracts),
            Leg(long_opt, contracts),
        ),
        tag=tag,
    )


def pmcc_entry(
    chain: ChainBuilder,
    as_of,
    *,
    long_delta: float = 0.80,
    short_delta: float = 0.30,
    long_min_dte: int = 180,
    long_max_dte: int = 500,
    short_min_dte: int = 20,
    short_max_dte: int = 45,
    contracts: int = 1,
    tag: str = "pmcc",
) -> Order | None:
    """Build a PMCC entry: buy a deep-ITM long call, sell an OTM short call.

    The short call expiry must be <= the long call expiry (covered by
    the engine's collateral rule only when expiry is equal or later for
    the *long*; here the short is the near-dated leg by construction).

    Args:
        chain: Chain builder for the underlying.
        as_of: Pricing date.
        long_delta: Target delta for the long LEAPS call.
        short_delta: Target delta for the short call.
        long_min_dte: LEAPS DTE window lower bound.
        long_max_dte: LEAPS DTE window upper bound.
        short_min_dte: Short call DTE window lower bound.
        short_max_dte: Short call DTE window upper bound.
        contracts: Number of pairs.
        tag: Order tag.

    Returns:
        The all-or-none entry order, or None when either leg is missing.
    """
    long_found = find_strike_by_delta(chain, as_of, Right.CALL, long_delta, long_min_dte, long_max_dte)
    short_found = find_strike_by_delta(chain, as_of, Right.CALL, short_delta, short_min_dte, short_max_dte)
    if long_found is None or short_found is None:
        return None
    long_opt, _ = long_found
    short_opt, _ = short_found
    if short_opt.expiry > long_opt.expiry:
        return None  # never sell a call expiring after the long call
    return Order(
        legs=(
            Leg(long_opt, contracts),
            Leg(short_opt, -contracts),
        ),
        tag=tag,
    )