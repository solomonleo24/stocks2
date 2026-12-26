"""Order builders: pick strikes by delta and assemble spread orders.

Builders are pure functions of the context — they select strikes from
the chain and return :class:`Order`s. Roll and exit rules stay in the
strategies.
"""

from __future__ import annotations

from src.sandbox.core.types import Leg, Order, Option, Right
from src.sandbox.pricing.chain import ChainBuilder, find_strike_by_delta, strike_step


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


def strike_by_band(
    chain: ChainBuilder,
    as_of,
    band_price: float,
    right: Right = Right.PUT,
    min_dte: int = 1,
    max_dte: int = 365,
) -> Option | None:
    """Pick the listed strike nearest a band price.

    Regime strategies select strikes by regression-band level (e.g.
    the -1.5σ band), not by delta. This finds the listed contract whose
    strike is closest to ``band_price`` within the DTE window.

    Args:
        chain: Chain builder for the underlying.
        as_of: Pricing date.
        band_price: Target price level for the strike.
        right: Put or call side (default puts).
        min_dte: DTE window lower bound.
        max_dte: DTE window upper bound.

    Returns:
        The nearest listed option, or None when the chain is empty.
    """
    best: Option | None = None
    best_err = float("inf")
    for opt in chain.chain(as_of, min_dte, max_dte):
        if opt.right is not right:
            continue
        err = abs(opt.strike - band_price)
        if err < best_err:
            best_err = err
            best = opt
    return best


def spread_from_bands(
    chain: ChainBuilder,
    as_of,
    short_band: float,
    long_band: float,
    *,
    contracts: int = 1,
    min_dte: int = 25,
    max_dte: int = 45,
    tag: str = "pcs",
) -> Order | None:
    """Build a put credit spread with strikes snapped to regime bands.

    Short strike snaps to ``short_band``, long strike to ``long_band``
    (both nearest listed strikes). The long must sit below the short.

    Args:
        chain: Chain builder for the underlying.
        as_of: Pricing date.
        short_band: Price level of the short-strike band (higher).
        long_band: Price level of the long-strike band (lower).
        contracts: Number of spreads.
        min_dte: DTE window lower bound.
        max_dte: DTE window upper bound.
        tag: Order tag.

    Returns:
        The all-or-none spread order, or None when a leg is missing or
        the bands collapse onto one strike.
    """
    short_opt = strike_by_band(chain, as_of, short_band, Right.PUT, min_dte, max_dte)
    long_opt = strike_by_band(chain, as_of, long_band, Right.PUT, min_dte, max_dte)
    if short_opt is None or long_opt is None:
        return None
    if long_opt.strike >= short_opt.strike:
        return None  # bands collapsed onto one strike — no spread
    return Order(
        legs=(
            Leg(short_opt, -contracts),
            Leg(long_opt, contracts),
        ),
        tag=tag,
    )


def atr_contracts(
    equity: float,
    atr_value: float,
    *,
    risk_pct: float = 0.02,
    cap_pct: float = 0.20,
    premium_per_share: float = 0.0,
    multiplier: int = 100,
) -> int:
    """ATR-based position sizing: 2% risk, 2×ATR stop, portfolio cap.

    Risk per contract = 2×ATR × multiplier (the stop distance). The
    notional cap limits contracts to ``cap_pct`` of equity at the given
    premium.

    Args:
        equity: Current portfolio equity.
        atr_value: Current ATR of the underlying.
        risk_pct: Fraction of equity risked per trade (default 2%).
        cap_pct: Maximum fraction of equity deployed (default 20%).
        premium_per_share: Entry premium per share (for the cap; 0
            skips the cap).
        multiplier: Contract multiplier (default 100).

    Returns:
        Contract count (>= 0); 0 when inputs don't support a trade.
    """
    if equity <= 0 or atr_value <= 0:
        return 0
    risk_amount = equity * risk_pct
    stop_distance = 2.0 * atr_value
    risk_contracts = int(risk_amount / (stop_distance * multiplier))
    if premium_per_share > 0:
        cap_contracts = int((equity * cap_pct) / (premium_per_share * multiplier))
        risk_contracts = min(risk_contracts, cap_contracts)
    return max(risk_contracts, 0)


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