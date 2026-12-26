"""Core value types for the sandbox.

Frozen, hashable dataclasses forming the shared vocabulary between the
data layer, pricing, engine and strategies. Only the engine mutates cash
or positions; these types are pure records.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from datetime import date as date_type
from typing import Optional


class Right(str, enum.Enum):
    """Option right: call or put.

    A str-Enum so members are orderable (Option dataclasses sort by
    their fields, including ``right``).
    """

    CALL = "call"
    PUT = "put"

    @property
    def sign(self) -> float:
        """Payoff direction multiplier (+1 call, -1 put)."""
        return 1.0 if self is Right.CALL else -1.0


@dataclass(frozen=True, order=True)
class Stock:
    """A listed equity. Hashable and frozen so it can key positions.

    Attributes:
        symbol: Ticker symbol, e.g. ``"SPY"``.
    """

    symbol: str

    @property
    def multiplier(self) -> int:
        """Contract multiplier (shares per unit)."""
        return 1


@dataclass(frozen=True, order=True)
class Option:
    """A listed option contract. Hashable and frozen.

    Attributes:
        symbol: Underlying ticker.
        expiry: Expiration date.
        strike: Strike price.
        right: Call or put.
    """

    symbol: str
    expiry: date_type
    strike: float
    right: Right

    @property
    def multiplier(self) -> int:
        """Contract multiplier (shares per contract)."""
        return 100

    @property
    def is_call(self) -> bool:
        """True for calls."""
        return self.right is Right.CALL


Instrument = Stock | Option
"""Any tradable instrument: a stock or an option."""


@dataclass(frozen=True)
class Leg:
    """One leg of an order: an instrument with a signed quantity.

    Attributes:
        instrument: The traded instrument.
        qty: Signed contract/share quantity. Negative = short/sell.
    """

    instrument: Instrument
    qty: int

    def __post_init__(self) -> None:
        if self.qty == 0:
            raise ValueError("Leg qty must be non-zero")


@dataclass(frozen=True)
class Order:
    """An all-or-none multi-leg order.

    Attributes:
        legs: Legs to trade together; every leg fills or none does.
        tag: Group identifier so P&L is reported per spread/roll.
        limit: Optional limit price per share (reserved; engine fills at
            market via bid/ask for now).
    """

    legs: tuple[Leg, ...]
    tag: str
    limit: Optional[float] = None

    def __post_init__(self) -> None:
        if not self.legs:
            raise ValueError("Order must have at least one leg")


@dataclass(frozen=True)
class Trade:
    """A grouped set of fills reported as one P&L unit (a spread, roll, etc.).

    Attributes:
        group_id: Order tag tying fills together.
        tag: Human-readable label (usually equals group_id).
    """

    group_id: str
    tag: str


@dataclass(frozen=True)
class Quote:
    """A priceable quote for one instrument at one moment.

    Attributes:
        bid: Best bid (sell here).
        ask: Best ask (buy here).
        mid: Midpoint of bid/ask.
        iv: Implied volatility used (decimal).
        delta: BS delta.
        theta: BS theta per day (decimal, per calendar day).
    """

    bid: float
    ask: float
    mid: float
    iv: float
    delta: float
    theta: float


@dataclass(frozen=True)
class Bar:
    """One end-of-day bar for the underlying.

    Attributes:
        date: Bar date.
        open: Open price (split-adjusted as delivered).
        high: High price.
        low: Low price.
        close: Close price (split-adjusted ``Close``, not ``Adj Close``).
        volume: Traded volume.
        dividend: Cash dividend with this ex-date (0.0 if none).
    """

    date: date_type
    open: float
    high: float
    low: float
    close: float
    volume: float
    dividend: float = 0.0


@dataclass(frozen=True)
class Fill:
    """One executed leg of an order.

    Attributes:
        date: Fill date.
        instrument: Traded instrument.
        qty: Signed filled quantity.
        price: Per-share fill price (already includes spread/slippage).
        commission: Commission charged for this leg.
        tag: Originating order tag.
    """

    date: date_type
    instrument: Instrument
    qty: int
    price: float
    commission: float
    tag: str

    @property
    def cashflow(self) -> float:
        """Cash impact of this fill (negative = debit, positive = credit)."""
        return -self.qty * self.price * self.instrument.multiplier - self.commission


@dataclass(frozen=True)
class RejectedOrder:
    """An order the broker refused, with the reason.

    Attributes:
        date: Date the order was evaluated.
        order: The refused order.
        reason: Human-readable rejection cause.
    """

    date: date_type
    order: Order
    reason: str