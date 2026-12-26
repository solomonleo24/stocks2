"""Synthetic option chain generator.

Builds weekly and monthly expiries on trading days over a fixed strike
grid, prices them with Black-Scholes + a swappable vol model, applies an
intrinsic-value floor (US equity options are American; BS is European),
and wraps mid in a simple spread model:

    half_spread = max($0.02, 2% of mid)

Listed contracts stay priceable until expiry even if the underlying
moves and the strike grid shifts — a per-symbol registry remembers every
contract ever listed.
"""

from __future__ import annotations

from datetime import date as date_type
from datetime import timedelta

from src.sandbox.core.calendar import dte, trading_days
from src.sandbox.core.types import Option, Quote, Right, Stock
from src.sandbox.data.market import MarketData
from src.sandbox.pricing.black_scholes import bs_greeks, intrinsic
from src.sandbox.pricing.vol import VolModel, default_vol_model

# Grid tiers: (max spot, strike step).
_GRID_TIERS = [(25.0, 1.0), (100.0, 2.5), (500.0, 5.0), (float("inf"), 10.0)]

# Chain horizon: weekly expiries within this many days, monthly within.
_WEEKLY_HORIZON_DAYS = 90
_MONTHLY_HORIZON_DAYS = 400

# Moneyness coverage of the strike grid around spot.
_GRID_LOW = 0.60
_GRID_HIGH = 1.40


def strike_step(spot: float) -> float:
    """Fixed strike-grid step for a spot price (tiered by price level)."""
    for max_spot, step in _GRID_TIERS:
        if spot <= max_spot:
            return step
    return 10.0


def spread_half_width(mid: float, multiplier: float = 1.0) -> float:
    """Half bid-ask spread: ``max($0.02, 2% of mid)`` × multiplier.

    Args:
        mid: Quote midpoint.
        multiplier: Stress knob (default 1.0; sweeps use 2.0 for wider).
    """
    return max(0.02, 0.02 * mid) * multiplier


def stock_quote(market: MarketData, d: date_type, half_spread: float = 0.0) -> Quote:
    """Quote for the underlying stock itself (mid = close).

    Default half-spread is zero so hand-calculated buy-and-hold tests
    reconcile exactly; set it to model stock execution friction.

    Args:
        market: Market data for the underlying.
        d: As-of date.
        half_spread: Half bid-ask width in dollars.

    Returns:
        A :class:`Quote` with zero Greeks.
    """
    mid = market.spot(d)
    return Quote(
        bid=mid - half_spread,
        ask=mid + half_spread,
        mid=mid,
        iv=0.0,
        delta=1.0 if mid > 0 else 0.0,
        theta=0.0,
    )


class ChainBuilder:
    """Generates and prices a synthetic option chain for one symbol.

    Attributes:
        symbol: Underlying ticker.
        vol_model: Volatility model used for pricing.
    """

    def __init__(
        self,
        symbol: str,
        market: MarketData,
        vol_model: VolModel | None = None,
        spread_multiplier: float = 1.0,
        monthly_horizon_days: int = 400,
    ) -> None:
        self.symbol = symbol
        self.market = market
        self.vol_model = vol_model or default_vol_model(symbol)
        self.spread_multiplier = spread_multiplier
        self.monthly_horizon_days = monthly_horizon_days
        # Registry of every contract ever listed; kept until expiry even
        # if the strike grid moves away from it.
        self._listed: dict[Option, None] = {}

    # ------------------------------------------------------------------
    # Listing
    # ------------------------------------------------------------------
    def _expiries(self, as_of: date_type) -> list[date_type]:
        """Union of weekly (Friday) and monthly (3rd Friday) expiries.

        Expiries are contract specifications, so they come from the
        calendar — not from available bars — which keeps the chain alive
        on and beyond the last bar. Within the bar range a Friday must
        be a trading day; beyond the last bar, calendar Fridays stand.
        """
        known = set(trading_days(self.market.dates))
        last_bar = max(known) if known else as_of
        out: set[date_type] = set()

        def valid(d: date_type) -> bool:
            return (d <= last_bar and d in known) or d > last_bar

        # Weekly: every Friday within the weekly horizon.
        d = as_of
        while d.weekday() != 4:
            d += timedelta(days=1)
        weekly_end = as_of + timedelta(days=_WEEKLY_HORIZON_DAYS)
        while d <= weekly_end:
            if valid(d):
                out.add(d)
            d += timedelta(days=7)

        # Monthly: third Friday of each month within the monthly horizon.
        monthly_end = as_of + timedelta(days=self.monthly_horizon_days)
        year, month = as_of.year, as_of.month
        while True:
            first = date_type(year, month, 1)
            offset = (4 - first.weekday()) % 7  # days to the first Friday
            third = first + timedelta(days=offset + 14)
            if third > monthly_end:
                break
            if third >= as_of and valid(third):
                out.add(third)
            month += 1
            if month > 12:
                month = 1
                year += 1
        return sorted(out)

    def _strikes(self, spot: float) -> list[float]:
        """Fixed-grid strikes covering [_GRID_LOW, _GRID_HIGH] × spot."""
        step = strike_step(spot)
        lo = int(spot * _GRID_LOW / step) * step
        hi = int(spot * _GRID_HIGH / step + 1) * step
        n = int(round((hi - lo) / step))
        return [round(lo + i * step, 2) for i in range(n + 1)]

    def listings(self, as_of: date_type) -> tuple[Option, ...]:
        """All live contracts on ``as_of``, listing new grid contracts.

        Contracts already listed stay listed until expiry regardless of
        where the grid moves; expired contracts are dropped.

        Args:
            as_of: Listing date.

        Returns:
            Sorted tuple of live :class:`Option` instruments.
        """
        spot = self.market.spot(as_of)
        strikes = self._strikes(spot)
        for expiry in self._expiries(as_of):
            if expiry < as_of:
                continue
            for strike in strikes:
                for right in (Right.CALL, Right.PUT):
                    self._listed.setdefault(Option(self.symbol, expiry, strike, right), None)
        live = tuple(sorted(o for o in self._listed if o.expiry >= as_of))
        self._listed = {o: None for o in live}
        return live

    def chain(self, as_of: date_type, min_dte: int = 1, max_dte: int = 365) -> tuple[Option, ...]:
        """Live contracts with calendar DTE in ``[min_dte, max_dte]``.

        Args:
            as_of: Pricing date.
            min_dte: Minimum calendar days to expiry (inclusive).
            max_dte: Maximum calendar days to expiry (inclusive).

        Returns:
            Sorted tuple of options.
        """
        self.listings(as_of)
        return tuple(
            o for o in self._listed if min_dte <= dte(as_of, o.expiry) <= max_dte
        )

    # ------------------------------------------------------------------
    # Pricing
    # ------------------------------------------------------------------
    def quote(self, option: Option, as_of: date_type) -> Quote:
        """Price one contract: BS + intrinsic floor + spread model.

        The European BS mid is floored at intrinsic value (American
        options never trade below intrinsic), then bid/ask wrap the mid.

        Args:
            option: Contract to price.
            as_of: Pricing date.

        Returns:
            A :class:`Quote`.

        Raises:
            ValueError: On an expired contract.
        """
        days = dte(as_of, option.expiry)
        if days < 0:
            raise ValueError(f"{option} expired on {option.expiry}")
        spot = self.market.spot(as_of)
        tau = max(days, 1) / 365.0  # expiry-day quotes use 1/365 floor
        sigma = self.vol_model.sigma(option, as_of, self.market)
        r = self.market.risk_free_rate(as_of)
        q = self.market.trailing_dividend_yield(as_of)
        greeks = bs_greeks(
            spot, option.strike, r, sigma, tau,
            option_type=option.right.value, q=q,
        )
        mid = max(greeks["price"], intrinsic(spot, option.strike, option.right.value))
        half = spread_half_width(mid, self.spread_multiplier)
        return Quote(
            bid=max(0.0, mid - half),
            ask=mid + half,
            mid=mid,
            iv=sigma,
            delta=greeks["delta"],
            theta=greeks["theta"],
        )

    def quotes(self, as_of: date_type, options: tuple[Option, ...] | None = None) -> dict[Option, Quote]:
        """Quote many contracts at once.

        Args:
            as_of: Pricing date.
            options: Contracts to quote (default: all live listings).

        Returns:
            Mapping of option → quote.
        """
        opts = options if options is not None else self.listings(as_of)
        return {o: self.quote(o, as_of) for o in opts}


def find_strike_by_delta(
    builder: ChainBuilder,
    as_of: date_type,
    right: Right,
    target_delta: float,
    min_dte: int,
    max_dte: int,
) -> tuple[Option, float] | None:
    """Find the listed strike whose |delta| is closest to ``target_delta``.

    Args:
        builder: Chain builder for the underlying.
        as_of: Pricing date.
        right: Call or put side.
        target_delta: Target absolute delta (e.g. 0.30).
        min_dte: DTE window lower bound.
        max_dte: DTE window upper bound.

    Returns:
        ``(option, delta)`` for the best strike, or None when the chain
        is empty.
    """
    best: tuple[Option, float] | None = None
    best_err = float("inf")
    for opt in builder.chain(as_of, min_dte, max_dte):
        if opt.right is not right:
            continue
        q = builder.quote(opt, as_of)
        err = abs(abs(q.delta) - abs(target_delta))
        if err < best_err:
            best_err = err
            best = (opt, q.delta)
    return best