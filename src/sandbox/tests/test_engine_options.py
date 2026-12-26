"""Acceptance: single options — fills, expiry and assignment reconcile to
the cent.

These tests drive the broker and lifecycle directly with exact quotes,
so every dollar is hand-computable (no BS pricing in the loop).
"""

from __future__ import annotations

from datetime import date

import pytest

from src.sandbox.core.types import Fill, Leg, Option, Order, Quote, Right, Stock
from src.sandbox.engine.broker import Broker, BrokerConfig
from src.sandbox.engine.lifecycle import Lifecycle
from src.sandbox.engine.portfolio import Portfolio
from src.sandbox.tests.conftest import business_days, make_market

EXPIRY = date(2024, 3, 15)  # a Friday
CALL = Option("TEST", EXPIRY, 100.0, Right.CALL)
PUT = Option("TEST", EXPIRY, 90.0, Right.PUT)


def _quote(mid: float) -> Quote:
    """A symmetric quote around ``mid`` with a fixed half-spread."""
    half = 0.05
    return Quote(bid=mid - half, ask=mid + half, mid=mid, iv=0.2, delta=0.5, theta=0.0)


def _market(spot_by_date: dict[date, float]) -> tuple:
    """Market with explicit closes; dividends default to zero."""
    days = sorted(spot_by_date)
    return make_market([(d, spot_by_date[d]) for d in days], start=days[0], end=days[-1])


# ----------------------------------------------------------------------
# Fills
# ----------------------------------------------------------------------
def test_option_buy_fills_at_ask_plus_commission() -> None:
    """Buy 1 call at ask 1.05: cash out = 105 + 0.65 commission."""
    portfolio = Portfolio(cash=1_000.0)
    broker = Broker(portfolio, BrokerConfig(option_commission_per_contract=0.65))
    fills, rejected = broker.fill(
        [Order(legs=(Leg(CALL, 1),), tag="buy")], date(2024, 2, 15), lambda i: _quote(1.00)
    )
    assert not rejected
    assert fills[0].price == pytest.approx(1.05)
    assert portfolio.cash == pytest.approx(1_000.0 - 105.0 - 0.65)
    assert portfolio.positions[CALL] == 1


def test_option_sell_fills_at_bid_minus_commission() -> None:
    """Sell 2 puts at bid 1.95: cash in = 2×195 − 1.30 commission.

    Naked short puts collateralize at strike×100, so the account starts
    with enough cash to lock that collateral.
    """
    portfolio = Portfolio(cash=20_000.0)
    broker = Broker(portfolio)
    broker.fill(
        [Order(legs=(Leg(PUT, -2),), tag="sell")], date(2024, 2, 15), lambda i: _quote(2.00)
    )
    assert portfolio.cash == pytest.approx(20_000.0 + 2 * 1.95 * 100 - 1.30)
    assert portfolio.positions[PUT] == -2


def test_slippage_moves_price_adversely() -> None:
    """Buys pay slippage above ask; sells receive it below bid."""
    portfolio = Portfolio(cash=10_000.0)
    broker = Broker(portfolio, BrokerConfig(slippage=0.01, option_commission_per_contract=0.0))
    broker.fill([Order(legs=(Leg(CALL, 1),), tag="b")], date(2024, 2, 15), lambda i: _quote(1.00))
    assert portfolio.cash == pytest.approx(10_000.0 - 1.05 * 1.01 * 100)

    portfolio2 = Portfolio(cash=20_000.0)  # funds the naked-call collateral
    broker2 = Broker(portfolio2, BrokerConfig(slippage=0.01, option_commission_per_contract=0.0))
    broker2.fill([Order(legs=(Leg(CALL, -1),), tag="s")], date(2024, 2, 15), lambda i: _quote(1.00))
    assert portfolio2.cash == pytest.approx(20_000.0 + 0.95 * 100 * 0.99)


# ----------------------------------------------------------------------
# Expiry
# ----------------------------------------------------------------------
def test_long_call_itm_exercise_reconciles() -> None:
    """Exercise: pay strike×100, receive 100 shares, option gone."""
    market = _market({date(2024, 3, 15): 110.0})
    portfolio = Portfolio(cash=20_000.0)
    portfolio.positions[CALL] = 1
    lc = Lifecycle(portfolio, market, option_mid=lambda o, d: 0.0)
    lc.expirations(EXPIRY)
    assert portfolio.cash == pytest.approx(20_000.0 - 100.0 * 100)
    assert portfolio.positions[Stock("TEST")] == 100
    assert CALL not in portfolio.positions


def test_long_call_exercise_cash_settles_when_unfunded() -> None:
    """Without cash to exercise, the long call cash-settles at intrinsic."""
    market = _market({date(2024, 3, 15): 110.0})
    portfolio = Portfolio(cash=1_000.0)  # cannot fund 100×100 strike
    portfolio.positions[CALL] = 1
    lc = Lifecycle(portfolio, market, option_mid=lambda o, d: 0.0)
    lc.expirations(EXPIRY)
    assert portfolio.cash == pytest.approx(1_000.0 + 10.0 * 100)  # intrinsic credit
    assert CALL not in portfolio.positions
    assert Stock("TEST") not in portfolio.positions


def test_short_put_itm_assignment_reconciles() -> None:
    """Assignment: buy shares at strike; cash out = strike×100×qty."""
    market = _market({date(2024, 3, 15): 80.0})
    portfolio = Portfolio(cash=20_000.0)
    portfolio.positions[PUT] = -2
    lc = Lifecycle(portfolio, market, option_mid=lambda o, d: 0.0)
    lc.expirations(EXPIRY)
    assert portfolio.cash == pytest.approx(20_000.0 - 90.0 * 100 * 2)
    assert portfolio.positions[Stock("TEST")] == 200
    assert PUT not in portfolio.positions


def test_otm_option_expires_worthless() -> None:
    """OTM at expiry: no cash movement, position dropped."""
    market = _market({date(2024, 3, 15): 105.0})
    portfolio = Portfolio(cash=1_000.0)
    portfolio.positions[PUT] = -1  # put struck 90, spot 105 → OTM
    lc = Lifecycle(portfolio, market, option_mid=lambda o, d: 0.0)
    lc.expirations(EXPIRY)
    assert portfolio.cash == pytest.approx(1_000.0)
    assert PUT not in portfolio.positions


# ----------------------------------------------------------------------
# Dividends and early assignment
# ----------------------------------------------------------------------
def test_dividend_credited_to_long_stock() -> None:
    """Long holders receive div×qty as cash on the ex-date."""
    ex = date(2024, 2, 20)
    market = _market({date(2024, 2, 19): 100.0, ex: 99.0})
    market._ohlcv.loc[ex, "Dividends"] = 0.75
    portfolio = Portfolio(cash=0.0)
    portfolio.positions[Stock("TEST")] = 100
    lc = Lifecycle(portfolio, market, option_mid=lambda o, d: 0.0)
    lc.dividends(ex)
    assert portfolio.cash == pytest.approx(75.0)


def test_early_assignment_when_dividend_exceeds_time_value() -> None:
    """Short call assigned pre-expiry; long call kept (PMCC rule)."""
    ex = date(2024, 2, 20)
    spot = 105.0
    market = _market({ex: spot})
    market._ohlcv.loc[ex, "Dividends"] = 2.00
    short_call = Option("TEST", EXPIRY, 100.0, Right.CALL)
    long_call = Option("TEST", date(2024, 9, 20), 95.0, Right.CALL)

    portfolio = Portfolio(cash=0.0)
    portfolio.positions[short_call] = -1
    portfolio.positions[long_call] = 1

    # Time value = mid − intrinsic = 1.00 − 5.00 → 0 after floor, but the
    # option_mid stub returns 3.00 so time value = 3.00 − 5.00 → 0 < div.
    lc = Lifecycle(portfolio, market, option_mid=lambda o, d: 3.00)
    lc.early_assignment(ex)

    # Assigned: buy 100 shares at market (105), deliver at strike (100).
    # Net cash = (100 − 105) × 100 = −500. Long call untouched.
    assert portfolio.cash == pytest.approx(-500.0)
    assert short_call not in portfolio.positions
    assert portfolio.positions[long_call] == 1
    assert Stock("TEST") not in portfolio.positions  # bought and delivered


def test_no_early_assignment_when_time_value_exceeds_dividend() -> None:
    """With enough time value, the short call survives."""
    ex = date(2024, 2, 20)
    market = _market({ex: 105.0})
    market._ohlcv.loc[ex, "Dividends"] = 0.50
    short_call = Option("TEST", EXPIRY, 100.0, Right.CALL)
    portfolio = Portfolio(cash=0.0)
    portfolio.positions[short_call] = -1
    # Time value 4.00 > dividend 0.50 → no assignment.
    lc = Lifecycle(portfolio, market, option_mid=lambda o, d: 9.00)  # 9 − 5 intrinsic
    lc.early_assignment(ex)
    assert portfolio.positions[short_call] == -1
    assert portfolio.cash == pytest.approx(0.0)