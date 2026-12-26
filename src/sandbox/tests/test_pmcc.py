"""Acceptance: PMCC rolls and short-call assignment are correct.

Checks:
- Entry buys a deep-ITM long call and sells an OTM short call.
- The short call rolls when DTE hits the roll threshold (close + fresh
  sell orders appear in the log).
- An ITM short call at expiry is assigned: shares bought at market to
  deliver, strike received, long call kept (PMCC rule).
"""

from __future__ import annotations

from datetime import date

import pytest

from src.sandbox.core.types import Option, Right, Stock
from src.sandbox.engine.broker import BrokerConfig
from src.sandbox.engine.harness import SandboxConfig, run_sandbox
from src.sandbox.strategies.pmcc import PmccStrategy
from src.sandbox.tests.conftest import business_days, make_market


def _market(prices: list[float]):
    """Market over consecutive business days."""
    days = business_days(date(2024, 1, 1), len(prices))
    market = make_market([(d, p) for d, p in zip(days, prices)], start=days[0], end=days[-1])
    return market, days


def test_pmcc_entry_has_long_and_short_call() -> None:
    """Entry order: +1 long call, -1 short call, short expiry <= long."""
    market, days = _market([100.0 + i for i in range(30)])
    config = SandboxConfig(
        symbol="TEST", start=days[0], end=days[-1], initial_cash=100_000.0, market=market,
        broker=BrokerConfig(),
    )
    result = run_sandbox(config, PmccStrategy({"short_min_dte": 1, "short_max_dte": 10}))
    entries = [o for d, o in result.order_log if o.tag.startswith("pmcc-2024")]
    assert entries, "PMCC never entered"
    legs = entries[0].legs
    long_leg = next(l for l in legs if l.qty > 0)
    short_leg = next(l for l in legs if l.qty < 0)
    assert isinstance(long_leg.instrument, Option) and long_leg.instrument.right is Right.CALL
    assert short_leg.instrument.expiry <= long_leg.instrument.expiry


def test_pmcc_short_call_rolls_near_expiry() -> None:
    """A roll produces a close order and a fresh short sale."""
    # Short-dated window forces a roll within the run.
    market, days = _market([100.0] * 25)
    config = SandboxConfig(
        symbol="TEST", start=days[0], end=days[-1], initial_cash=100_000.0, market=market,
        broker=BrokerConfig(),
    )
    result = run_sandbox(
        config,
        PmccStrategy({"short_min_dte": 1, "short_max_dte": 5, "roll_dte": 2}),
    )
    # Lifecycle orders share the entry tag, so rolls are identified by
    # structure: single-leg CALL orders — a buyback (qty > 0) and a
    # fresh short (qty < 0).
    from src.sandbox.core.types import Option, Right

    single_call_orders = [
        o
        for _, o in result.order_log
        if len(o.legs) == 1
        and isinstance(o.legs[0].instrument, Option)
        and o.legs[0].instrument.right is Right.CALL
    ]
    assert any(o.legs[0].qty > 0 for o in single_call_orders), "no roll close emitted"
    assert any(o.legs[0].qty < 0 for o in single_call_orders), "no fresh short sold after roll"


def test_pmcc_short_call_assignment_keeps_long_call() -> None:
    """ITM short call at expiry: deliver shares, keep the LEAPS.

    Driven through the lifecycle directly for cent-exact accounting:
    buy 100 at market (spot), deliver at strike, cash delta =
    (strike − spot) × 100; the long call survives.
    """
    from src.sandbox.engine.lifecycle import Lifecycle
    from src.sandbox.engine.portfolio import Portfolio

    expiry = date(2024, 2, 16)  # Friday
    spot = 110.0
    # Single-day market at the expiry.
    days = business_days(date(2024, 2, 16), 1)
    market = make_market([(days[0], spot)], start=days[0], end=days[-1])

    short_call = Option("TEST", expiry, 100.0, Right.CALL)
    long_call = Option("TEST", date(2024, 9, 20), 95.0, Right.CALL)
    portfolio = Portfolio(cash=5_000.0)
    portfolio.positions[short_call] = -1
    portfolio.positions[long_call] = 1

    lc = Lifecycle(portfolio, market, option_mid=lambda o, d: 12.0)
    lc.expirations(days[0])

    # Cash: 5000 − 110×100 (buy at market) + 100×100 (strike received).
    assert portfolio.cash == pytest.approx(5_000.0 - 110.0 * 100 + 100.0 * 100)
    assert short_call not in portfolio.positions
    assert portfolio.positions[long_call] == 1  # LEAPS kept
    assert Stock("TEST") not in portfolio.positions  # bought and delivered