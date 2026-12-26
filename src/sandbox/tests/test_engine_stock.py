"""Acceptance: stock-only harness — buy-and-hold matches a hand calculation."""

from __future__ import annotations

from datetime import date

import pytest

from src.sandbox.core.types import Leg, Order, Stock
from src.sandbox.engine.broker import BrokerConfig
from src.sandbox.engine.harness import SandboxConfig, run_sandbox
from src.sandbox.strategies.base import Strategy
from src.sandbox.strategies.buy_hold import BuyHoldStrategy
from src.sandbox.tests.conftest import business_days, make_market


def _market_with_prices(prices: list[float], start: date | None = None):
    """Market over consecutive business days at the given closes."""
    days = business_days(date(2024, 1, 1), len(prices))
    market = make_market([(d, p) for d, p in zip(days, prices)], start=days[0], end=days[-1])
    return market, days


def test_buy_hold_matches_hand_calculation() -> None:
    """Zero costs: shares = floor(cash·fraction/price); equity tracks closes.

    Prices decline after the signal day so the T+1 fill stays within
    buying power (a rising fill price would correctly reject the order).
    """
    prices = [100.0, 99.0, 97.0, 99.0, 101.0]
    market, days = _market_with_prices(prices)
    config = SandboxConfig(
        symbol="TEST",
        start=days[0],
        end=days[-1],
        initial_cash=10_000.0,
        market=market,
        broker=BrokerConfig(),  # zero commission, zero slippage
    )
    result = run_sandbox(config, BuyHoldStrategy({"fraction": 0.99}))

    # Hand calculation: order on day 0 fills at day 1's close (99.0).
    shares = int(10_000.0 * 0.99 / prices[0])  # 99 shares sized off day-0 quote
    assert shares == 99
    fill_price = prices[1]  # T+1 fill at the next close
    expected_cash = 10_000.0 - shares * fill_price
    expected_final = expected_cash + shares * prices[-1]

    # The harness force-closes open positions at the final bar; the
    # liquidation fill reuses the position's opening tag so per-tag P&L
    # is one round trip. Fill list: [buy, liquidate(buyhold)].
    assert len(result.fills) == 2
    assert result.fills[0].qty == shares
    assert result.fills[0].price == pytest.approx(fill_price)
    assert result.fills[1].tag == result.fills[0].tag == "buyhold"
    assert result.fills[1].qty == -shares
    assert result.final_equity == pytest.approx(expected_final)
    # Equity curve: day 0 is all cash; later days mark the position.
    assert result.equity_curve[0][1] == pytest.approx(10_000.0)
    assert result.equity_curve[2][1] == pytest.approx(expected_cash + shares * prices[2])


def test_buy_and_hold_barely_moves_with_zero_costs() -> None:
    """Flat market at $100: final equity ≈ initial cash (minus rounding)."""
    market, days = _market_with_prices([100.0] * 8)
    config = SandboxConfig(
        symbol="TEST", start=days[0], end=days[-1], initial_cash=10_000.0, market=market
    )
    result = run_sandbox(config, BuyHoldStrategy({"fraction": 1.0}))
    assert result.final_equity == pytest.approx(10_000.0, abs=1.0)


def test_over_buying_power_order_is_rejected_with_reason() -> None:
    """An order larger than buying power is rejected and logged, not filled."""

    class GreedyStrategy(Strategy):
        def on_bar(self, ctx):
            if self.params.get("fired"):
                return []
            self.params["fired"] = True
            return [Order(legs=(Leg(Stock("TEST"), 10_000_000),), tag="greedy")]

    market, days = _market_with_prices([100.0] * 5)
    config = SandboxConfig(
        symbol="TEST", start=days[0], end=days[-1], initial_cash=1_000.0, market=market
    )
    result = run_sandbox(config, GreedyStrategy({}))
    assert result.fills == []
    assert len(result.rejected) == 1
    assert "buying power" in result.rejected[0].reason
    assert result.final_equity == pytest.approx(1_000.0)


def test_orders_fill_at_next_close_not_same_close() -> None:
    """T+1 discipline: the fill price is tomorrow's close, not today's."""

    class OneBuy(Strategy):
        def on_bar(self, ctx):
            if self.params.get("fired"):
                return []
            self.params["fired"] = True
            return [Order(legs=(Leg(Stock("TEST"), 10),), tag="b")]

    prices = [50.0, 60.0, 70.0]
    market, days = _market_with_prices(prices)
    config = SandboxConfig(symbol="TEST", start=days[0], end=days[-1], initial_cash=10_000.0, market=market)
    result = run_sandbox(config, OneBuy({}))
    assert result.fills[0].date == days[1]
    assert result.fills[0].price == pytest.approx(60.0)