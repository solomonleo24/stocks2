"""Standing no-lookahead test: future prices never change past orders.

Two runs share the same bar calendar and identical prices up to a cutoff
date D; only prices *after* D differ (crash vs. rally). Every order
emitted on or before D — and every fill on or before D — must be
identical across the runs. Applied to a stock strategy and the PCS
options strategy.
"""

from __future__ import annotations

from datetime import date

from src.sandbox.core.types import Order
from src.sandbox.engine.harness import SandboxConfig, run_sandbox
from src.sandbox.strategies.base import Strategy
from src.sandbox.strategies.buy_hold import BuyHoldStrategy
from src.sandbox.strategies.pcs import PutCreditSpreadStrategy
from src.sandbox.tests.conftest import business_days, make_market


def _orders_up_to(order_log, cutoff: date) -> list[tuple[date, Order]]:
    """Order-log prefix on or before ``cutoff``."""
    return [(d, o) for d, o in order_log if d <= cutoff]


def _strategy_fills(result, cutoff: date):
    """Fills on or before the cutoff.

    End-of-run liquidation fills reuse their position's opening tag, so
    the date filter is what excludes them (liquidation happens on the
    final bar, after any reasonable cutoff).
    """
    return [f for f in result.fills if f.date <= cutoff]


def _run(market, symbol: str, strategy: Strategy, end: date, cash: float = 10_000.0):
    """Run the harness with an injected market."""
    config = SandboxConfig(symbol=symbol, start=market.start, end=end, initial_cash=cash, market=market)
    return run_sandbox(config, strategy)


def test_no_lookahead_stock_strategy() -> None:
    """Same calendar; crash vs. rally after the cutoff → identical past orders."""
    days = business_days(date(2024, 1, 1), 12)
    cutoff = days[5]
    calm = [100.0 + (i % 4) * 2.0 for i in range(len(days))]
    crash = calm[: len([d for d in days if d <= cutoff])] + [50.0] * 7
    rally = calm[: len([d for d in days if d <= cutoff])] + [200.0] * 7

    full = _run(
        make_market(list(zip(days, crash)), start=days[0], end=days[-1]),
        "TEST", BuyHoldStrategy({"fraction": 0.9}), days[-1],
    )
    alt = _run(
        make_market(list(zip(days, rally)), start=days[0], end=days[-1]),
        "TEST", BuyHoldStrategy({"fraction": 0.9}), days[-1],
    )
    assert _orders_up_to(full.order_log, cutoff) == _orders_up_to(alt.order_log, cutoff)
    assert _strategy_fills(full, cutoff) == _strategy_fills(alt, cutoff)
    # And the runs actually diverge after the cutoff (the test has teeth).
    assert full.final_equity != alt.final_equity


def test_no_lookahead_pcs_strategy() -> None:
    """Same invariant for the options strategy with a crashing future."""
    days = business_days(date(2024, 1, 1), 30)
    cutoff = days[14]
    calm = [100.0] * 15
    crash = calm + [100.0 - 3.0 * i for i in range(1, 16)]
    rally = calm + [100.0 + 2.0 * i for i in range(1, 16)]

    def run(prices):
        market = make_market(list(zip(days, prices)), start=days[0], end=days[-1])
        return _run(market, "TEST", PutCreditSpreadStrategy({"min_dte": 1, "max_dte": 10}), days[-1], cash=50_000.0)

    full = run(crash)
    alt = run(rally)
    assert _orders_up_to(full.order_log, cutoff) == _orders_up_to(alt.order_log, cutoff)
    assert _strategy_fills(full, cutoff) == _strategy_fills(alt, cutoff)
    assert full.final_equity != alt.final_equity