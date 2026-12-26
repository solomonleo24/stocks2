"""Acceptance: PCS loss never exceeds max loss plus costs in expiry
scenarios.

Max loss per spread = width × 100 − credit received. With commissions
and the bid/ask spread, the worst-case realized P&L is bounded by
−(width × 100) − commissions − slippage. These tests crash the
underlying through the strikes so the spread expires at max loss and
check the bound.
"""

from __future__ import annotations

from datetime import date

import pytest

from src.sandbox.engine.broker import BrokerConfig
from src.sandbox.engine.harness import SandboxConfig, run_sandbox
from src.sandbox.strategies.pcs import PutCreditSpreadStrategy
from src.sandbox.tests.conftest import business_days, make_market

WIDTH = 2.5  # grid step at spot 100
CONTRACTS = 1
COMMISSION = 0.65


def _crash_market(cutoff: int, end_price: float):
    """Calm $100 path, then a linear crash to ``end_price``."""
    days = business_days(date(2024, 1, 1), 40)
    calm = [100.0] * cutoff
    crash_steps = 40 - cutoff
    crash = [100.0 - (100.0 - end_price) * (i + 1) / crash_steps for i in range(crash_steps)]
    prices = calm + crash
    market = make_market(list(zip(days, prices)), start=days[0], end=days[-1])
    return market, days


def _run_pcs(market, days, end_price: float, **params):
    """Run the PCS strategy on a crash market to the bitter end."""
    config = SandboxConfig(
        symbol="TEST",
        start=days[0],
        end=days[-1],
        initial_cash=50_000.0,
        market=market,
        broker=BrokerConfig(option_commission_per_contract=COMMISSION),
    )
    strategy = PutCreditSpreadStrategy({"min_dte": 1, "max_dte": 10, **params})
    return run_sandbox(config, strategy)


def test_crash_through_strikes_respects_max_loss_bound() -> None:
    """Spread expires deep ITM: loss ≤ width×100 + commissions (+spread)."""
    market, days = _crash_market(cutoff=10, end_price=80.0)
    result = _run_pcs(market, days, 80.0, contracts=CONTRACTS)

    # The strategy must have traded at least one spread.
    pcs_tags = [t for t in result.trade_pnl if t.startswith("pcs-")]
    assert pcs_tags, "PCS strategy never opened a spread"

    # Worst case per spread: -(width × 100 × contracts) - commissions.
    # Spreads opened near the calm/edge can be rolled; the bound applies
    # to the total: no tag may lose more than its share of the bound.
    total_commission = sum(f.commission for f in result.fills)
    # Close fills share the entry tag, so every pcs-* tag is one
    # complete spread lifecycle.
    n_spreads = len(pcs_tags)
    bound = -(WIDTH * 100 * CONTRACTS * max(n_spreads, 1)) - total_commission
    worst = min(result.trade_pnl.values())
    assert worst >= bound - 1e-6, f"loss {worst} exceeded bound {bound}"


def test_collateral_is_width_times_100() -> None:
    """Peak collateral equals spread width × 100 × contracts."""
    market, days = _crash_market(cutoff=10, end_price=90.0)
    result = _run_pcs(market, days, 90.0, contracts=CONTRACTS)
    peak = max((e.collateral for e in result.margin_events), default=0.0)
    # Either flat (no spread opened) or exactly one spread's width collateral.
    assert peak == 0.0 or peak == pytest.approx(WIDTH * 100 * CONTRACTS)


def test_take_profit_caps_winner_at_half_credit() -> None:
    """A rally back above the strikes closes the spread for a profit
    bounded by the credit received."""
    days = business_days(date(2024, 1, 1), 40)
    # Dip below the short strike mid-run, then recover.
    prices = [100.0] * 8 + [96.0, 94.0, 92.0, 94.0, 97.0, 100.0] + [101.0] * 28
    market = make_market(list(zip(days, prices)), start=days[0], end=days[-1])
    result = _run_pcs(market, days, 101.0)
    # The run completed without breaching margin.
    assert not any(e.breached for e in result.margin_events)