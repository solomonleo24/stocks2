"""Chain generator: expiries, stable listings, intrinsic floor, spread."""

from __future__ import annotations

from datetime import date

import pytest

from src.sandbox.core.calendar import dte
from src.sandbox.core.types import Option, Right
from src.sandbox.pricing.black_scholes import intrinsic
from src.sandbox.pricing.chain import ChainBuilder, find_strike_by_delta, spread_half_width, strike_step
from src.sandbox.pricing.vol import RealizedVolModel
from src.sandbox.tests.conftest import business_days, make_market


def _flat_market(closes: list[float], start_idx: int = 0) -> tuple:
    """Flat-ish market at $100: ``start_idx`` warmup bars + ``closes``."""
    days = business_days(date(2023, 10, 2), start_idx + len(closes))
    path = [100.0] * start_idx + closes
    market = make_market([(d, c) for d, c in zip(days, path)], start=days[start_idx], end=days[-1])
    return market, days[-1]


def test_expiries_are_fridays_including_monthlies() -> None:
    """Weekly and monthly expiries land on trading-day Fridays."""
    market, d = _flat_market([100.0] * 10)
    builder = ChainBuilder("TEST", market, RealizedVolModel())
    expiries = {o.expiry for o in builder.listings(d)}
    assert expiries, "chain must list something"
    for e in expiries:
        assert e.weekday() == 4  # Friday
        assert e >= d


def test_listed_contracts_survive_grid_moves() -> None:
    """A contract listed at one spot stays priceable until expiry when
    the underlying moves and the strike grid shifts."""
    market, d = _flat_market([100.0] * 5)
    builder = ChainBuilder("TEST", market, RealizedVolModel())
    before = set(builder.listings(d))
    assert before
    # Crash the underlying: new grid centers near $60, old $100 strikes
    # must remain listed.
    crash_days = business_days(date(2023, 10, 2), 60)
    crash = make_market([(dd, 60.0) for dd in crash_days], start=crash_days[-5], end=crash_days[-1])
    builder.market = crash
    after = set(builder.listings(d))
    old_hundreds = {o for o in before if o.strike == 100.0}
    assert old_hundreds, "test setup should list $100 strikes at spot 100"
    assert not (old_hundreds - after), "grid move dropped previously listed contracts"
    # And they still price.
    q = builder.quote(sorted(old_hundreds)[0], d)
    assert q.mid >= 0


def test_never_quotes_below_intrinsic() -> None:
    """Deep-ITM puts near expiry floor at intrinsic value."""
    days = business_days(date(2024, 1, 1), 30)
    market = make_market([(d, 50.0) for d in days], start=days[0], end=days[-1])
    builder = ChainBuilder("TEST", market, RealizedVolModel(premium=1.0, floor=0.01))
    # A put struck at 100 with spot 50 is deep ITM.
    expiry = days[-1]
    opt = Option("TEST", expiry, 100.0, Right.PUT)
    builder._listed[opt] = None
    q = builder.quote(opt, days[-5])
    assert q.mid >= intrinsic(50.0, 100.0, "put") - 1e-9
    assert q.bid >= 0.0


def test_spread_model_formula() -> None:
    """half-spread = max($0.02, 2% of mid), and bid/ask wrap the mid."""
    assert spread_half_width(0.50) == 0.02  # floor dominates
    assert spread_half_width(5.00) == 0.10  # 2% dominates
    market, d = _flat_market([100.0] * 5)
    builder = ChainBuilder("TEST", market, RealizedVolModel())
    opt = builder.listings(d)[0]
    q = builder.quote(opt, d)
    assert q.mid == pytest.approx((q.bid + q.ask) / 2)
    assert q.ask - q.mid == pytest.approx(spread_half_width(q.mid))
    assert q.mid - q.bid == pytest.approx(spread_half_width(q.mid))


def test_strike_step_tiers() -> None:
    """Grid step scales with price level."""
    assert strike_step(20.0) == 1.0
    assert strike_step(60.0) == 2.5
    assert strike_step(200.0) == 5.0
    assert strike_step(600.0) == 10.0


def test_find_strike_by_delta() -> None:
    """Delta-targeted strike search returns a matching contract."""
    market, d = _flat_market([100.0] * 5)
    builder = ChainBuilder("TEST", market, RealizedVolModel(premium=1.0, floor=0.10))
    found = find_strike_by_delta(builder, d, Right.PUT, 0.30, 1, 60)
    assert found is not None
    opt, delta = found
    assert opt.right is Right.PUT
    assert abs(abs(delta) - 0.30) < 0.15  # grid discretization tolerance