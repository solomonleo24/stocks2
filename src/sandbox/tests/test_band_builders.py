"""Band-based strike selection and ATR sizing math."""

from __future__ import annotations

from datetime import date

import pytest

from src.sandbox.core.types import Right
from src.sandbox.pricing.chain import ChainBuilder, strike_step
from src.sandbox.pricing.vol import RealizedVolModel
from src.sandbox.strategies.builders import atr_contracts, spread_from_bands, strike_by_band
from src.sandbox.tests.conftest import business_days, make_market


def _builder():
    """Chain builder on a flat $100 market (grid step 2.5)."""
    days = business_days(date(2024, 1, 1), 20)
    market = make_market([(d, 100.0) for d in days], start=days[0], end=days[-1])
    return ChainBuilder("TEST", market, RealizedVolModel(premium=1.0, floor=0.10)), days


def test_strike_by_band_picks_nearest_listed_strike() -> None:
    """The selected strike is the listed one closest to the band price."""
    builder, days = _builder()
    as_of = days[-1]
    step = strike_step(100.0)
    opt = strike_by_band(builder, as_of, 92.3, Right.PUT, 1, 60)
    assert opt is not None
    assert opt.right is Right.PUT
    # Nearest multiple of the grid step to 92.3.
    expected = round(92.3 / step) * step
    assert opt.strike == pytest.approx(expected, abs=step / 2 + 0.01)


def test_strike_by_band_respects_dte_window() -> None:
    """Only expiries inside the DTE window are considered."""
    builder, days = _builder()
    as_of = days[-1]
    opt = strike_by_band(builder, as_of, 95.0, Right.PUT, 100, 200)
    if opt is not None:
        dte = (opt.expiry - as_of).days
        assert 100 <= dte <= 200


def test_spread_from_bands_short_above_long() -> None:
    """Spread legs: short at the higher band, long at the lower."""
    builder, days = _builder()
    order = spread_from_bands(
        builder, days[-1], 95.0, 90.0, contracts=2, min_dte=1, max_dte=60, tag="t"
    )
    assert order is not None
    short, long = order.legs
    assert short.qty == -2 and long.qty == 2
    assert short.instrument.strike > long.instrument.strike
    assert short.instrument.expiry == long.instrument.expiry


def test_spread_from_bands_collapsed_bands_returns_none() -> None:
    """Identical bands collapse onto one strike → no order."""
    builder, days = _builder()
    order = spread_from_bands(builder, days[-1], 95.0, 95.0, min_dte=1, max_dte=60)
    assert order is None


def test_atr_contracts_risk_and_cap() -> None:
    """2% risk sizing with the 20% notional cap."""
    # Equity 100k, ATR 5 → risk 2000, stop 2×5×100 = 1000/contract
    # → 2 contracts by risk. Premium 20 → cap = 20000/2000 = 10 → 2 wins.
    assert atr_contracts(100_000.0, 5.0, premium_per_share=20.0) == 2
    # Tiny premium: cap binds. Premium 2 → cap = 20000/200 = 100,
    # risk allows 2 → still 2. Make risk the binding side: ATR 0.5
    # → stop 100/contract → 20 by risk; cap 100 → 20.
    assert atr_contracts(100_000.0, 0.5, premium_per_share=2.0) == 20
    # Cap binds when premium is huge.
    assert atr_contracts(100_000.0, 0.5, premium_per_share=500.0) == int(20_000 / 50_000)


def test_atr_contracts_degenerate_inputs() -> None:
    """Zero equity or ATR yields no contracts."""
    assert atr_contracts(0.0, 5.0) == 0
    assert atr_contracts(100_000.0, 0.0) == 0