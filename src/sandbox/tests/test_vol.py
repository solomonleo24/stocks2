"""Vol models: realized premium, VIX proxy, skew wrapper."""

from __future__ import annotations

from datetime import date

from src.sandbox.core.types import Option, Right
from src.sandbox.pricing.vol import RealizedVolModel, SkewModel, VixModel, default_vol_model
from src.sandbox.tests.conftest import business_days, make_market

OPT = Option("TEST", date(2024, 6, 21), 100.0, Right.PUT)


def _market(n: int = 60, drift: float = 0.0) -> tuple:
    """Market with a mildly trending path."""
    days = business_days(date(2023, 10, 2), n)
    closes = [(d, 100.0 * (1.0 + drift) ** (i % 5 - 2)) for i, d in enumerate(days)]
    market = make_market(closes, start=days[-10], end=days[-1])
    return market, days[-1]


def test_realized_vol_model_premium_and_floor() -> None:
    """sigma = rv × premium, never below the floor."""
    market, d = _market()
    model = RealizedVolModel(window=30, premium=1.2, floor=0.05)
    rv = market.realized_vol(d, window=30)
    assert model.sigma(OPT, d, market) == max(rv * 1.2, 0.05)
    flat_days = business_days(date(2024, 1, 1), 40)
    flat = make_market([(dd, 100.0) for dd in flat_days], start=flat_days[0], end=flat_days[-1])
    assert model.sigma(OPT, flat_days[-1], flat) == 0.05  # rv=0 → floor


def test_vix_model_uses_vix_over_100() -> None:
    """SPY proxy: sigma = VIX/100 × premium."""
    days = business_days(date(2023, 10, 2), 60)
    closes = [(dd, 100.0) for dd in days]
    market = make_market(closes, start=days[-10], end=days[-1], vix_points=25.0)
    model = VixModel(premium=1.0, floor=0.05)
    assert model.sigma(OPT, days[-1], market) == 0.25


def test_vix_model_falls_back_without_vix() -> None:
    """No VIX series → realized-vol fallback."""
    market, d = _market()
    market._vix = None
    model = VixModel(fallback=RealizedVolModel(premium=1.0, floor=0.01))
    sigma = model.sigma(OPT, d, market)
    assert sigma >= 0.01


def test_skew_model_riches_otm_puts() -> None:
    """Positive slope prices higher-strike (put-side) contracts richer."""
    market, d = _market()
    base = RealizedVolModel(premium=1.0, floor=0.01)
    skewed = SkewModel(base, skew_slope=0.5)
    atm = Option("TEST", date(2024, 6, 21), 100.0, Right.PUT)
    otm = Option("TEST", date(2024, 6, 21), 120.0, Right.PUT)
    spot = market.spot(d)
    assert skewed.sigma(otm, d, market) > skewed.sigma(atm, d, market)
    flat = SkewModel(base, skew_slope=0.0)
    assert flat.sigma(otm, d, market) == base.sigma(otm, d, market)


def test_default_model_pick() -> None:
    """SPY/QQQ get VIX; others get realized vol."""
    assert isinstance(default_vol_model("SPY"), VixModel)
    assert isinstance(default_vol_model("AAPL"), RealizedVolModel)