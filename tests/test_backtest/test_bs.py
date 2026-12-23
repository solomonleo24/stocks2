"""Unit tests for the Black-Scholes pricer."""

from __future__ import annotations

import math

import pytest

from src.backtest.bs import bs_delta, bs_price, norm_cdf, prob_itm_short_put


class TestNormCdf:
    """norm_cdf reference values."""

    def test_at_mean(self):
        assert norm_cdf(0.0) == pytest.approx(0.5)

    def test_one_sigma(self):
        assert norm_cdf(1.0) == pytest.approx(0.8413, abs=1e-4)

    def test_symmetry(self):
        assert norm_cdf(-1.3) == pytest.approx(1.0 - norm_cdf(1.3))


class TestBSPrice:
    """bs_price against hand-checked reference values."""

    def test_atm_reference(self):
        """Classic reference: S=K=100, r=5%, σ=20%, τ=1 → call ≈ 10.45."""
        call = bs_price(100.0, 100.0, 0.05, 0.20, 1.0, "call")
        put = bs_price(100.0, 100.0, 0.05, 0.20, 1.0, "put")
        assert call == pytest.approx(10.45, abs=0.01)
        # Put-call parity: C - P = S - K*e^{-rτ}
        assert call - put == pytest.approx(100.0 - 100.0 * math.exp(-0.05), abs=1e-9)

    def test_deep_itm_intrinsic_plus(self):
        """Deep ITM call trades above intrinsic; put above zero."""
        call = bs_price(150.0, 100.0, 0.0, 0.25, 0.5, "call")
        assert call > 50.0

    def test_dividend_reduces_call(self):
        """Positive dividend yield lowers the call price."""
        no_div = bs_price(100.0, 100.0, 0.05, 0.2, 1.0, "call", q=0.0)
        with_div = bs_price(100.0, 100.0, 0.05, 0.2, 1.0, "call", q=0.02)
        assert with_div < no_div

    def test_invalid_inputs_raise(self):
        """Non-positive spot/strike/sigma/tau raise ValueError."""
        with pytest.raises(ValueError):
            bs_price(-1.0, 100.0, 0.05, 0.2, 1.0)
        with pytest.raises(ValueError):
            bs_price(100.0, 100.0, 0.05, 0.0, 1.0)
        with pytest.raises(ValueError):
            bs_price(100.0, 100.0, 0.05, 0.2, 0.0)
        with pytest.raises(ValueError):
            bs_price(100.0, 100.0, 0.05, 0.2, 1.0, "future")


class TestBSDelta:
    """bs_delta sign and range properties."""

    def test_call_delta_range(self):
        d = bs_delta(100.0, 100.0, 0.05, 0.2, 1.0, "call")
        assert 0.0 < d < 1.0
        assert d > 0.5  # ATM calls delta > 0.5 with positive drift

    def test_put_delta_negative(self):
        d = bs_delta(100.0, 100.0, 0.05, 0.2, 1.0, "put")
        assert -1.0 < d < 0.0

    def test_deep_otm_delta_near_zero(self):
        d = bs_delta(100.0, 250.0, 0.02, 0.3, 2.0, "call")
        assert abs(d) < 0.05

    def test_delta_monotone_in_strike(self):
        """Call delta decreases as strike rises."""
        d1 = bs_delta(100.0, 90.0, 0.02, 0.25, 1.0, "call")
        d2 = bs_delta(100.0, 110.0, 0.02, 0.25, 1.0, "call")
        assert d1 > d2


class TestProbITM:
    """prob_itm_short_put bounds and monotonicity."""

    def test_bounds(self):
        p = prob_itm_short_put(100.0, 90.0, 0.2, 30 / 365)
        assert 0.0 < p < 1.0

    def test_deeper_strike_lower_prob(self):
        p1 = prob_itm_short_put(100.0, 95.0, 0.2, 30 / 365)
        p2 = prob_itm_short_put(100.0, 85.0, 0.2, 30 / 365)
        assert p2 < p1

    def test_zero_vol_returns_zero(self):
        assert prob_itm_short_put(100.0, 90.0, 0.0, 1.0) == 0.0