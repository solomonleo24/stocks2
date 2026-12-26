"""Acceptance: put-call parity holds and known BS values match."""

from __future__ import annotations

import math

import pytest

from src.sandbox.pricing.black_scholes import bs_delta, bs_greeks, bs_price, intrinsic, norm_cdf


@pytest.mark.parametrize(
    "spot,strike,r,sigma,tau,q",
    [
        (100.0, 100.0, 0.05, 0.20, 1.0, 0.0),
        (100.0, 110.0, 0.03, 0.30, 0.5, 0.015),
        (55.0, 50.0, 0.04, 0.25, 0.25, 0.02),
        (400.0, 420.0, 0.05, 0.18, 2.0, 0.01),
    ],
)
def test_put_call_parity(spot: float, strike: float, r: float, sigma: float, tau: float, q: float) -> None:
    """C - P = S·e^(-qτ) - K·e^(-rτ)."""
    call = bs_price(spot, strike, r, sigma, tau, "call", q)
    put = bs_price(spot, strike, r, sigma, tau, "put", q)
    parity = spot * math.exp(-q * tau) - strike * math.exp(-r * tau)
    assert call - put == pytest.approx(parity, abs=1e-9)


def test_known_values() -> None:
    """Classic textbook values: S=K=100, r=5%, σ=20%, τ=1."""
    call = bs_price(100.0, 100.0, 0.05, 0.20, 1.0, "call")
    put = bs_price(100.0, 100.0, 0.05, 0.20, 1.0, "put")
    assert call == pytest.approx(10.4506, abs=1e-3)
    # Parity: P = C - (S - K·e^(-rτ)) = 10.4506 - 4.8771 = 5.5735.
    assert put == pytest.approx(5.5735, abs=1e-3)


def test_greeks_sanity() -> None:
    """Delta signs, positive gamma/vega, consistent price."""
    g = bs_greeks(100.0, 100.0, 0.05, 0.20, 1.0, "call")
    assert 0.0 < g["delta"] < 1.0
    assert g["gamma"] > 0
    assert g["vega"] > 0
    assert g["price"] == pytest.approx(bs_price(100.0, 100.0, 0.05, 0.20, 1.0, "call"))
    gp = bs_greeks(100.0, 100.0, 0.05, 0.20, 1.0, "put")
    assert -1.0 < gp["delta"] < 0.0
    assert bs_delta(100.0, 100.0, 0.05, 0.20, 1.0, "put") == pytest.approx(gp["delta"])


def test_intrinsic_floor_values() -> None:
    """Intrinsic is never negative."""
    assert intrinsic(110.0, 100.0, "call") == pytest.approx(10.0)
    assert intrinsic(90.0, 100.0, "call") == 0.0
    assert intrinsic(90.0, 100.0, "put") == pytest.approx(10.0)
    assert intrinsic(110.0, 100.0, "put") == 0.0


def test_invalid_inputs_raise() -> None:
    """Non-positive spot/tau/sigma raise."""
    with pytest.raises(ValueError):
        bs_price(0.0, 100.0, 0.05, 0.2, 1.0)
    with pytest.raises(ValueError):
        bs_price(100.0, 100.0, 0.05, 0.2, 0.0)
    with pytest.raises(ValueError):
        bs_price(100.0, 100.0, 0.05, -0.2, 1.0)


def test_norm_cdf_known() -> None:
    """norm_cdf matches erf-based reference."""
    assert norm_cdf(0.0) == pytest.approx(0.5)
    assert norm_cdf(1.96) == pytest.approx(0.975, abs=1e-3)