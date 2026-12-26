"""Black-Scholes pricing and Greeks for European vanilla options.

Ported from ``src/backtest/bs.py`` (which stays for the legacy ETF-regime
planner) and extended with a combined Greeks function. European BS with a
continuous dividend yield ``q`` from trailing dividends only; the chain
layer applies an intrinsic-value floor for the American-exercise gap.
"""

from __future__ import annotations

import math


def norm_cdf(x: float) -> float:
    """Standard normal CDF via the error function.

    Args:
        x: Standard-normal quantile.

    Returns:
        P(Z <= x).
    """
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _d1_d2(
    spot: float, strike: float, r: float, sigma: float, tau: float, q: float
) -> tuple[float, float]:
    """Compute the BS d1/d2 terms.

    Args:
        spot: Underlying price.
        strike: Strike price.
        r: Continuously compounded risk-free rate (decimal).
        sigma: Volatility (annualized, decimal).
        tau: Time to expiry in years.
        q: Continuous dividend yield (decimal).

    Returns:
        (d1, d2) tuple.

    Raises:
        ValueError: On non-positive spot/strike/sigma/tau.
    """
    if spot <= 0 or strike <= 0:
        raise ValueError("spot and strike must be strictly positive")
    if sigma <= 0 or tau <= 0:
        raise ValueError("sigma and tau must be strictly positive")
    d1 = (math.log(spot / strike) + (r - q + 0.5 * sigma * sigma) * tau) / (sigma * math.sqrt(tau))
    d2 = d1 - sigma * math.sqrt(tau)
    return d1, d2


def bs_price(
    spot: float,
    strike: float,
    r: float,
    sigma: float,
    tau: float,
    option_type: str = "call",
    q: float = 0.0,
) -> float:
    """Black-Scholes price of a European vanilla option (per share).

    Args:
        spot: Underlying price.
        strike: Strike price.
        r: Continuously compounded risk-free rate (decimal).
        sigma: Volatility (annualized, decimal).
        tau: Time to expiry in years.
        option_type: ``"call"`` or ``"put"``.
        q: Continuous dividend yield (decimal, default 0).

    Returns:
        Option price per share.

    Raises:
        ValueError: On invalid inputs or unknown option_type.
    """
    otype = option_type.lower()
    if otype not in ("call", "put"):
        raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")
    d1, d2 = _d1_d2(spot, strike, r, sigma, tau, q)
    if otype == "call":
        return float(spot * math.exp(-q * tau) * norm_cdf(d1) - strike * math.exp(-r * tau) * norm_cdf(d2))
    return float(strike * math.exp(-r * tau) * norm_cdf(-d2) - spot * math.exp(-q * tau) * norm_cdf(-d1))


def bs_delta(
    spot: float,
    strike: float,
    r: float,
    sigma: float,
    tau: float,
    option_type: str = "call",
    q: float = 0.0,
) -> float:
    """Black-Scholes delta of a European vanilla option.

    Args:
        spot: Underlying price.
        strike: Strike price.
        r: Risk-free rate (decimal).
        sigma: Volatility (annualized, decimal).
        tau: Time to expiry in years.
        option_type: ``"call"`` or ``"put"``.
        q: Continuous dividend yield (decimal).

    Returns:
        Delta (negative for puts).
    """
    otype = option_type.lower()
    if otype not in ("call", "put"):
        raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")
    d1, _ = _d1_d2(spot, strike, r, sigma, tau, q)
    if otype == "call":
        return float(math.exp(-q * tau) * norm_cdf(d1))
    return float(-math.exp(-q * tau) * norm_cdf(-d1))


def bs_greeks(
    spot: float,
    strike: float,
    r: float,
    sigma: float,
    tau: float,
    option_type: str = "call",
    q: float = 0.0,
) -> dict[str, float]:
    """Full BS Greeks in one pass.

    Args:
        spot: Underlying price.
        strike: Strike price.
        r: Risk-free rate (decimal).
        sigma: Volatility (annualized, decimal).
        tau: Time to expiry in years.
        option_type: ``"call"`` or ``"put"``.
        q: Continuous dividend yield (decimal).

    Returns:
        Dict with ``price``, ``delta``, ``gamma``, ``theta`` (per calendar
        day) and ``vega`` (per 1 vol point).
    """
    otype = option_type.lower()
    if otype not in ("call", "put"):
        raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")
    d1, d2 = _d1_d2(spot, strike, r, sigma, tau, q)
    pdf_d1 = math.exp(-0.5 * d1 * d1) / math.sqrt(2.0 * math.pi)
    gamma = math.exp(-q * tau) * pdf_d1 / (spot * sigma * math.sqrt(tau))
    vega = spot * math.exp(-q * tau) * pdf_d1 * math.sqrt(tau) / 100.0
    if otype == "call":
        price = spot * math.exp(-q * tau) * norm_cdf(d1) - strike * math.exp(-r * tau) * norm_cdf(d2)
        delta = math.exp(-q * tau) * norm_cdf(d1)
        theta = (
            -(spot * math.exp(-q * tau) * pdf_d1 * sigma) / (2.0 * math.sqrt(tau))
            - r * strike * math.exp(-r * tau) * norm_cdf(d2)
            + q * spot * math.exp(-q * tau) * norm_cdf(d1)
        )
    else:
        price = strike * math.exp(-r * tau) * norm_cdf(-d2) - spot * math.exp(-q * tau) * norm_cdf(-d1)
        delta = -math.exp(-q * tau) * norm_cdf(-d1)
        theta = (
            -(spot * math.exp(-q * tau) * pdf_d1 * sigma) / (2.0 * math.sqrt(tau))
            + r * strike * math.exp(-r * tau) * norm_cdf(-d2)
            - q * spot * math.exp(-q * tau) * norm_cdf(-d1)
        )
    return {
        "price": float(price),
        "delta": float(delta),
        "gamma": float(gamma),
        "theta": float(theta / 365.0),  # per calendar day
        "vega": float(vega),
    }


def intrinsic(spot: float, strike: float, option_type: str) -> float:
    """Intrinsic value per share (American floor for European BS).

    Args:
        spot: Underlying price.
        strike: Strike price.
        option_type: ``"call"`` or ``"put"``.

    Returns:
        Non-negative intrinsic value.
    """
    if option_type.lower() == "call":
        return max(0.0, spot - strike)
    return max(0.0, strike - spot)