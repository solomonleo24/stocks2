"""Black-Scholes pricer for vanilla European options.

Single implementation shared by the ETF-regime sleeve planner
(:mod:`src.strategy.etf_regime.planner`) and the options backtester
(:mod:`src.backtest.options_backtest`). Supports a continuous dividend
yield ``q`` (ETF distributions), no early exercise, and no volatility
smile — inputs are a single flat implied/realized vol per quote.
"""

from __future__ import annotations

import math


def norm_cdf(x: float) -> float:
    """Standard normal CDF via the error function.

    Args:
        x: Standard-normal quantile.

    Returns:
        P(Z <= x) for Z ~ N(0, 1).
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
        option_type: "call" or "put".
        q: Continuous dividend yield (decimal, default 0).

    Returns:
        Option price per share as float.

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
        r: Continuously compounded risk-free rate (decimal).
        sigma: Volatility (annualized, decimal).
        tau: Time to expiry in years.
        option_type: "call" or "put".
        q: Continuous dividend yield (decimal, default 0).

    Returns:
        Delta as float (negative for puts).
    """
    otype = option_type.lower()
    if otype not in ("call", "put"):
        raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")
    d1, _ = _d1_d2(spot, strike, r, sigma, tau, q)
    if otype == "call":
        return float(math.exp(-q * tau) * norm_cdf(d1))
    return float(-math.exp(-q * tau) * norm_cdf(-d1))


def prob_itm_short_put(spot: float, strike: float, sigma: float, tau: float, r: float = 0.0, q: float = 0.0) -> float:
    """Approximate probability a short put expires in the money.

    Risk-neutral P(S_T < K) under lognormal dynamics with flat vol —
    the same normal approximation the spread analyzer uses, good enough
    for a guide, not a pricing model.

    Args:
        spot: Underlying price.
        strike: Put strike.
        sigma: Volatility (annualized, decimal).
        tau: Time to expiry in years.
        r: Continuously compounded risk-free rate (decimal).
        q: Continuous dividend yield (decimal).

    Returns:
        Probability in [0, 1].
    """
    if sigma <= 0 or tau <= 0:
        return 0.0
    sigma_total = sigma * math.sqrt(tau)
    # P(S_T < K) under lognormal RN dynamics: ln S_T ~ N(ln S + (r-q-σ²/2)τ, σ²τ).
    z = (math.log(strike / spot) - (r - q - 0.5 * sigma * sigma) * tau) / sigma_total
    return float(norm_cdf(z))