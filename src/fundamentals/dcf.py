"""Discounted cash flow valuation — simplified two-stage model.

Uses the m=∞ (perpetual terminal) formula with smooth linear growth
transition from g1 → g2:

    Value = Σ[t=1..n] E(t) / (1+d)^t  +  E(n)·y / (1−y) / (1+d)^n

    where:
        g(t) = g1 + (g2 − g1)·t/n         [linear decay]
        E(t) = E(t−1) · (1 + g(t))        [year-over-year]
        y    = (1 + g2) / (1 + d)         [terminal discount factor]

    Requires g2 < d for convergence.

Each scenario produces two valuations: EPS-based and FCF-share-based.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .dataclass import Fundamental, FinancialRaw
from .scenarios import Scenario


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _smooth_growth(g1: float, g2: float, n: int, year: int) -> float:
    """Return g(t) for a given year (1-indexed).

    g(t) = g1 + (g2 − g1) · t/n  — linear decay from g1 toward g2.
    """
    return g1 + (g2 - g1) * year / n


def _calculate_dcf_value(
    e0: float,
    g1: float,
    g2: float,
    d: float,
    n: int,
) -> float:
    """Calculate intrinsic value per share using the m=∞ formula.

    Projects earnings year-by-year with smooth g1→g2 transition,
    discounts each year, and adds the perpetuity terminal value.

    Args:
        e0: Current earnings per share (EPS or FCF/share).
        g1: Growth rate at start of projection (decimal).
        g2: Terminal growth rate (decimal, must be < d).
        d: Discount rate (decimal).
        n: Number of years in the growth stage.

    Returns:
        Intrinsic value per share.

    Raises:
        ValueError: If g2 >= d (terminal value would diverge).
    """
    if g2 >= d:
        raise ValueError(
            f"Terminal growth rate g2={g2:.4f} must be < discount rate d={d:.4f} "
            f"for m=∞ convergence. Got g2 >= d."
        )

    if e0 <= 0:
        return 0.0

    # Stage 1: PV of years 1..n with smooth transition
    pv_projections = 0.0
    e_prev = e0
    for t in range(1, n + 1):
        g_t = _smooth_growth(g1, g2, n, t)
        e_t = e_prev * (1 + g_t)
        pv_projections += e_t / ((1 + d) ** t)
        e_prev = e_t

    # Stage 2: Perpetuity starting after year n
    # E(n) is e_prev after the loop
    y = (1 + g2) / (1 + d)
    terminal_value = e_prev * y / (1 - y)
    pv_terminal = terminal_value / ((1 + d) ** n)

    return pv_projections + pv_terminal


# ---------------------------------------------------------------------------
# Projection year for reporting
# ---------------------------------------------------------------------------

@dataclass
class ProjectionYear:
    """Projected earnings for one year.

    Attributes:
        year: Year number (1-indexed).
        growth_rate: Actual growth rate applied that year (decimal).
        earnings: Projected earnings per share for this year.
    """

    year: int
    growth_rate: float
    earnings: float

    def to_dict(self) -> dict:
        return {
            "year": self.year,
            "growth_rate": round(self.growth_rate * 100, 2),
            "earnings": round(self.earnings, 4),
        }


# ---------------------------------------------------------------------------
# Projection helper (shared between EPS and FCF)
# ---------------------------------------------------------------------------

def _project_earnings(
    e0: float,
    g1: float,
    g2: float,
    d: float,
    n: int,
) -> list[ProjectionYear]:
    """Project earnings year-by-year with smooth g1→g2 transition."""
    projections: list[ProjectionYear] = []
    e = e0
    for t in range(1, n + 1):
        g_t = _smooth_growth(g1, g2, n, t)
        e = e * (1 + g_t)
        projections.append(ProjectionYear(
            year=t,
            growth_rate=g_t,
            earnings=e,
        ))
    return projections


# ---------------------------------------------------------------------------
# DCF Result
# ---------------------------------------------------------------------------

@dataclass
class DCFResult:
    """Result of a simplified DCF calculation.

    Attributes:
        method: "eps" or "fcf".
        scenario_name: Bear / base / bull.
        current_e0: Current EPS or FCF/share used as base.
        g1: Growth rate at start (decimal, % for reporting).
        g2: Terminal growth rate (decimal, % for reporting).
        d: Discount rate (decimal, % for reporting).
        n_years: Projection horizon.
        fair_value_per_share: Intrinsic value per share.
        upside_percent: (fair_value - price) / price.
        projections: Year-by-year earnings projections.
    """

    method: str
    scenario_name: str
    current_e0: float
    g1: float
    g2: float
    d: float
    n_years: int
    fair_value_per_share: float
    upside_percent: float
    projections: list[ProjectionYear] = field(default_factory=list)

    @property
    def g1_pct(self) -> float:
        return round(self.g1 * 100, 2)

    @property
    def g2_pct(self) -> float:
        return round(self.g2 * 100, 2)

    @property
    def d_pct(self) -> float:
        return round(self.d * 100, 2)

    def to_dict(self) -> dict:
        return {
            "method": self.method,
            "scenario": self.scenario_name,
            "current_e0": round(self.current_e0, 4),
            "g1_pct": round(self.g1 * 100, 2),
            "g2_pct": round(self.g2 * 100, 2),
            "d_pct": round(self.d * 100, 2),
            "n_years": self.n_years,
            "fair_value_per_share": round(self.fair_value_per_share, 2),
            "upside_percent": round(self.upside_percent * 100, 2),
            "projections": [p.to_dict() for p in self.projections],
        }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def calculate_dcf(
    fundamental: Fundamental,
    scenario: Scenario,
    price: float,
    e0: float,
    method: str = "eps",
) -> DCFResult:
    """Calculate DCF intrinsic value for one earnings metric.

    Args:
        fundamental: Fundamental with current EPS or FCF data.
        scenario: DCF scenario with growth and discount parameters.
        price: Current stock price.
        e0: Current earnings per share (EPS or FCF/share).
        method: "eps" or "fcf" label for reporting.

    Returns:
        DCFResult with fair value, upside, and projections.
    """
    g1 = scenario.eps_g1 if method == "eps" else scenario.fcf_g1
    g2 = scenario.g2
    d = scenario.d
    n = scenario.n_years

    fair_value = _calculate_dcf_value(e0, g1, g2, d, n)
    upside = (fair_value - price) / price if price > 0 else 0.0
    projections = _project_earnings(e0, g1, g2, d, n)

    return DCFResult(
        method=method,
        scenario_name=scenario.name,
        current_e0=e0,
        g1=g1,
        g2=g2,
        d=d,
        n_years=n,
        fair_value_per_share=fair_value,
        upside_percent=upside,
        projections=projections,
    )


def calculate_all(
    fundamental: Fundamental,
    scenario: Scenario,
    price: float,
) -> dict[str, DCFResult]:
    """Run DCF for both EPS and FCF/share under one scenario.

    Args:
        fundamental: Fundamental data.
        scenario: DCF scenario.
        price: Current stock price.

    Returns:
        Dict {"eps": DCFResult, "fcf": DCFResult}.
    """
    raw = fundamental.financials

    # EPS base
    eps = raw.eps_diluted or raw.eps_basic or 0
    # FCF per share base
    shares = raw.weighted_average_shares_diluted or raw.weighted_average_shares_basic or 1
    fcf_ps = (raw.free_cash_flow or 0) / shares if shares > 0 else 0

    eps_result = calculate_dcf(fundamental, scenario, price, eps, method="eps")
    fcf_result = calculate_dcf(fundamental, scenario, price, fcf_ps, method="fcf")

    return {"eps": eps_result, "fcf": fcf_result}
