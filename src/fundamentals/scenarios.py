"""Scenario definitions for simplified DCF valuation.

Provides the Scenario dataclass with growth-rate sensitivity parameters.
Bear / base / bull cases vary only in their growth multiplier applied
to the historical EPS / FCF CAGR.  The terminal growth rate is shared.

Formula (m=∞):
    Value = Σ[t=1..n] E(t) / (1+d)^t  +  E(n)·y / (1−y) / (1+d)^n
    where g(t) = g1 + (g2−g1)·t/n  (linear decay from g1→g2)
          y = (1+g2)/(1+d)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .dataclass import Fundamental


@dataclass
class Scenario:
    """One DCF scenario (bear / base / bull).

    Attributes:
        name: Scenario label.
        growth_multiplier: Applied to historical CAGR to get g1.
            g1 = cagr * growth_multiplier.
        terminal_growth_rate: Terminal-stage growth rate g2 in percent.
        discount_rate: Discount rate d in percent (risk-free + 6%).
        n_years: Projection horizon in years (growth-stage length).
    """

    name: str
    growth_multiplier: float
    terminal_growth_rate: float = 4.0  # g2 in percent
    discount_rate: float = 10.5  # d in percent (e.g. 4.5% rf + 6%)
    n_years: int = 10

    @property
    def g1(self) -> float:
        """Growth rate at growth stage (g1) in decimal."""
        return 0.0

    def set_cagr(self, eps_cagr: Optional[float], fcf_cagr: Optional[float]) -> None:
        """Set g1 for EPS and FCF based on historical CAGRs."""
        if eps_cagr is not None:
            self._eps_g1 = eps_cagr * self.growth_multiplier
        else:
            self._eps_g1 = 0.05
        if fcf_cagr is not None:
            self._fcf_g1 = fcf_cagr * self.growth_multiplier
        else:
            self._fcf_g1 = 0.05

    @property
    def eps_g1(self) -> float:
        """EPS growth rate at growth stage (decimal)."""
        return getattr(self, "_eps_g1", 0.05)

    @property
    def fcf_g1(self) -> float:
        """FCF per share growth rate at growth stage (decimal)."""
        return getattr(self, "_fcf_g1", 0.05)

    @property
    def g2(self) -> float:
        """Terminal growth rate (decimal)."""
        return self.terminal_growth_rate / 100.0

    @property
    def d(self) -> float:
        """Discount rate (decimal)."""
        return self.discount_rate / 100.0

    def __post_init__(self) -> None:
        """Ensure g2 < d for convergence."""
        if self.g2 >= self.d:
            self.terminal_growth_rate = max(self.discount_rate - 1.0, 1.0)
            self._changed = True

    def validate(self) -> bool:
        """Return True if g2 < d (required for m=∞ convergence)."""
        return self.g2 < self.d


# ---------------------------------------------------------------------------
# Preset scenarios
# ---------------------------------------------------------------------------

def bear_scenario(
    fundamental: Fundamental,
    previous_financials=None,
    **kwargs,
) -> Scenario:
    """Bear case: conservative growth (0.7× historical)."""
    return Scenario(name="bear", growth_multiplier=0.7, **kwargs)


def base_scenario(
    fundamental: Fundamental,
    previous_financials=None,
    **kwargs,
) -> Scenario:
    """Base case: 1.0× historical growth."""
    return Scenario(name="base", growth_multiplier=1.0, **kwargs)


def bull_scenario(
    fundamental: Fundamental,
    previous_financials=None,
    **kwargs,
) -> Scenario:
    """Bull case: optimistic growth (1.3× historical)."""
    return Scenario(name="bull", growth_multiplier=1.3, **kwargs)
