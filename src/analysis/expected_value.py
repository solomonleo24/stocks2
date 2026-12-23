"""Expected value (EV) of a trade across scenario outcomes.

Definition implemented here:

    EV (%)  = Σ_i p_i · r_i,   where r_i = (P_i − P₀) / P₀

with ``p_i`` the scenario probabilities (must sum to 1) and ``P_i`` the
scenario target price. For a planned trade, ``P₀`` is the *entry* price
(which may be an alert/trigger level rather than the current close) and
``r_i`` can additionally be expressed in R-multiples relative to a stop:

    R_i = (P_i − P₀) / (P₀ − stop)

so EV_R is the expected payoff per unit of risk. A trade is attractive
when EV (%) > 0 with a favorable skew, and especially when EV_R ≥ ~0.5R
(the minimum an R-multiple system needs to survive its own stop discipline).
"""

from __future__ import annotations

from dataclasses import dataclass, field

_PROB_TOL = 1e-6


def scenarios_from_probs(
    probs: dict[str, float],
    targets: dict[str, float],
) -> list[Scenario]:
    """Build a Scenario list from a probabilities dict and target prices.

    Convenience bridge for verdict-driven EV: the verdict agent supplies
    ``scenario_probs`` ({"bear": p, "base": p, "bull": p}) and the DCF
    ladder supplies ``targets`` ({"bear": price, ...}).

    Args:
        probs: Scenario name → probability (must cover the same keys as
            ``targets``; values are renormalized by :func:`expected_value`).
        targets: Scenario name → target price in USD.

    Returns:
        List of Scenario objects in the order of ``targets``.
    """
    missing = set(targets) - set(probs)
    if missing:
        raise ValueError(f"probs missing scenarios: {sorted(missing)}")
    return [
        Scenario(name=name, target_price=targets[name], probability=probs[name])
        for name in targets
    ]


@dataclass(frozen=True)
class Scenario:
    """One priced outcome for the EV calculation.

    Attributes:
        name: Scenario label (e.g. "bear", "base", "bull").
        target_price: Scenario target/exit price P_i in USD.
        probability: Probability p_i of the scenario; all probabilities
            across scenarios must sum to 1 (within tolerance).
    """

    name: str
    target_price: float
    probability: float


@dataclass(frozen=True)
class EVResult:
    """Expected-value output for one trade setup.

    Attributes:
        entry_price: P₀ used for the calculation.
        stop_price: Stop level used for R-multiples (None if not given).
        ev_percent: Probability-weighted expected return, as a fraction
            (e.g. 0.12 = +12%).
        ev_dollar_per_share: Expected gain/loss per share in USD.
        ev_r: Expected payoff in R-multiples; None when no stop given.
        risk_per_share: P₀ − stop, in USD; None when no stop given.
        contributions: Per-scenario p_i · r_i fractions (for audit).
        r_contributions: Per-scenario p_i · R_i (None values if no stop).
    """

    entry_price: float
    stop_price: float | None
    ev_percent: float
    ev_dollar_per_share: float
    ev_r: float | None
    risk_per_share: float | None
    contributions: dict[str, float] = field(default_factory=dict)
    r_contributions: dict[str, float | None] = field(default_factory=dict)

    def summary(self) -> str:
        """Return a one-line human-readable summary."""
        parts = [f"EV {self.ev_percent * 100:+.1f}%"]
        if self.ev_r is not None:
            parts.append(f"EV {self.ev_r:+.2f}R")
        parts.append(f"(${self.ev_dollar_per_share:+.2f}/sh, entry ${self.entry_price:.2f})")
        return " ".join(parts)


def expected_value(
    entry_price: float,
    scenarios: list[Scenario],
    stop_price: float | None = None,
) -> EVResult:
    """Compute the probability-weighted expected value of a long trade.

    Args:
        entry_price: Planned entry price P₀ (USD). Must be positive.
        scenarios: Scenario list; probabilities must sum to 1 (±1e-6) and
            every target price must be positive.
        stop_price: Optional stop level (USD). Must be < entry_price when
            provided; enables R-multiple payoffs.

    Returns:
        EVResult with EV in percent, dollars per share, and (optionally)
        R-multiples, plus per-scenario contributions for auditing.

    Raises:
        ValueError: On invalid inputs (non-positive prices, probabilities
            not summing to 1, stop >= entry, empty scenario list).
    """
    if entry_price <= 0:
        raise ValueError(f"entry_price must be positive, got {entry_price}")
    if not scenarios:
        raise ValueError("at least one scenario is required")

    prob_sum = sum(s.probability for s in scenarios)
    if abs(prob_sum - 1.0) > _PROB_TOL:
        raise ValueError(f"scenario probabilities must sum to 1 (got {prob_sum:.6f})")
    for s in scenarios:
        if s.target_price <= 0:
            raise ValueError(f"scenario {s.name!r} target_price must be positive")

    if stop_price is not None and stop_price >= entry_price:
        raise ValueError(
            f"stop_price ({stop_price}) must be below entry_price ({entry_price})"
        )

    risk_per_share = (entry_price - stop_price) if stop_price is not None else None

    contributions: dict[str, float] = {}
    r_contributions: dict[str, float | None] = {}
    ev_percent = 0.0
    for s in scenarios:
        r_i = (s.target_price - entry_price) / entry_price
        contributions[s.name] = s.probability * r_i
        ev_percent += s.probability * r_i
        if risk_per_share is not None and risk_per_share > 0:
            r_contributions[s.name] = s.probability * ((s.target_price - entry_price) / risk_per_share)
        else:
            r_contributions[s.name] = None

    ev_r = (
        sum(v for v in r_contributions.values() if v is not None)
        if risk_per_share is not None
        else None
    )

    return EVResult(
        entry_price=entry_price,
        stop_price=stop_price,
        ev_percent=ev_percent,
        ev_dollar_per_share=ev_percent * entry_price,
        ev_r=ev_r,
        risk_per_share=risk_per_share,
        contributions=contributions,
        r_contributions=r_contributions,
    )