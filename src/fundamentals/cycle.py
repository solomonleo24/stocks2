"""Cyclical-trough vs existential-distress classification.

Deterministic, explainable classifier for the verdict workflow. Its job
is to stop the LLM from conflating a *cyclically depressed earnings
year* (inflated trailing P/E because earnings are at a trough, price
already down) with a company *running out of cash*.

The classifier is intentionally conservative and rule-based: every
verdict carries human-readable ``reasons`` so the LLM prompt and the
markdown report can show exactly why a name landed in its profile.

Profiles:
    DISTRESSED       — survival risk: failed runway gate, or losses on
                       both earnings AND cash flow.
    CYCLICAL_TROUGH  — earnings depressed vs their 5y history but cash
                       generation and runway intact; trailing multiples
                       are misleading here.
    STABLE           — no trough signature, no survival signals.
    UNKNOWN          — insufficient data to call either way.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from src.fundamentals.runway import CashRunway

logger = logging.getLogger(__name__)

PROFILE_DISTRESSED = "DISTRESSED"
PROFILE_CYCLICAL_TROUGH = "CYCLICAL_TROUGH"
PROFILE_STABLE = "STABLE"
PROFILE_UNKNOWN = "UNKNOWN"

# TTM EPS below this fraction of the 5y average counts as "depressed"
# (the trough signature of a cyclical name).
TROUGH_EPS_RATIO = 0.6

# Trailing P/E above this on depressed earnings is flagged as misleading.
MISLEADING_PE = 30.0


@dataclass
class CycleProfile:
    """Deterministic cyclical-vs-distressed read for one ticker.

    Attributes:
        ticker: Stock ticker symbol.
        profile: One of PROFILE_DISTRESSED, PROFILE_CYCLICAL_TROUGH,
            PROFILE_STABLE, PROFILE_UNKNOWN.
        reasons: Human-readable rule firings behind the profile.
        misleading_trailing_pe: True when depressed earnings inflate the
            trailing P/E above ``MISLEADING_PE`` — the LLM must judge on
            normalized earnings instead.
        normalized_note: One-line guidance for the verdict prompt on how
            to value the name given its cycle position. Empty when not
            applicable.
    """

    ticker: str
    profile: str = PROFILE_UNKNOWN
    reasons: list[str] = field(default_factory=list)
    misleading_trailing_pe: bool = False
    normalized_note: str = ""

    def to_summary_line(self) -> str:
        """Format as a single context line for the verdict prompt.

        Returns:
            Line like ``Cycle profile: CYCLICAL_TROUGH (reasons)`` with
            an optional note line appended.
        """
        line = f"Cycle profile: {self.profile}"
        if self.reasons:
            line += f" ({'; '.join(self.reasons)})"
        if self.normalized_note:
            line += f"\n  Note: {self.normalized_note}"
        return line


def classify_cycle(
    ticker: str,
    ttm_eps: Optional[float] = None,
    eps_5y_avg: Optional[float] = None,
    peak_indicator: str = "UNKNOWN",
    ttm_fcf: Optional[float] = None,
    runway: Optional["CashRunway"] = None,
    pe_ratio: Optional[float] = None,
) -> CycleProfile:
    """Classify a ticker as cyclical trough, distressed, or stable.

    Rule order (first match wins for the profile; caveats accumulate):

    1. Runway gate failed → DISTRESSED (hard survival signal).
    2. Negative TTM EPS *and* negative TTM FCF → DISTRESSED (losing
       money on both accounting and cash bases).
    3. Earnings depressed vs 5y history (peak_indicator "LOW" or
       TTM/avg ratio below ``TROUGH_EPS_RATIO``) with cash generation
       or runway intact → CYCLICAL_TROUGH.
    4. Otherwise → STABLE.

    A worsening burn trend is appended as a caveat reason on any profile
    short of DISTRESSED. Missing earnings data with no runway check
    yields UNKNOWN.

    Args:
        ticker: Stock ticker symbol.
        ttm_eps: Trailing twelve months EPS, or None.
        eps_5y_avg: 5-year average EPS, or None.
        peak_indicator: "HIGH" / "NORMAL" / "LOW" / "UNKNOWN" from
            EarningsPower.
        ttm_fcf: Trailing twelve months free cash flow, or None.
        runway: CashRunway result, or None when not computed.
        pe_ratio: Trailing P/E multiple, or None.

    Returns:
        CycleProfile with the classification and reasons.
    """
    profile = CycleProfile(ticker=ticker)

    has_earnings = ttm_eps is not None and eps_5y_avg is not None
    has_cash = ttm_fcf is not None

    # Rule 1: hard survival signal from the runway gate.
    if runway is not None and not runway.gate_passed:
        profile.profile = PROFILE_DISTRESSED
        profile.reasons.append(
            "zero-growth runway gate FAILED: "
            + ("; ".join(runway.stress_reasons) or "runway below threshold")
        )
        return profile

    # Rule 2: losses on both earnings and cash flow.
    if ttm_eps is not None and ttm_eps < 0 and ttm_fcf is not None and ttm_fcf < 0:
        profile.profile = PROFILE_DISTRESSED
        profile.reasons.append(
            f"negative TTM EPS (${ttm_eps:.2f}) AND negative TTM FCF "
            f"(${ttm_fcf / 1e6:.0f}M) — losses on both bases"
        )
        return profile

    # Rule 3: cyclical trough — depressed earnings, cash intact.
    ratio = (ttm_eps / eps_5y_avg) if (has_earnings and eps_5y_avg > 0) else None
    depressed = peak_indicator == "LOW" or (ratio is not None and ratio < TROUGH_EPS_RATIO)
    cash_intact = (
        (runway is not None and runway.gate_passed)
        or (ttm_fcf is not None and ttm_fcf > 0)
        or (ttm_eps is not None and ttm_eps > 0)
    )
    if depressed and cash_intact:
        profile.profile = PROFILE_CYCLICAL_TROUGH
        if ttm_eps is not None and ttm_eps < 0:
            profile.reasons.append(
                f"TTM EPS negative (${ttm_eps:.2f}) but cash generation / "
                "runway intact — not yet a both-bases loss"
            )
        elif ratio is not None:
            profile.reasons.append(
                f"earnings depressed: TTM EPS ${ttm_eps:.2f} is "
                f"{ratio:.0%} of the 5y average ${eps_5y_avg:.2f}"
            )
        else:
            profile.reasons.append("earnings flagged LOW vs 5y history")
        if ttm_fcf is not None and ttm_fcf > 0:
            profile.reasons.append(f"FCF positive (${ttm_fcf / 1e6:.0f}M TTM)")
        if (
            pe_ratio is not None
            and pe_ratio > MISLEADING_PE
            and ttm_eps is not None
            and ttm_eps > 0
        ):
            profile.misleading_trailing_pe = True
            profile.reasons.append(
                f"trailing P/E {pe_ratio:.0f}x is inflated by trough earnings"
            )
            profile.normalized_note = (
                f"Trailing P/E {pe_ratio:.0f}x reflects depressed TTM EPS "
                f"${ttm_eps:.2f} vs 5y avg ${eps_5y_avg:.2f}. Judge this "
                "name on normalized earnings power, EV/Sales, and FCF "
                "yield — NOT on trailing P/E or EV/EBITDA."
            )

    # Rule 4: default.
    if profile.profile == PROFILE_UNKNOWN:
        if not has_earnings and runway is None:
            profile.profile = PROFILE_UNKNOWN
            profile.reasons.append("insufficient earnings/runway data")
            return profile
        profile.profile = PROFILE_STABLE
        if has_earnings and ratio is not None:
            profile.reasons.append(
                f"earnings within normal range (TTM/5y avg = {ratio:.0%})"
            )

    # Caveat on every non-distressed profile: worsening burn.
    if (
        profile.profile != PROFILE_DISTRESSED
        and runway is not None
        and runway.burn_trend == "WORSENING"
        and runway.annual_burn
        and runway.annual_burn > 0
    ):
        profile.reasons.append(
            f"burn trend WORSENING (${runway.annual_burn / 1e6:.0f}M/yr) — "
            "monitor; checklist item 2.4"
        )

    return profile