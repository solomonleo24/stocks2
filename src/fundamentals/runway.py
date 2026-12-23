"""Cash runway stress analysis under a zero-growth scenario.

Answers the question: *if growth stops today, can the company survive
the next two years on its liquid assets alone?*

This feeds a **hard gate** in the verdict pipeline (``verdict_node``):
when ``gate_passed`` is False — the company is burning cash and its
liquid assets (cash + short-term investments) last less than
``MIN_RUNWAY_YEARS`` at the current burn rate — the ticker is dismissed
with a deterministic DISTRESSED verdict, without consulting the LLM.

This is a flag, not a sizing tool. The runway estimate is deliberately
static (``liquid / burn``): it assumes zero growth, constant burn, and
no refinancing or capital raises. Debt maturities are reported as
context (``st_debt_coverage``) but never gate on their own.

Missing data never blocks: if inputs are absent, ``gate_passed`` is
True and the gap is recorded in ``stress_reasons``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from .dataclass import Fundamental

logger = logging.getLogger(__name__)

# Hard-gate threshold: a burning company whose liquid assets last less
# than this many years at the current burn rate is dismissed.
MIN_RUNWAY_YEARS = 2.0


@dataclass
class CashRunway:
    """Balance-sheet stress metrics under a zero-growth scenario.

    Attributes:
        ticker: Stock ticker symbol.
        liquid_assets: Cash + short-term investments (most recent year).
        annual_burn: Estimated annual cash burn. ``max(0, -TTM FCF)``
            plus dividends paid when FCF is negative (a payer draining
            cash is still burning). None when burn cannot be estimated.
        runway_years: ``liquid_assets / annual_burn``. None when the
            company is not burning cash or inputs are missing.
        burn_trend: Direction of FCF over the last fiscal years —
            "WORSENING", "STABLE", "IMPROVING", or "UNKNOWN".
        st_debt_coverage: ``liquid_assets / short_term_debt``. Context
            only; never gates. None when no short-term debt or inputs.
        stress_reasons: Human-readable notes about gate failures and
            balance-sheet stress.
        gate_passed: False only when the company is burning cash and
            runway is below ``min_runway_years``. Missing data passes.
    """

    ticker: str
    liquid_assets: Optional[float] = None
    annual_burn: Optional[float] = None
    runway_years: Optional[float] = None
    burn_trend: str = "UNKNOWN"
    st_debt_coverage: Optional[float] = None
    stress_reasons: list[str] = field(default_factory=list)
    gate_passed: bool = True

    @classmethod
    def from_fundamental(
        cls,
        fundamental: "Fundamental",
        ttm_fcf: Optional[float] = None,
        history_fcf: Optional[list[float]] = None,
        min_runway_years: float = MIN_RUNWAY_YEARS,
    ) -> "CashRunway":
        """Build a CashRunway check from fundamental data.

        Prefers ``ttm_fcf`` (trailing twelve months, fresher) for the
        burn estimate and falls back to the most recent 10-K FCF. When
        FCF is negative, dividends paid are added to the burn.

        Args:
            fundamental: Current-year Fundamental object.
            ttm_fcf: Trailing twelve months free cash flow, if known.
            history_fcf: Oldest-first list of annual FCF values used
                only to classify ``burn_trend`` (context, never gates).
            min_runway_years: Hard-gate threshold in years.

        Returns:
            CashRunway with gate verdict and stress reasons.
        """
        raw = fundamental.financials
        ticker = fundamental.ticker.upper()

        liquid = (raw.cash_and_cash_equivalents or 0) + (
            raw.short_term_investments or 0
        )
        has_liquid_data = (
            raw.cash_and_cash_equivalents is not None
            or raw.short_term_investments is not None
        )

        # --- Burn: prefer TTM, fall back to latest fiscal year FCF ---
        annual_fcf = ttm_fcf if ttm_fcf is not None else raw.free_cash_flow
        burn: Optional[float] = None
        if annual_fcf is not None:
            burn = max(0.0, -annual_fcf)
            if annual_fcf < 0:
                # A cash drainer paying dividends is still burning.
                burn += raw.dividends_paid or 0

        runway_years = liquid / burn if (burn is not None and burn > 0) else None

        # --- Short-term debt coverage (context only) ---
        st_debt_coverage = None
        if raw.short_term_debt and raw.short_term_debt > 0 and has_liquid_data:
            st_debt_coverage = liquid / raw.short_term_debt

        # --- Burn trend from fiscal-year FCF history ---
        burn_trend = _classify_trend(history_fcf) if burn else "UNKNOWN"

        # --- Gate + stress reasons ---
        reasons: list[str] = []
        gate_passed = True
        if burn is None:
            reasons.append("burn unknown (no FCF data) — gate not evaluated")
        elif burn > 0:
            assert runway_years is not None
            if runway_years < min_runway_years:
                gate_passed = False
                reasons.append(
                    f"zero-growth runway {runway_years:.1f}y < "
                    f"{min_runway_years:.0f}y "
                    f"(liquid ${_fmt(liquid)}, burn ${_fmt(burn)}/yr)"
                )
            if st_debt_coverage is not None and st_debt_coverage < 1.0:
                reasons.append(
                    f"liquid assets cover only {st_debt_coverage:.1f}x "
                    "short-term debt while burning cash"
                )
            if burn_trend == "WORSENING":
                reasons.append("burn accelerating")
        # FCF >= 0 → no burn → gate passes silently.

        return cls(
            ticker=ticker,
            liquid_assets=liquid if has_liquid_data else None,
            annual_burn=burn,
            runway_years=runway_years,
            burn_trend=burn_trend,
            st_debt_coverage=st_debt_coverage,
            stress_reasons=reasons,
            gate_passed=gate_passed,
        )

    def to_dict(self) -> dict:
        """Return as a flat dictionary for reports/debugging."""
        return {
            "ticker": self.ticker,
            "liquid_assets": self.liquid_assets,
            "annual_burn": self.annual_burn,
            "runway_years": (
                round(self.runway_years, 2)
                if self.runway_years is not None
                else None
            ),
            "burn_trend": self.burn_trend,
            "st_debt_coverage": (
                round(self.st_debt_coverage, 2)
                if self.st_debt_coverage is not None
                else None
            ),
            "stress_reasons": list(self.stress_reasons),
            "gate_passed": self.gate_passed,
        }


def fetch_ttm_fcf(ticker: str) -> Optional[float]:
    """Fetch trailing-twelve-months free cash flow from yfinance.

    Sums the ``Free Cash Flow`` row of the last four quarters of the
    quarterly cash-flow statement. Returns None on any failure so the
    caller can fall back to 10-K FCF.

    Args:
        ticker: Stock ticker symbol (e.g., "AAPL").

    Returns:
        TTM free cash flow, or None if unavailable.
    """
    try:
        import yfinance as yf

        yf_ticker = yf.Ticker(ticker.upper())
        qcf = yf_ticker.quarterly_cashflow
        if qcf is None or qcf.empty or "Free Cash Flow" not in qcf.index:
            return None
        row = qcf.loc["Free Cash Flow"].dropna()
        if row.empty:
            return None
        return float(row.iloc[-4:].sum())
    except Exception as e:
        logger.warning("TTM FCF fetch failed for %s: %s", ticker, e)
        return None


def _classify_trend(history_fcf: Optional[list[float]]) -> str:
    """Classify FCF direction over an oldest-first history.

    Args:
        history_fcf: Oldest-first annual FCF values (None entries
            already filtered by the caller).

    Returns:
        "WORSENING" if the newest FCF is below the oldest,
        "IMPROVING" if above, else "STABLE". "UNKNOWN" with < 2 points.
    """
    if not history_fcf or len(history_fcf) < 2:
        return "UNKNOWN"
    delta = history_fcf[-1] - history_fcf[0]
    if delta < 0:
        return "WORSENING"
    if delta > 0:
        return "IMPROVING"
    return "STABLE"


def _fmt(value: float) -> str:
    """Format a dollar amount compactly for stress-reason strings."""
    abs_val = abs(value)
    if abs_val >= 1e9:
        return f"{value / 1e9:.2f}B"
    if abs_val >= 1e6:
        return f"{value / 1e6:.0f}M"
    return f"{value:,.0f}"