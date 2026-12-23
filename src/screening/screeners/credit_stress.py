"""Credit / stress-recovery screener (Pre-Gate Track 4).

Premise: leveraged companies priced for bankruptcy that can still survive —
opportunistic entries during forced selling / credit stress.

Gates (all must pass):
    - market cap $100M–$10B (universe entry or enrichment)
    - net debt / EBITDA >= ``min_net_debt_ebitda`` (default 3x) — needs
      total debt, cash, and EBITDA; missing any fails (``no_debt_data``)
    - price down >= ``min_drop_pct`` (default 40%) from the 52-week high
    - survival cue: operating cash flow > 0 OR gross margin stable
      (|TTM - annual| < ``gm_stability_pp``, default 5 percentage points)

Ranking: net debt / EBITDA, descending (most leveraged first).

Requires ``PERIOD="1y"`` price history. Enrichment key:
``candidate.enrichment["valuation"]`` → EnrichmentMetrics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from ..metrics import TRADING_DAYS_52W, common_triage_metrics, pct_off_high
from ..models import Candidate, ScreenResult

NAME = "credit_stress"
PERIOD = "1y"
MIN_DAYS = 250

MIN_MCAP = 100_000_000.0
MAX_MCAP = 10_000_000_000.0


@dataclass(frozen=True)
class CreditStressOptions:
    """Tunable options for the credit-stress screener.

    Attributes:
        min_net_debt_ebitda: Minimum net debt / EBITDA multiple.
        min_mcap / max_mcap: Market-cap band in USD.
        min_drop_pct: Minimum % off the 52-week high.
        gm_stability_pp: Max absolute TTM-vs-annual gross-margin delta
            (percentage points) to count as "stable".
        min_history: Minimum trading days of price history.
    """

    min_net_debt_ebitda: float = 3.0
    min_mcap: float = MIN_MCAP
    max_mcap: float = MAX_MCAP
    min_drop_pct: float = 40.0
    gm_stability_pp: float = 5.0
    min_history: int = 250


OptionsClass = CreditStressOptions


def _net_debt_ebitda(total_debt, cash, ebitda) -> Optional[float]:
    """Compute (total_debt - cash) / EBITDA when all inputs are positive-EBITDA.

    Returns None when any input is missing or EBITDA <= 0 (a company with
    non-positive EBITDA is beyond the "leveraged but alive" premise).
    """
    if total_debt is None or cash is None or ebitda is None or ebitda <= 0:
        return None
    return (total_debt - cash) / ebitda


def screen(candidates: list[Candidate], **options: object) -> list[ScreenResult]:
    """Screen candidates for leveraged-but-surviving stress setups.

    Args:
        candidates: Candidates with price windows and ``valuation`` enrichment.
        **options: Optional overrides for CreditStressOptions fields.

    Returns:
        ScreenResults — passers sorted by net debt/EBITDA desc, then failures.
    """
    opts = CreditStressOptions(**options)  # type: ignore[arg-type]
    results: list[ScreenResult] = []

    for candidate in candidates:
        entry, prices = candidate.entry, candidate.prices
        valuation = (candidate.enrichment or {}).get("valuation")
        failures: list[str] = []

        triage = common_triage_metrics(prices, entry)
        mcap = entry.market_cap if entry.market_cap else (
            valuation.market_cap if valuation else None
        )
        drop = pct_off_high(prices, TRADING_DAYS_52W)
        nd_ebitda = (
            _net_debt_ebitda(
                valuation.total_debt, valuation.cash, valuation.ebitda_ttm
            )
            if valuation
            else None
        )
        ocf = valuation.operating_cash_flow if valuation else None
        gm_ttm = valuation.gross_margin_ttm if valuation else None
        gm_annual = valuation.gross_margin_annual if valuation else None
        gm_stable = (
            gm_ttm is not None
            and gm_annual is not None
            and abs(gm_ttm - gm_annual) < opts.gm_stability_pp
        )

        if len(prices) < opts.min_history:
            failures.append(f"history<{opts.min_history}")
        if mcap is None:
            failures.append("no_market_cap")
        elif not (opts.min_mcap <= mcap <= opts.max_mcap):
            failures.append("mcap_out_of_band")
        if nd_ebitda is None:
            failures.append("no_debt_data")
        elif nd_ebitda < opts.min_net_debt_ebitda:
            failures.append(f"nd_ebitda<{opts.min_net_debt_ebitda:g}x")
        if drop is None:
            failures.append("no_price_data")
        elif drop < opts.min_drop_pct:
            failures.append(f"drop<{opts.min_drop_pct:g}%")
        if not ((ocf is not None and ocf > 0) or gm_stable):
            failures.append("no_survival_cue")

        metrics = dict(triage)
        metrics.update(
            {
                "net_debt_ebitda": round(nd_ebitda, 2) if nd_ebitda is not None else None,
                "operating_cash_flow": ocf,
                "gross_margin_ttm": gm_ttm,
                "si_pct": None,
                "insider_buy_usd_60d": None,
            }
        )

        if failures:
            results.append(
                ScreenResult(
                    ticker=entry.ticker,
                    passed=False,
                    metrics=metrics,
                    rank_key=0.0,
                    reason=f"gates failed: {', '.join(failures)}",
                    failures=failures,
                )
            )
            continue

        survival = "OCF+" if (ocf is not None and ocf > 0) else "stable GM"
        reason = (
            f"net debt/EBITDA {nd_ebitda:.1f}x, down {drop:.0f}% from 52w high, "
            f"{survival} (mcap ${mcap / 1e9:.2f}B)"
        )
        results.append(
            ScreenResult(
                ticker=entry.ticker,
                passed=True,
                metrics=metrics,
                rank_key=nd_ebitda or 0.0,
                reason=reason,
            )
        )

    passed = [r for r in results if r.passed]
    failed = [r for r in results if not r.passed]
    passed.sort(key=lambda r: r.rank_key, reverse=True)
    return passed + failed