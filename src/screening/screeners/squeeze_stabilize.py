"""Short-squeeze fuel screener (Pre-Gate Track 3).

Premise: heavily shorted names showing early stabilization (GME-style
setups) — short interest is the fuel, stabilization is the timing cue.

Gates (all must pass):
    - market cap $100M–$10B (universe entry or enrichment)
    - short interest >= ``min_si_pct`` (default 8%) of float
    - stabilization: price >= ``min_off_low_pct`` (default 10%) off the
      52-week low OR 30-bar return > 0
    - enough price history (``min_history`` bars, default 250)

Ranking: short interest % of float, descending.

Requires ``PERIOD="1y"`` price history. Enrichment key:
``candidate.enrichment["valuation"]`` → EnrichmentMetrics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from ..metrics import (
    TRADING_DAYS_30,
    TRADING_DAYS_52W,
    common_triage_metrics,
    pct_off_low,
    ret_pct,
)
from ..models import Candidate, ScreenResult

NAME = "squeeze_stabilize"
PERIOD = "1y"
MIN_DAYS = 250

MIN_MCAP = 100_000_000.0
MAX_MCAP = 10_000_000_000.0


@dataclass(frozen=True)
class SqueezeStabilizeOptions:
    """Tunable options for the squeeze-fuel screener.

    Attributes:
        min_si_pct: Minimum short interest as % of float.
        min_mcap / max_mcap: Market-cap band in USD.
        min_off_low_pct: Minimum % off the 52-week low (stabilization cue).
        min_history: Minimum trading days of price history.
    """

    min_si_pct: float = 8.0
    min_mcap: float = MIN_MCAP
    max_mcap: float = MAX_MCAP
    min_off_low_pct: float = 10.0
    min_history: int = 250


OptionsClass = SqueezeStabilizeOptions


def screen(candidates: list[Candidate], **options: object) -> list[ScreenResult]:
    """Screen candidates for heavily-shorted names that are stabilizing.

    Args:
        candidates: Candidates with price windows and ``valuation`` enrichment.
        **options: Optional overrides for SqueezeStabilizeOptions fields.

    Returns:
        ScreenResults — passers sorted by SI % descending, then failures.
    """
    opts = SqueezeStabilizeOptions(**options)  # type: ignore[arg-type]
    results: list[ScreenResult] = []

    for candidate in candidates:
        entry, prices = candidate.entry, candidate.prices
        valuation = (candidate.enrichment or {}).get("valuation")
        failures: list[str] = []

        triage = common_triage_metrics(prices, entry)
        mcap = entry.market_cap if entry.market_cap else (
            valuation.market_cap if valuation else None
        )
        si_pct: Optional[float] = valuation.short_pct_float if valuation else None
        off_low = pct_off_low(prices, TRADING_DAYS_52W)
        ret30 = ret_pct(prices, TRADING_DAYS_30)

        if len(prices) < opts.min_history:
            failures.append(f"history<{opts.min_history}")
        if mcap is None:
            failures.append("no_market_cap")
        elif not (opts.min_mcap <= mcap <= opts.max_mcap):
            failures.append("mcap_out_of_band")
        if si_pct is None:
            failures.append("no_si_data")
        elif si_pct < opts.min_si_pct:
            failures.append(f"si<{opts.min_si_pct:g}%")

        stabilized = (off_low is not None and off_low >= opts.min_off_low_pct) or (
            ret30 is not None and ret30 > 0
        )
        if not stabilized:
            failures.append("not_stabilizing")

        metrics = dict(triage)
        metrics.update(
            {
                "si_pct": round(si_pct, 2) if si_pct is not None else None,
                "pct_off_52w_low": round(off_low, 2) if off_low is not None else None,
                "ret_30d": round(ret30, 2) if ret30 is not None else None,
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

        reason = (
            f"SI {si_pct:.1f}% of float, "
            + (
                f"{off_low:.0f}% off 52w low"
                if off_low is not None and off_low >= opts.min_off_low_pct
                else f"+{ret30:.1f}% over 30d"
            )
            + f" (mcap ${mcap / 1e9:.2f}B)"
        )
        results.append(
            ScreenResult(
                ticker=entry.ticker,
                passed=True,
                metrics=metrics,
                rank_key=si_pct or 0.0,
                reason=reason,
            )
        )

    passed = [r for r in results if r.passed]
    failed = [r for r in results if not r.passed]
    passed.sort(key=lambda r: r.rank_key, reverse=True)
    return passed + failed