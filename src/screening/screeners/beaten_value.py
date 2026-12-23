"""Beaten-down value screener (Pre-Gate Track 2).

Premise: deep discount vs. history with a market that is overly pessimistic.

Gates (all must pass):
    - market cap $100M–$10B (universe entry or enrichment)
    - price down >= ``min_drop_pct`` (default 35%) from the 5-year high
    - at least one cheap multiple: EV/EBITDA < ``max_ev_ebitda`` (8) OR
      P/B < ``max_pb`` (1.2) OR P/S < ``max_ps`` (1.0) — missing valuation
      data fails the gate (``no_valuation_data``)
    - 30-day average dollar volume >= ``min_dollar_vol`` ($500k)

Ranking: cheapest qualifying multiple (lower is better — stored negated so
descending rank puts the cheapest first).

Requires ``PERIOD="5y"`` price history (see :mod:`src.screening.fetch`).
Enrichment key: ``candidate.enrichment["valuation"]`` →
:class:`src.screening.enrich.EnrichmentMetrics`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from ..metrics import TRADING_DAYS_5Y, common_triage_metrics, dollar_vol
from ..models import Candidate, ScreenResult

NAME = "beaten_value"
PERIOD = "5y"
MIN_DAYS = 1000

MIN_MCAP = 100_000_000.0
MAX_MCAP = 10_000_000_000.0


@dataclass(frozen=True)
class BeatenValueOptions:
    """Tunable options for the beaten-down value screener.

    Attributes:
        min_drop_pct: Minimum % off the 5-year high.
        min_mcap / max_mcap: Market-cap band in USD.
        max_ev_ebitda: Cheap-multiple ceiling for EV/EBITDA.
        max_pb: Cheap-multiple ceiling for P/B.
        max_ps: Cheap-multiple ceiling for P/S.
        min_dollar_vol: Minimum 30-day average dollar volume.
        min_history: Minimum trading days of price history.
    """

    min_drop_pct: float = 35.0
    min_mcap: float = MIN_MCAP
    max_mcap: float = MAX_MCAP
    max_ev_ebitda: float = 8.0
    max_pb: float = 1.2
    max_ps: float = 1.0
    min_dollar_vol: float = 500_000.0
    min_history: int = 500


OptionsClass = BeatenValueOptions


def _best_multiple(ev_ebitda, pb, ps, opts) -> tuple[Optional[float], str]:
    """Return (best qualifying score, label) or (None, "").

    Only multiples strictly below their ceiling qualify. The score is how
    far below the ceiling the multiple sits (0..1, higher = cheaper), so
    the ranking key puts the cheapest qualifier first.
    """
    best: Optional[float] = None
    label = ""
    checks = (
        ("EV/EBITDA", ev_ebitda, opts.max_ev_ebitda),
        ("P/B", pb, opts.max_pb),
        ("P/S", ps, opts.max_ps),
    )
    for name, value, ceiling in checks:
        if value is None or value <= 0 or value >= ceiling:
            continue
        score = (ceiling - value) / ceiling
        if best is None or score > best:
            best = score
            label = name
    return best, label


def screen(candidates: list[Candidate], **options: object) -> list[ScreenResult]:
    """Screen candidates for deep-discount value setups.

    Args:
        candidates: Candidates with price windows and ``valuation`` enrichment.
        **options: Optional overrides for BeatenValueOptions fields.

    Returns:
        ScreenResults — passers sorted cheapest-multiple first, then failures.
    """
    opts = BeatenValueOptions(**options)  # type: ignore[arg-type]
    results: list[ScreenResult] = []

    for candidate in candidates:
        entry, prices = candidate.entry, candidate.prices
        valuation = (candidate.enrichment or {}).get("valuation")
        failures: list[str] = []

        triage = common_triage_metrics(prices, entry)
        mcap = entry.market_cap if entry.market_cap else (
            valuation.market_cap if valuation else None
        )
        drop = triage["pct_off_5y_high"]
        dv = dollar_vol(prices, 30)

        if len(prices) < opts.min_history:
            failures.append(f"history<{opts.min_history}")
        if mcap is None:
            failures.append("no_market_cap")
        elif not (opts.min_mcap <= mcap <= opts.max_mcap):
            failures.append("mcap_out_of_band")
        if drop is None:
            failures.append("no_price_data")
        elif drop < opts.min_drop_pct:
            failures.append(f"drop<{opts.min_drop_pct:g}%")
        if dv is None or dv < opts.min_dollar_vol:
            failures.append("low_dollar_vol")

        ev_ebitda = valuation.ev_ebitda if valuation else None
        pb = valuation.pb if valuation else None
        ps = valuation.ps_ttm if valuation else None
        best, label = _best_multiple(ev_ebitda, pb, ps, opts)
        if best is None:
            if valuation is None:
                failures.append("no_valuation_data")
            else:
                failures.append("no_cheap_multiple")

        metrics = dict(triage)
        metrics.update(
            {
                "ev_ebitda": ev_ebitda,
                "pb": pb,
                "ps_ttm": ps,
                "best_multiple": label or None,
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

        reason = (
            f"down {drop:.0f}% from 5y high, {label} cheap "
            f"(mcap ${mcap / 1e9:.2f}B, $vol ${dv:,.0f}/day)"
        )
        results.append(
            ScreenResult(
                ticker=entry.ticker,
                passed=True,
                metrics=metrics,
                rank_key=best or 0.0,  # normalized cheapness score; higher = cheaper
                reason=reason,
            )
        )

    passed = [r for r in results if r.passed]
    failed = [r for r in results if not r.passed]
    passed.sort(key=lambda r: r.rank_key, reverse=True)
    return passed + failed