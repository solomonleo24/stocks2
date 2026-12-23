"""Insider-cluster inflection screener (Pre-Gate Track 1).

Premise: executives stepping in after a sell-off *before* fundamentals or
news turn — the highest signal-per-dollar track.

Universe: the OpenInsider market-wide purchase feed itself (tickers with
open-market buys in the lookback window), not the Nasdaq pull.

Gates (all must pass):
    - cluster conviction: >= ``min_buyers`` (3) distinct insiders OR
      >= ``min_aggregate_usd`` ($200k) in open-market purchases
    - price down >= ``min_drop_pct`` (default 15%) from the 52-week high
    - enough price history (``min_history`` bars, default 250)

Ranking: executive buys first, then cluster size, then aggregate dollars.

Requires ``PERIOD="1y"`` price history. Enrichment key:
``candidate.enrichment["insider"]`` →
:class:`src.openinsider.aggregate.InsiderClusterStats`.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..metrics import TRADING_DAYS_52W, common_triage_metrics, pct_off_high
from ..models import Candidate, ScreenResult

NAME = "insider_cluster"
PERIOD = "1y"
MIN_DAYS = 250


@dataclass(frozen=True)
class InsiderClusterOptions:
    """Tunable options for the insider-cluster screener.

    Attributes:
        min_buyers: Minimum distinct insider buyers (OR-gate with $).
        min_aggregate_usd: Minimum aggregate purchase dollars (OR-gate).
        min_drop_pct: Minimum % off the 52-week high.
        min_history: Minimum trading days of price history.
    """

    min_buyers: int = 3
    min_aggregate_usd: float = 200_000.0
    min_drop_pct: float = 15.0
    min_history: int = 250


OptionsClass = InsiderClusterOptions


def screen(candidates: list[Candidate], **options: object) -> list[ScreenResult]:
    """Screen candidates for insider-cluster inflection setups.

    Args:
        candidates: Candidates with price windows and ``insider`` enrichment
            (InsiderClusterStats). Candidates without stats fail.
        **options: Optional overrides for InsiderClusterOptions fields.

    Returns:
        ScreenResults — passers ranked exec-buys → cluster → $, then failures.
    """
    opts = InsiderClusterOptions(**options)  # type: ignore[arg-type]
    results: list[ScreenResult] = []

    for candidate in candidates:
        entry, prices = candidate.entry, candidate.prices
        stats = (candidate.enrichment or {}).get("insider")
        failures: list[str] = []

        triage = common_triage_metrics(prices, entry)
        drop = triage["pct_off_52w_high"]

        if len(prices) < opts.min_history:
            failures.append(f"history<{opts.min_history}")
        if stats is None:
            failures.append("no_insider_data")
        else:
            conviction = (
                stats.buyer_count >= opts.min_buyers
                or stats.aggregate_usd >= opts.min_aggregate_usd
            )
            if not conviction:
                failures.append(
                    f"no_conviction(buyers={stats.buyer_count},"
                    f"usd=${stats.aggregate_usd:,.0f})"
                )
        if drop is None:
            failures.append("no_price_data")
        elif drop < opts.min_drop_pct:
            failures.append(f"drop<{opts.min_drop_pct:g}%")

        metrics = dict(triage)
        metrics.update(
            {
                "insider_buy_usd_60d": round(stats.aggregate_usd, 2) if stats else None,
                "insider_count": stats.buyer_count if stats else None,
                "exec_buys": stats.exec_buy_count if stats else None,
                "insider_cluster": bool(stats.cluster) if stats else None,
                "si_pct": None,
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

        assert stats is not None  # narrowed by the no_insider_data gate
        rank_key = (
            (1_000_000.0 if stats.exec_buy_count > 0 else 0.0)
            + stats.buyer_count * 1_000.0
            + stats.aggregate_usd / 1_000_000.0
        )
        exec_note = f", {stats.exec_buy_count} exec buy(s)" if stats.exec_buy_count else ""
        cluster_note = ", cluster" if stats.cluster else ""
        reason = (
            f"{stats.buyer_count} insider buyers${stats.aggregate_usd:,.0f}"
            f"{exec_note}{cluster_note}, down {drop:.0f}% from 52w high"
        )
        results.append(
            ScreenResult(
                ticker=entry.ticker,
                passed=True,
                metrics=metrics,
                rank_key=rank_key,
                reason=reason,
            )
        )

    passed = [r for r in results if r.passed]
    failed = [r for r in results if not r.passed]
    passed.sort(key=lambda r: r.rank_key, reverse=True)
    return passed + failed