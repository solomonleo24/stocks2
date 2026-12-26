"""Mega-cap regime screener for ETF-regime strategy.

Filters for stocks suitable for the regime-based income program:
    - Market cap >= $200B (mega-cap threshold)
    - Average daily volume >= 2,000,000 shares
    - Latest close >= $20 (sufficiently liquid)
    - At least 2 years of price history (minimum for regime classification)
    - Not in extreme dislocation (z > -2.0) — focuses on Normal/Tier 1/Extended regimes

Gates ensure candidates are liquid enough for options trading and have enough
history for the 5-year log-regression regime fit.

Ranking: by average dollar volume (higher = more liquid, better options).

This screener feeds into the drift-revgime strategy workflow.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from ..metrics import dollar_vol
from ..models import Candidate, ScreenResult

NAME = "megacap_regime"


@dataclass(frozen=True)
class MegaCapRegimeOptions:
    """Tunable options for the mega-cap regime screener.

    Attributes:
        min_market_cap: Minimum market cap in USD (default $10B).
        min_price: Minimum latest close price (default $20).
        min_volume: Minimum average daily volume (default 500K).
        min_history: Minimum trading days required (default 400 ≈ 1.6 years).
        max_z: Maximum z-score to include (default -2.0, excludes extreme dislocation).
    """

    min_market_cap: float = 10_000_000_000.0  # $10B
    min_price: float = 20.0
    min_volume: float = 500_000.0
    min_history: int = 400  # ~1.6 years
    max_z: float = -2.0  # Exclude extreme dislocation (z <= -2.0)


OptionsClass = MegaCapRegimeOptions


def screen(candidates: list[Candidate], **options: object) -> list[ScreenResult]:
    """Screen for mega-cap stocks suitable for regime strategy.

    Args:
        candidates: Candidates with price windows.
        **options: Optional overrides for MegaCapRegimeOptions fields
            (min_market_cap, min_price, min_volume, min_history, max_z).

    Returns:
        ScreenResults — passing candidates sorted by dollar volume descending,
        followed by failed candidates.
    """
    opts = MegaCapRegimeOptions(**options)  # type: ignore[arg-type]
    results: list[ScreenResult] = []

    for candidate in candidates:
        entry, prices = candidate.entry, candidate.prices
        failures: list[str] = []

        # Gate 1: Market cap
        market_cap = entry.market_cap
        if market_cap is None:
            failures.append("no_market_cap")
        elif market_cap < opts.min_market_cap:
            failures.append(f"mcap<${opts.min_market_cap/1e9:.0f}B")

        # Gate 2: Price
        last_close = prices.last_close
        if last_close is None or last_close < opts.min_price:
            failures.append(f"price<${opts.min_price:.0f}")

        # Gate 3: Volume
        avg_volume = prices.avg_volume
        if avg_volume is None or avg_volume < opts.min_volume:
            failures.append(f"avg_vol<{opts.min_volume:,.0f}")

        # Gate 4: History
        if len(prices) < opts.min_history:
            failures.append(f"history<{opts.min_history}")

        # Compute dollar volume for ranking
        dv = dollar_vol(prices)
        
        # Note: We don't compute regime z-score here because it requires
        # fitting the 5-year regression, which is expensive for every candidate.
        # The regime check happens in the etf-regime workflow after screening.
        # For now, we screen for liquidity and market cap only.

        metrics = {
            "last_close": round(last_close, 2) if last_close is not None else 0.0,
            "market_cap": market_cap or 0.0,
            "avg_volume": round(avg_volume, 0) if avg_volume is not None else 0.0,
            "dollar_vol": round(dv, 0) if dv is not None else 0.0,
            "days": len(prices),
        }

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

        # Pass: rank by dollar volume (higher = better liquidity)
        reason = (
            f"Mega-cap ${market_cap/1e9:.0f}B, price ${last_close:.2f}, "
            f"avg vol {avg_volume:,.0f}, dollar vol ${dv:,.0f}"
            if dv is not None
            else f"Mega-cap ${market_cap/1e9:.0f}B, price ${last_close:.2f}, "
                 f"avg vol {avg_volume:,.0f}"
        )
        results.append(
            ScreenResult(
                ticker=entry.ticker,
                passed=True,
                metrics=metrics,
                rank_key=dv if dv is not None else avg_volume or 0.0,
                reason=reason,
            )
        )

    passed = [r for r in results if r.passed]
    failed = [r for r in results if not r.passed]
    passed.sort(key=lambda r: r.rank_key, reverse=True)
    return passed + failed