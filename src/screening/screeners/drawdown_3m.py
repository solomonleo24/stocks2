"""Drawdown-from-3-month-high screener.

Gates (all must pass):
    - price > ``min_price`` (default $5)
    - average daily volume >= ``min_volume`` (default 1,000,000)
    - at least ``min_history`` trading days of data (default 60)

Metric:
    ``drop_pct`` — percentage drop of the latest close from the highest high
    over the trailing ``lookback`` trading days (default 63 ≈ 3 months).

Ranking:
    Descending ``drop_pct`` — steeper drop ranks first. Passing results come
    first; failed candidates are appended (unranked) for reporting.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..models import Candidate, ScreenResult

NAME = "drawdown_3m"


@dataclass(frozen=True)
class Drawdown3MOptions:
    """Tunable options for the drawdown screener.

    Attributes:
        lookback: Trading days in the high-water window (default 63 ≈ 3 months).
        min_price: Minimum latest close price in USD.
        min_volume: Minimum average daily volume.
        min_history: Minimum trading days required.
    """

    lookback: int = 63
    min_price: float = 5.0
    min_volume: float = 1_000_000.0
    min_history: int = 60


OptionsClass = Drawdown3MOptions


def screen(candidates: list[Candidate], **options: object) -> list[ScreenResult]:
    """Screen candidates for drawdown from their 3-month high.

    Args:
        candidates: Candidates with price windows.
        **options: Optional overrides for Drawdown3MOptions fields
            (lookback, min_price, min_volume, min_history).

    Returns:
        ScreenResults — passing candidates sorted by drop_pct descending,
        followed by failed candidates.
    """
    opts = Drawdown3MOptions(**options)  # type: ignore[arg-type]
    results: list[ScreenResult] = []

    for candidate in candidates:
        entry, prices = candidate.entry, candidate.prices
        failures: list[str] = []

        last_close = prices.last_close
        avg_volume = prices.avg_volume

        if last_close is None or last_close <= opts.min_price:
            failures.append(f"price<=${opts.min_price:g}")
        if avg_volume is None or avg_volume < opts.min_volume:
            failures.append(f"avg_vol<{opts.min_volume:,.0f}")
        if len(prices) < opts.min_history:
            failures.append(f"history<{opts.min_history}")

        window = prices.highs[-opts.lookback :] if prices.highs else []
        recent_high = max(window) if window else 0.0
        drop_pct = (
            (recent_high - last_close) / recent_high * 100.0
            if recent_high > 0 and last_close is not None
            else 0.0
        )

        metrics = {
            "drop_pct": round(drop_pct, 2),
            "last_close": round(last_close, 2) if last_close is not None else 0.0,
            "recent_high": round(recent_high, 2),
            "avg_volume": round(avg_volume, 0) if avg_volume is not None else 0.0,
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

        reason = (
            f"dropped {drop_pct:.1f}% from {opts.lookback}-day high "
            f"(${recent_high:.2f} → ${last_close:.2f}), avg vol {avg_volume:,.0f}"
            if avg_volume is not None
            else f"dropped {drop_pct:.1f}% from {opts.lookback}-day high"
        )
        results.append(
            ScreenResult(
                ticker=entry.ticker,
                passed=True,
                metrics=metrics,
                rank_key=drop_pct,
                reason=reason,
            )
        )

    passed = [r for r in results if r.passed]
    failed = [r for r in results if not r.passed]
    passed.sort(key=lambda r: r.rank_key, reverse=True)
    return passed + failed