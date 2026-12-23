"""SMA reclaim screener — early trend-recovery detector.

Gates (all must pass):
    - price > ``min_price`` (default $5)
    - average daily volume >= ``min_volume`` (default 1,000,000)
    - at least ``min_history`` trading days of data (default 60)

Metric:
    A "reclaim" is a close that crosses from below to above the
    ``sma_window``-day simple moving average (default 50) within the last
    ``recent_days`` bars (default 5). The screener also records whether the
    longer ``slow_sma`` (default 200) has been reclaimed — a full double
    reclaim is a stronger signal. When the price window is too short for
    the slow SMA (the fetch pipeline defaults to ~6 months), the slow check
    degrades gracefully: candidates are screened for single reclaims only
    rather than gated out.

Ranking:
    Descending ``sma`` (50-day before 200-day), then ascending
    ``days_since`` — freshest reclaims first; double reclaims float to
    the top.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..models import Candidate, ScreenResult

NAME = "trend_reclaim"


@dataclass(frozen=True)
class TrendReclaimOptions:
    """Tunable options for the SMA reclaim screener.

    Attributes:
        sma_window: Fast SMA window in trading days (default 50).
        slow_sma: Slow SMA window in trading days (default 200, 0 disables).
        recent_days: How many recent bars may contain the cross (default 5).
        min_price: Minimum latest close price in USD.
        min_volume: Minimum average daily volume.
        min_history: Minimum trading days required.
    """

    sma_window: int = 50
    slow_sma: int = 200
    recent_days: int = 5
    min_price: float = 5.0
    min_volume: float = 1_000_000.0
    min_history: int = 60


def _sma_series(closes: list[float], window: int) -> list[float | None]:
    """Simple moving averages aligned to closes (None until window fills)."""
    out: list[float | None] = [None] * len(closes)
    running = 0.0
    for i, close in enumerate(closes):
        running += close
        if i >= window:
            running -= closes[i - window]
        if i >= window - 1:
            out[i] = running / window
    return out


OptionsClass = TrendReclaimOptions


def screen(candidates: list[Candidate], **options: object) -> list[ScreenResult]:
    """Screen candidates for recent SMA reclaim (trend-recovery) events.

    Args:
        candidates: Candidates with price windows.
        **options: Optional overrides for TrendReclaimOptions fields.

    Returns:
        ScreenResults — passing candidates sorted by recency (fresh first,
        double reclaims ranked above single), followed by failed candidates.
    """
    opts = TrendReclaimOptions(**options)  # type: ignore[arg-type]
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
        min_hist = max(opts.min_history, opts.sma_window + 1)
        if len(prices) < min_hist:
            failures.append(f"history<{min_hist}")

        metrics = {
            "days_since": float(opts.recent_days + 1),
            "last_close": round(last_close, 2) if last_close is not None else 0.0,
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

        closes = prices.closes
        sma = _sma_series(closes, opts.sma_window)
        # Degrade to single-reclaim mode when the window can't fill the slow SMA.
        slow_enabled = bool(opts.slow_sma) and len(closes) >= opts.slow_sma + 1
        slow = _sma_series(closes, opts.slow_sma) if slow_enabled else None

        reclaim_idx: int | None = None
        for i in range(len(closes) - opts.recent_days, len(closes)):
            if i < 1 or sma[i] is None or sma[i - 1] is None:
                continue
            if closes[i - 1] < sma[i - 1] and closes[i] >= sma[i]:
                reclaim_idx = i
                break

        if reclaim_idx is None:
            results.append(
                ScreenResult(
                    ticker=entry.ticker,
                    passed=False,
                    metrics=metrics,
                    rank_key=0.0,
                    reason=f"no {opts.sma_window}d SMA reclaim in last {opts.recent_days} bars",
                    failures=["no_reclaim"],
                )
            )
            continue

        days_since = len(closes) - 1 - reclaim_idx
        above_slow = bool(
            slow is not None and slow[reclaim_idx] is not None and closes[reclaim_idx] >= slow[reclaim_idx]
        )

        metrics["days_since"] = float(days_since)
        metrics["double_reclaim"] = 1.0 if above_slow else 0.0

        reason = (
            f"reclaimed {opts.sma_window}d SMA {days_since} bar(s) ago "
            f"(close ${last_close:.2f})"
            + (f" AND above {opts.slow_sma}d SMA (double reclaim)" if above_slow else "")
            + f", avg vol {avg_volume:,.0f}"
        )
        # Rank: double reclaims (2) > single (1); fresher (smaller days_since) first.
        rank_key = (2.0 if above_slow else 1.0) - days_since * 0.01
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