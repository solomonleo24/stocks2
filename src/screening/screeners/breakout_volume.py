"""Volume-confirmed breakout screener.

Gates (all must pass):
    - price > ``min_price`` (default $5)
    - average daily volume >= ``min_volume`` (default 1,000,000)
    - at least ``min_history`` trading days of data (default 60)

Metric:
    Latest close vs the prior ``breakout_window``-day high (default 20),
    confirmed when the breakout day's volume is >= ``vol_multiplier`` times
    the trailing average volume. A name passes when the latest close is at
    or above ``close_ratio`` of the breakout level (default 1.0 = new high)
    AND the recent volume condition holds within the last ``confirm_days``
    bars.

Ranking:
    Descending ``vol_ratio`` (breakout-day volume / trailing average) —
    the strongest volume expansion ranks first.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..models import Candidate, ScreenResult

NAME = "breakout_volume"


@dataclass(frozen=True)
class BreakoutVolumeOptions:
    """Tunable options for the breakout screener.

    Attributes:
        breakout_window: Trading days for the prior-high window (default 20).
        close_ratio: Fraction of the prior high the close must reach (default 1.0).
        vol_multiplier: Volume multiple of trailing average required (default 1.5).
        confirm_days: Bars after the high where volume confirmation may fire (default 5).
        min_price: Minimum latest close price in USD.
        min_volume: Minimum average daily volume.
        min_history: Minimum trading days required.
    """

    breakout_window: int = 20
    close_ratio: float = 1.0
    vol_multiplier: float = 1.5
    confirm_days: int = 5
    min_price: float = 5.0
    min_volume: float = 1_000_000.0
    min_history: int = 60


OptionsClass = BreakoutVolumeOptions


def screen(candidates: list[Candidate], **options: object) -> list[ScreenResult]:
    """Screen candidates for volume-confirmed breakouts above recent highs.

    Args:
        candidates: Candidates with price windows.
        **options: Optional overrides for BreakoutVolumeOptions fields.

    Returns:
        ScreenResults — passing candidates sorted by vol_ratio descending,
        followed by failed candidates.
    """
    opts = BreakoutVolumeOptions(**options)  # type: ignore[arg-type]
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
        if len(prices) < opts.min_history + opts.breakout_window:
            failures.append(f"history<{opts.min_history + opts.breakout_window}")

        metrics = {
            "vol_ratio": 0.0,
            "last_close": round(last_close, 2) if last_close is not None else 0.0,
            "prior_high": 0.0,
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

        # Prior high excludes the last bar; look for volume-confirmed
        # breakout closes within the confirmation window.
        closes = prices.closes
        highs = prices.highs
        volumes = prices.volumes
        best: tuple[float, float, float] | None = None  # (vol_ratio, level, close)

        for i in range(len(closes) - opts.confirm_days, len(closes)):
            prior_window = highs[max(0, i - opts.breakout_window) : i]
            if not prior_window:
                continue
            prior_high = max(prior_window)
            level = prior_high * opts.close_ratio
            if closes[i] >= level:
                base_vol = sum(volumes[max(0, i - 20) : i]) / min(20, i) if i > 0 else 0.0
                if base_vol > 0:
                    ratio = volumes[i] / base_vol
                    if ratio >= opts.vol_multiplier and (best is None or ratio > best[0]):
                        best = (ratio, level, closes[i])

        if best is None:
            results.append(
                ScreenResult(
                    ticker=entry.ticker,
                    passed=False,
                    metrics=metrics,
                    rank_key=0.0,
                    reason=(
                        f"no volume-confirmed breakout above {opts.breakout_window}d high "
                        f"(>= {opts.vol_multiplier:g}x vol in last {opts.confirm_days} bars)"
                    ),
                    failures=["no_breakout"],
                )
            )
            continue

        vol_ratio, level, close_px = best
        metrics["vol_ratio"] = round(vol_ratio, 2)
        metrics["prior_high"] = round(level, 2)

        reason = (
            f"breakout: close ${close_px:.2f} >= {opts.breakout_window}d level ${level:.2f} "
            f"on {vol_ratio:.1f}x avg volume, avg vol {avg_volume:,.0f}"
        )
        results.append(
            ScreenResult(
                ticker=entry.ticker,
                passed=True,
                metrics=metrics,
                rank_key=vol_ratio,
                reason=reason,
            )
        )

    passed = [r for r in results if r.passed]
    failed = [r for r in results if not r.passed]
    passed.sort(key=lambda r: r.rank_key, reverse=True)
    return passed + failed