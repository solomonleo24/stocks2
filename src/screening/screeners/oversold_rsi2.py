"""RSI(2) oversold screener.

Gates (all must pass):
    - price > ``min_price`` (default $5)
    - average daily volume >= ``min_volume`` (default 1,000,000)
    - at least ``min_history`` trading days of data (default 60)

Metric:
    ``rsi2`` — Wilder RSI with a 2-period lookback on daily closes.
    Values <= ``buy_rsi`` (default 10) flag short-term oversold conditions
    (the same trigger the ``rsi2_pullback`` signal strategy buys on).

Ranking:
    Ascending ``rsi2`` — the most oversold names rank first. Passing results
    come first; failed candidates are appended (unranked) for reporting.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..models import Candidate, ScreenResult

NAME = "oversold_rsi2"


@dataclass(frozen=True)
class OversoldRsi2Options:
    """Tunable options for the RSI(2) oversold screener.

    Attributes:
        rsi_period: RSI lookback period (default 2).
        buy_rsi: RSI value at or below which a name passes (default 10).
        min_price: Minimum latest close price in USD.
        min_volume: Minimum average daily volume.
        min_history: Minimum trading days required.
    """

    rsi_period: int = 2
    buy_rsi: float = 10.0
    min_price: float = 5.0
    min_volume: float = 1_000_000.0
    min_history: int = 60


def _wilder_rsi(closes: list[float], period: int) -> float | None:
    """Compute Wilder's RSI over closes; return None if not enough data."""
    if len(closes) < period + 1:
        return None
    gains, losses = [], []
    for prev, cur in zip(closes[:-1], closes[1:]):
        change = cur - prev
        gains.append(max(change, 0.0))
        losses.append(max(-change, 0.0))

    avg_gain = sum(gains[:period]) / period
    avg_loss = sum(losses[:period]) / period
    for g, l in zip(gains[period:], losses[period:]):
        avg_gain = (avg_gain * (period - 1) + g) / period
        avg_loss = (avg_loss * (period - 1) + l) / period

    if avg_loss == 0:
        return 100.0
    rs = avg_gain / avg_loss
    return 100.0 - 100.0 / (1.0 + rs)


OptionsClass = OversoldRsi2Options


def screen(candidates: list[Candidate], **options: object) -> list[ScreenResult]:
    """Screen candidates for short-term RSI(2) oversold conditions.

    Args:
        candidates: Candidates with price windows.
        **options: Optional overrides for OversoldRsi2Options fields
            (rsi_period, buy_rsi, min_price, min_volume, min_history).

    Returns:
        ScreenResults — passing candidates sorted by rsi2 ascending
        (most oversold first), followed by failed candidates.
    """
    opts = OversoldRsi2Options(**options)  # type: ignore[arg-type]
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

        rsi2 = _wilder_rsi(prices.closes, opts.rsi_period)

        metrics = {
            "rsi2": round(rsi2, 2) if rsi2 is not None else -1.0,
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

        if rsi2 is None or rsi2 > opts.buy_rsi:
            results.append(
                ScreenResult(
                    ticker=entry.ticker,
                    passed=False,
                    metrics=metrics,
                    rank_key=0.0,
                    reason=f"rsi2 {rsi2:.1f} > {opts.buy_rsi:g} (not oversold)",
                    failures=["rsi2_above_threshold"],
                )
            )
            continue

        reason = (
            f"RSI({opts.rsi_period})={rsi2:.1f} <= {opts.buy_rsi:g} — oversold "
            f"(close ${last_close:.2f}), avg vol {avg_volume:,.0f}"
        )
        results.append(
            ScreenResult(
                ticker=entry.ticker,
                passed=True,
                metrics=metrics,
                rank_key=100.0 - rsi2,
                reason=reason,
            )
        )

    passed = [r for r in results if r.passed]
    failed = [r for r in results if not r.passed]
    passed.sort(key=lambda r: r.rank_key, reverse=True)
    return passed + failed