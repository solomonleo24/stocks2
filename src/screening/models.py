"""Data structures for the screening pipeline.

Defines the types that flow between screening units:

- ``UniverseEntry`` — a ticker plus universe metadata (from the Nasdaq API
  or a CLI ``--tickers`` override).
- ``PriceWindow`` — a daily OHLCV window for one ticker.
- ``Candidate`` — a universe entry paired with its price window.
- ``ScreenResult`` — a screener's verdict for one candidate, including the
  rank key used for ordering and a human-readable reason string.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class UniverseEntry:
    """A ticker selected for screening, with universe metadata.

    Attributes:
        ticker: Stock ticker symbol (uppercase).
        name: Company name (may be empty for ``--tickers`` overrides).
        sector: GICS-style sector label (may be empty).
        exchange: Listing exchange (e.g. "Nasdaq NM").
        market_cap: Market capitalization in USD, or None if unknown.
        volume: Latest daily volume reported by the source, or None.
        last_price: Last sale price reported by the source, or None.
    """

    ticker: str
    name: str = ""
    sector: str = ""
    exchange: str = ""
    market_cap: Optional[float] = None
    volume: Optional[float] = None
    last_price: Optional[float] = None


@dataclass(frozen=True)
class PriceWindow:
    """Daily OHLCV window for a single ticker, ordered oldest to newest.

    Attributes:
        ticker: Stock ticker symbol (uppercase).
        dates: Date strings (YYYY-MM-DD), ascending.
        closes: Close prices, aligned with dates.
        highs: High prices, aligned with dates.
        lows: Low prices, aligned with dates.
        volumes: Traded volume, aligned with dates.
    """

    ticker: str
    dates: list[str]
    closes: list[float]
    highs: list[float]
    lows: list[float]
    volumes: list[int]

    def __len__(self) -> int:
        """Return the number of trading days in the window."""
        return len(self.dates)

    @property
    def last_close(self) -> Optional[float]:
        """Return the most recent close, or None if the window is empty."""
        return self.closes[-1] if self.closes else None

    @property
    def avg_volume(self) -> Optional[float]:
        """Return the mean daily volume, or None if the window is empty."""
        return sum(self.volumes) / len(self.volumes) if self.volumes else None


@dataclass(frozen=True)
class Candidate:
    """A universe entry paired with its fetched price window.

    Attributes:
        entry: The universe entry for this ticker.
        prices: Daily OHLCV window.
        enrichment: Optional non-price data attached by the orchestrator,
            keyed by consumer: ``"valuation"`` →
            :class:`src.screening.enrich.EnrichmentMetrics` and
            ``"insider"`` →
            :class:`src.openinsider.aggregate.InsiderClusterStats`.
            Screeners treat a missing key as ``no_data`` (never crash).
    """

    entry: UniverseEntry
    prices: PriceWindow
    enrichment: dict = field(default_factory=dict)


@dataclass
class ScreenResult:
    """A screener's verdict for one candidate.

    Attributes:
        ticker: Stock ticker symbol.
        passed: True if the candidate cleared all screener gates.
        metrics: Raw screen metrics (e.g. drop_pct, avg_volume).
        rank_key: Value used for ranking (higher is better).
        reason: Human-readable explanation for the result/reason string.
        failures: Gate names the candidate failed (empty when passed).
    """

    ticker: str
    passed: bool
    metrics: dict[str, float]
    rank_key: float
    reason: str
    failures: list[str] = field(default_factory=list)