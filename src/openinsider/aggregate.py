"""Aggregate OpenInsider market-wide purchases into per-ticker cluster stats.

Consumes the parsed trade rows from :mod:`src.openinsider.scraper` and
collapses them into one :class:`InsiderClusterStats` per ticker over a
lookback window — the input for the ``insider_cluster`` Pre-Gate screener.
"""

from __future__ import annotations

from datetime import date, timedelta

from pydantic import BaseModel

# Insider titles that mark a buy as "executive" — CEO/CFO/Chairman-class
# insiders stepping in carry the highest signal per the track premise.
EXEC_TITLES = ("CEO", "CFO", "COO", "CHAIRMAN", "CHAIR", "PRESIDENT")

# A cluster of this many distinct buyers within the window is a strong
# conviction signal.
CLUSTER_MIN_BUYERS = 5


class InsiderClusterStats(BaseModel):
    """Per-ticker aggregation of open-market insider purchases.

    Attributes:
        ticker: Stock ticker symbol.
        buyer_count: Distinct insider names that bought in the window.
        trade_count: Number of purchase transactions in the window.
        aggregate_usd: Sum of purchase dollar values in the window
            (transactions with no value contribute 0).
        exec_buy_count: Purchases by CEO/CFO/COO/Chairman/President titles.
        cluster: True when ``buyer_count`` >= CLUSTER_MIN_BUYERS.
        first_buy: Earliest trade date in the window (None if unknown).
        last_buy: Latest trade date in the window (None if unknown).
    """

    ticker: str
    buyer_count: int = 0
    trade_count: int = 0
    aggregate_usd: float = 0.0
    exec_buy_count: int = 0
    cluster: bool = False
    first_buy: date | None = None
    last_buy: date | None = None


def _is_exec(title: str | None) -> bool:
    """True when an insider title matches an executive-buy pattern."""
    if not title:
        return False
    upper = title.upper()
    return any(token in upper for token in EXEC_TITLES)


def aggregate_purchases(
    trades: list,
    window_days: int = 60,
    today: date | None = None,
) -> dict[str, InsiderClusterStats]:
    """Aggregate purchase trades into per-ticker cluster stats.

    Args:
        trades: :class:`src.openinsider.models.InsiderTrade` instances
            (market-wide feed output). Non-purchase rows are skipped.
        window_days: Lookback window in calendar days by trade date
            (default 60). Trades without a trade date are dropped.
        today: Reference date for the window cutoff. Defaults to today.

    Returns:
        Mapping of ticker to InsiderClusterStats (insertion-ordered by
        first appearance in the feed, which is newest-first).
    """
    from .models import InsiderTrade  # noqa: F401 — typing reference only

    today = today or date.today()
    cutoff = today - timedelta(days=window_days)

    stats: dict[str, InsiderClusterStats] = {}
    buyers: dict[str, set[str]] = {}

    for trade in trades:
        if not getattr(trade, "is_purchase", False):
            continue
        trade_date = getattr(trade, "trade_date", None)
        if trade_date is None or trade_date < cutoff:
            continue
        ticker = (getattr(trade, "ticker", "") or "").strip().upper()
        if not ticker:
            continue

        if ticker not in stats:
            stats[ticker] = InsiderClusterStats(ticker=ticker)
            buyers[ticker] = set()
        entry = stats[ticker]
        entry.trade_count += 1
        entry.aggregate_usd += float(getattr(trade, "value", None) or 0.0)
        if _is_exec(getattr(trade, "title", None)):
            entry.exec_buy_count += 1

        insider_name = (getattr(trade, "insider_name", "") or "").strip()
        if insider_name:
            buyers[ticker].add(insider_name)

        if trade_date is not None:
            entry.first_buy = min(entry.first_buy, trade_date) if entry.first_buy else trade_date
            entry.last_buy = max(entry.last_buy, trade_date) if entry.last_buy else trade_date

    for ticker, entry in stats.items():
        entry.buyer_count = len(buyers[ticker]) or entry.trade_count
        entry.cluster = entry.buyer_count >= CLUSTER_MIN_BUYERS

    return stats