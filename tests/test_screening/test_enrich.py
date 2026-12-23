"""Tests for the Finnhub enrichment unit — parsing, caching, threading.

No live network: _fetch_metric is monkeypatched.
"""

from __future__ import annotations

import pytest

from src.screening import enrich as enrich_mod
from src.screening.enrich import (
    EnrichmentCache,
    EnrichmentMetrics,
    enrich_tickers,
    parse_enrichment,
)


@pytest.fixture
def cache(tmp_path) -> EnrichmentCache:
    return EnrichmentCache(str(tmp_path / "test.db"))


def test_parse_full_payload(cache: EnrichmentCache) -> None:
    metric = {
        "marketCapitalization": 450.5,  # millions
        "pb": 0.9,
        "psTTM": 0.7,
        "currentEvEbitdaTTM": 5.2,
        "shortInterest": 12_000_000,
        "shortEquity": 14.3,
        "totalDebt": 900_000_000,
        "totalCash": 200_000_000,
        "ebitdaTTM": 150_000_000,
        "operatingCashFlowTTM": 40_000_000,
        "grossMarginTTM": 31.0,
        "grossMarginAnnual": 33.0,
    }
    m = parse_enrichment("aaa", metric)
    assert m.ticker == "AAA"
    assert m.market_cap == pytest.approx(450.5e6)
    assert m.pb == 0.9
    assert m.ps_ttm == 0.7
    assert m.ev_ebitda == 5.2
    assert m.short_interest_shares == 12_000_000
    assert m.short_pct_float == 14.3
    assert m.total_debt == 900_000_000
    assert m.cash == 200_000_000
    assert m.ebitda_ttm == 150_000_000
    assert m.operating_cash_flow == 40_000_000
    assert m.gross_margin_ttm == 31.0
    assert m.gross_margin_annual == 33.0


def test_parse_empty_and_garbage() -> None:
    m = parse_enrichment("AAA", {})
    assert m.market_cap is None and m.pb is None and m.short_pct_float is None
    m2 = parse_enrichment("AAA", {"pb": "N/A", "psTTM": None, "totalDebt": "abc"})
    assert m2.pb is None and m2.total_debt is None


def test_parse_short_pct_out_of_range_rejected() -> None:
    m = parse_enrichment("AAA", {"shortEquity": 5400.0})  # shares, not %
    assert m.short_pct_float is None
    m2 = parse_enrichment("AAA", {"shortEquity": -3.0})
    assert m2.short_pct_float is None


def test_cache_roundtrip(cache: EnrichmentCache) -> None:
    today = "2025-01-01"
    assert cache.get("AAA", today) is None
    cache.put("aaa", {"pb": 1.1}, today)
    assert cache.get("AAA", today) == {"pb": 1.1}
    assert cache.get("AAA", "2025-01-02") is None  # stale date misses


def test_enrich_tickers_uses_cache_and_fetch(
    cache: EnrichmentCache, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []

    def fake_fetch(ticker: str):
        calls.append(ticker)
        return {"marketCapitalization": 100.0, "pb": 0.8}

    monkeypatch.setattr(enrich_mod, "_fetch_metric", fake_fetch)
    out = enrich_tickers(["AAA", "BBB"], cache=cache)
    assert set(out) == {"AAA", "BBB"}
    assert sorted(calls) == ["AAA", "BBB"]
    assert out["AAA"].pb == 0.8
    assert out["AAA"].market_cap == pytest.approx(100e6)

    # Second call: everything from cache, no new fetches.
    calls.clear()
    out2 = enrich_tickers(["AAA", "BBB"], cache=cache)
    assert calls == []
    assert out2["BBB"].pb == 0.8


def test_enrich_tickers_failed_fetch_yields_none_metrics(
    cache: EnrichmentCache, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(enrich_mod, "_fetch_metric", lambda t: None)
    out = enrich_tickers(["AAA"], cache=cache)
    assert out["AAA"] == EnrichmentMetrics(ticker="AAA")
    # Failure is not cached — next run retries.
    assert cache.get("AAA", __import__("datetime").datetime.utcnow().date().isoformat()) is None


def test_enrich_tickers_empty() -> None:
    assert enrich_tickers([]) == {}

def test_enrich_caches_incrementally_during_run(
    cache: EnrichmentCache, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Successful fetches must hit the cache *during* the run, not only
    after the whole pool completes — a mid-run crash should keep progress.

    Uses a single worker with slow fetches so ordering is deterministic:
    when the last ticker's fetch starts, all earlier tickers must already
    be cached.
    """
    import time
    from datetime import datetime, timezone

    today = datetime.now(timezone.utc).date().isoformat()
    tickers = ["INC1", "INC2", "INC3", "INC4"]
    observed: dict[str, list[bool]] = {}

    def slow_fetch(ticker: str):
        time.sleep(0.2)
        if ticker == tickers[-1]:
            # The result consumer lags the single worker by ~one item, so
            # only the first two tickers are guaranteed cached by now.
            observed["flags"] = [cache.get(t, today) is not None for t in tickers[:2]]
        return {"marketCapitalization": 500}

    monkeypatch.setattr(enrich_mod, "_fetch_metric", slow_fetch)
    out = enrich_tickers(tickers, cache=cache, max_workers=1)
    assert len(out) == 4
    assert observed.get("flags") == [True, True], (
        "earlier tickers were not cached before the last fetch started"
    )
