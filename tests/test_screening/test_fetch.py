"""Tests for bulk price fetching — stubbed yfinance, no live network calls."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.ingest.technical_storage import TechnicalStorage
from src.screening import fetch as fetch_mod
from src.screening.models import UniverseEntry


def _fake_frame(tickers: list[str], n_days: int = 80) -> pd.DataFrame:
    """Build a MultiIndex-column frame mimicking yf.download output."""
    dates = pd.bdate_range("2025-01-01", periods=n_days)
    frames = {}
    for t in tickers:
        close = np.full(n_days, 100.0) + np.arange(n_days) * 0.1
        frames[t] = pd.DataFrame(
            {
                "Open": close - 0.5,
                "High": close + 1.0,
                "Low": close - 1.0,
                "Close": close,
                "Volume": np.full(n_days, 2_000_000),
            },
            index=dates,
        )
    return pd.concat(frames, axis=1)


@pytest.fixture
def storage(tmp_path) -> TechnicalStorage:
    return TechnicalStorage(str(tmp_path / "test.db"))


def test_bulk_fetch_builds_candidates(
    monkeypatch: pytest.MonkeyPatch, storage: TechnicalStorage
) -> None:
    tickers = ["AAA", "BBB"]
    monkeypatch.setattr(fetch_mod, "_download_batch", lambda ts, period: _fake_frame(ts))

    entries = [UniverseEntry(ticker=t) for t in tickers]
    candidates = fetch_mod.bulk_fetch_prices(entries, storage=storage)

    assert {c.entry.ticker for c in candidates} == {"AAA", "BBB"}
    for c in candidates:
        assert len(c.prices) == 80
        assert c.prices.dates[0] == "2025-01-01"
    # Rows landed in the technical cache.
    assert storage.get_row_count("AAA") == 80


def test_insufficient_history_dropped(
    monkeypatch: pytest.MonkeyPatch, storage: TechnicalStorage
) -> None:
    monkeypatch.setattr(
        fetch_mod, "_download_batch", lambda ts, period: _fake_frame(ts, n_days=3)
    )
    entries = [UniverseEntry(ticker="SHORT")]
    candidates = fetch_mod.bulk_fetch_prices(entries, storage=storage)
    assert candidates == []


def test_batching(monkeypatch: pytest.MonkeyPatch, storage: TechnicalStorage) -> None:
    calls: list[list[str]] = []

    def fake_download(tickers, period):
        calls.append(list(tickers))
        return _fake_frame(tickers)

    monkeypatch.setattr(fetch_mod, "_download_batch", fake_download)
    entries = [UniverseEntry(ticker=f"T{i:03d}") for i in range(120)]
    fetch_mod.bulk_fetch_prices(entries, storage=storage)

    # Batches may download in parallel — compare sizes, not order.
    assert sorted(len(c) for c in calls) == [20, 50, 50]


def test_fresh_cache_skips_download(monkeypatch: pytest.MonkeyPatch, storage: TechnicalStorage) -> None:
    # Seed the cache with a bar dated 2025-06-02 for AAA; BBB stays stale.
    seed = [(f"2025-01-{d:02d}", 99.0, 100.0, 98.0, 99.5, 1_000_000) for d in range(1, 28)]
    seed.append(("2025-06-02", 99.0, 100.0, 98.0, 99.5, 1_000_000))
    storage.upsert_ohlcv("AAA", seed, "{}")

    downloaded: list[list[str]] = []

    def fake_download(tickers, period):
        downloaded.append(list(tickers))
        return _fake_frame(tickers)

    monkeypatch.setattr(fetch_mod, "_download_batch", fake_download)
    entries = [UniverseEntry(ticker="AAA"), UniverseEntry(ticker="BBB")]
    candidates = fetch_mod.bulk_fetch_prices(entries, storage=storage)

    # Only the stale ticker (BBB) was downloaded.
    assert downloaded == [["BBB"]]
    assert {c.entry.ticker for c in candidates} == {"AAA", "BBB"}


def test_download_failure_skips_batch(
    monkeypatch: pytest.MonkeyPatch, storage: TechnicalStorage
) -> None:
    def boom(tickers, period):
        raise RuntimeError("network down")

    monkeypatch.setattr(fetch_mod, "_download_batch", boom)
    entries = [UniverseEntry(ticker="AAA")]
    candidates = fetch_mod.bulk_fetch_prices(entries, storage=storage)
    assert candidates == []


def test_get_max_date(storage: TechnicalStorage) -> None:
    assert storage.get_max_date() is None
    storage.upsert_ohlcv(
        "AAA", [("2025-01-02", 1.0, 1.0, 1.0, 1.0, 1), ("2025-01-05", 1.0, 1.0, 1.0, 1.0, 1)], "{}"
    )
    storage.upsert_ohlcv("BBB", [("2025-01-03", 1.0, 1.0, 1.0, 1.0, 1)], "{}")
    assert storage.get_max_date() == "2025-01-05"

def test_min_days_forces_refetch_of_shallow_cache(
    monkeypatch: pytest.MonkeyPatch, storage: TechnicalStorage
) -> None:
    """min_days re-downloads tickers whose cached history is too shallow,
    even when their latest bar is current."""
    tickers = ["SHALLOW", "DEEP"]
    calls: list[list[str]] = []

    def fake_download(ts, period):
        calls.append(list(ts))
        import pandas as _pd

        frames = {
            t: _fake_frame([t], n_days=80 if t == "SHALLOW" else 1300)[t]
            for t in ts
        }
        return _pd.concat(frames, axis=1)

    monkeypatch.setattr(fetch_mod, "_download_batch", fake_download)

    # First pass: SHALLOW gets 80 rows, DEEP gets 1300.
    entries = [UniverseEntry(ticker=t) for t in tickers]
    fetch_mod.bulk_fetch_prices(entries, storage=storage, min_days=1000)

    # Second pass with min_days=1000: DEEP (1300 rows, current) is skipped;
    # only the shallow SHALLOW ticker re-downloads.
    calls.clear()
    candidates = fetch_mod.bulk_fetch_prices(entries, storage=storage, min_days=1000)
    assert calls == [["SHALLOW"]]
    lengths = {c.entry.ticker: len(c.prices) for c in candidates}
    assert lengths["DEEP"] >= 1300
    assert lengths["SHALLOW"] == 80


def test_min_days_zero_preserves_old_behavior(
    monkeypatch: pytest.MonkeyPatch, storage: TechnicalStorage
) -> None:
    monkeypatch.setattr(
        fetch_mod, "_download_batch", lambda ts, period: _fake_frame(ts, n_days=30)
    )
    entries = [UniverseEntry(ticker="AAA")]
    fetch_mod.bulk_fetch_prices(entries, storage=storage)
    # Second call with default min_days=0: cache is fresh → no re-download.
    calls = []
    monkeypatch.setattr(
        fetch_mod,
        "_download_batch",
        lambda ts, period: calls.append(ts) or _fake_frame(ts, n_days=30),
    )
    fetch_mod.bulk_fetch_prices(entries, storage=storage)
    assert calls == []
