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

    assert [len(c) for c in calls] == [50, 50, 20]


def test_download_failure_skips_batch(
    monkeypatch: pytest.MonkeyPatch, storage: TechnicalStorage
) -> None:
    def boom(tickers, period):
        raise RuntimeError("network down")

    monkeypatch.setattr(fetch_mod, "_download_batch", boom)
    entries = [UniverseEntry(ticker="AAA")]
    candidates = fetch_mod.bulk_fetch_prices(entries, storage=storage)
    assert candidates == []