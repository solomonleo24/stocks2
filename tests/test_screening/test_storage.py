"""Tests for screened_universe storage — the trade desk contract."""

from __future__ import annotations

import sqlite3

import pytest

from src.screening.models import ScreenResult
from src.screening.storage import ScreenedUniverseStorage


@pytest.fixture
def storage(tmp_path) -> ScreenedUniverseStorage:
    return ScreenedUniverseStorage(str(tmp_path / "test.db"))


def _results() -> list[ScreenResult]:
    return [
        ScreenResult(ticker="MCD", passed=True, metrics={"drop_pct": 34.0}, rank_key=34.0, reason="dropped 34%"),
        ScreenResult(ticker="AAPL", passed=True, metrics={"drop_pct": 21.5}, rank_key=21.5, reason="dropped 21.5%"),
    ]


def test_write_and_read_round_trip(storage: ScreenedUniverseStorage) -> None:
    written = storage.write_batch(_results(), source="screening:drawdown_3m", screened_at="2026-07-01")
    assert written == 2

    rows = storage.get_latest(source="screening:drawdown_3m")
    assert [r["ticker"] for r in rows] == ["MCD", "AAPL"]  # score DESC
    assert rows[0]["score"] == pytest.approx(34.0)
    assert rows[0]["source"] == "screening:drawdown_3m"
    assert rows[0]["screened_at"] == "2026-07-01"


def test_schema_matches_contract(storage: ScreenedUniverseStorage) -> None:
    with sqlite3.connect(str(storage._sqlite_path)) as conn:
        cols = {row[1] for row in conn.execute("PRAGMA table_info(screened_universe)")}
    assert {"ticker", "screened_at", "source", "score", "reason"} <= cols


def test_rerun_same_day_upserts(storage: ScreenedUniverseStorage) -> None:
    storage.write_batch(_results(), source="screening:drawdown_3m", screened_at="2026-07-01")
    storage.write_batch(
        [ScreenResult(ticker="MCD", passed=True, metrics={}, rank_key=40.0, reason="deeper now")],
        source="screening:drawdown_3m",
        screened_at="2026-07-01",
    )
    rows = storage.get_latest(source="screening:drawdown_3m")
    by_ticker = {r["ticker"]: r for r in rows}
    # Upsert is per-ticker: MCD updated, AAPL from the first batch retained.
    assert set(by_ticker) == {"MCD", "AAPL"}
    assert by_ticker["MCD"]["score"] == pytest.approx(40.0)
    assert by_ticker["MCD"]["reason"] == "deeper now"


def test_get_latest_returns_most_recent_batch(storage: ScreenedUniverseStorage) -> None:
    storage.write_batch(_results(), source="screening:drawdown_3m", screened_at="2026-07-01")
    storage.write_batch(
        [ScreenResult(ticker="NVDA", passed=True, metrics={}, rank_key=50.0, reason="new day")],
        source="screening:drawdown_3m",
        screened_at="2026-07-02",
    )
    rows = storage.get_latest(source="screening:drawdown_3m")
    assert [r["ticker"] for r in rows] == ["NVDA"]


def test_write_empty_batch(storage: ScreenedUniverseStorage) -> None:
    assert storage.write_batch([], source="screening:drawdown_3m") == 0