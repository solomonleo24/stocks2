"""Tests for the Pre-Gate watchlist storage (merge, cadence, reads)."""

from __future__ import annotations

import pytest

from src.screening.models import ScreenResult
from src.screening.watchlist import PreGateStorage


def _result(ticker: str, passed=True, rank=1.0, **metrics) -> ScreenResult:
    base = {
        "price": 10.0,
        "pct_off_5y_high": 60.0,
        "adv_dollar_vol": 2_000_000.0,
        "si_pct": None,
        "insider_buy_usd_60d": None,
        "market_cap": 5e8,
    }
    base.update(metrics)
    return ScreenResult(
        ticker=ticker,
        passed=passed,
        metrics=base,
        rank_key=rank,
        reason="test",
    )


@pytest.fixture
def storage(tmp_path) -> PreGateStorage:
    return PreGateStorage(str(tmp_path / "test.db"))


def test_merge_creates_row(storage: PreGateStorage) -> None:
    n = storage.merge_results({"beaten_value": [_result("AAA")]}, run_date="2025-01-01")
    assert n == 1
    rows = storage.get_watchlist()
    assert len(rows) == 1
    row = rows[0]
    assert row["ticker"] == "AAA"
    assert row["first_seen"] == row["last_seen"] == "2025-01-01"
    assert row["tracks"] == ["beaten_value"]
    assert row["track_count"] == 1
    assert row["escalate"] == 0
    assert row["price"] == 10.0


def test_merge_failed_results_ignored(storage: PreGateStorage) -> None:
    n = storage.merge_results({"beaten_value": [_result("AAA", passed=False)]})
    assert n == 0
    assert storage.get_watchlist() == []


def test_merge_two_tracks_escalates(storage: PreGateStorage) -> None:
    storage.merge_results({"beaten_value": [_result("AAA")]}, run_date="2025-01-01")
    storage.merge_results({"squeeze_stabilize": [_result("AAA", si_pct=15.0)]},
                          run_date="2025-01-08")
    rows = storage.get_watchlist()
    assert len(rows) == 1
    row = rows[0]
    assert sorted(row["tracks"]) == ["beaten_value", "squeeze_stabilize"]
    assert row["track_count"] == 2
    assert row["escalate"] == 1
    assert row["first_seen"] == "2025-01-01"
    assert row["last_seen"] == "2025-01-08"
    assert row["si_pct"] == 15.0


def test_merge_same_track_twice_no_dup(storage: PreGateStorage) -> None:
    storage.merge_results({"beaten_value": [_result("AAA")]}, run_date="2025-01-01")
    storage.merge_results({"beaten_value": [_result("AAA")]}, run_date="2025-01-02")
    rows = storage.get_watchlist()
    assert rows[0]["tracks"] == ["beaten_value"]
    assert rows[0]["track_count"] == 1
    assert rows[0]["last_seen"] == "2025-01-02"


def test_merge_metrics_newer_non_null_wins(storage: PreGateStorage) -> None:
    storage.merge_results(
        {"beaten_value": [_result("AAA", si_pct=12.0)]}, run_date="2025-01-01")
    # Newer run with si_pct=None must not wipe the stored value.
    storage.merge_results(
        {"credit_stress": [_result("AAA", si_pct=None)]}, run_date="2025-01-02")
    rows = storage.get_watchlist()
    assert rows[0]["si_pct"] == 12.0
    assert rows[0]["track_count"] == 2


def test_record_run_and_last_run(storage: PreGateStorage) -> None:
    assert storage.last_run("beaten_value") is None
    storage.record_run("beaten_value", 5, run_date="2025-01-01")
    storage.record_run("beaten_value", 3, run_date="2025-01-15")
    assert storage.last_run("beaten_value") == "2025-01-15"


def test_get_watchlist_priority_order(storage: PreGateStorage) -> None:
    storage.merge_results(
        {
            "beaten_value": [_result("LONE")],
            "squeeze_stabilize": [_result("MULTI")],
            "credit_stress": [_result("MULTI")],
            "insider_cluster": [_result("MULTI")],
        },
        run_date="2025-01-01",
    )
    rows = storage.get_watchlist()
    assert [r["ticker"] for r in rows] == ["MULTI", "LONE"]
    assert rows[0]["escalate"] == 1


def test_get_watchlist_ticker_filter(storage: PreGateStorage) -> None:
    storage.merge_results(
        {"beaten_value": [_result("AAA"), _result("BBB")]}, run_date="2025-01-01")
    rows = storage.get_watchlist(tickers=["aaa"])  # case-insensitive
    assert [r["ticker"] for r in rows] == ["AAA"]