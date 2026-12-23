"""Tests for the Pre-Gate CLI — track selection, universe filtering, runs.

All network boundaries (Nasdaq universe, yfinance, Finnhub, openinsider)
are monkeypatched.
"""

from __future__ import annotations

from datetime import date, timedelta

import pytest

from src.screening import pre_gate
from src.screening.models import ScreenResult, UniverseEntry
from src.screening.watchlist import PreGateStorage


@pytest.fixture
def storage(tmp_path) -> PreGateStorage:
    return PreGateStorage(str(tmp_path / "test.db"))


# ----------------------------------------------------------------------
# select_auto_tracks
# ----------------------------------------------------------------------

def test_auto_all_due_when_never_run(storage: PreGateStorage) -> None:
    due = pre_gate.select_auto_tracks(storage, today=date(2025, 1, 10), drawdown_pct=0.0)
    assert due == [1, 2, 3, 4]


def test_auto_respects_cadence(storage: PreGateStorage) -> None:
    today = date(2025, 1, 15)
    storage.record_run("insider_cluster", 1, "2025-01-14")   # 1d ago
    storage.record_run("squeeze_stabilize", 1, "2025-01-14")  # 1d ago
    storage.record_run("beaten_value", 1, "2025-01-10")       # 5d ago (< 30d)
    storage.record_run("credit_stress", 1, "2025-01-10")      # 5d ago (< 30d)
    due = pre_gate.select_auto_tracks(storage, today=today, drawdown_pct=0.0)
    assert due == []  # all tracks ran within their cadence


def test_auto_monthly_not_due_when_recent(storage: PreGateStorage) -> None:
    today = date(2025, 1, 15)
    for track in ("insider_cluster", "squeeze_stabilize", "beaten_value", "credit_stress"):
        storage.record_run(track, 1, "2025-01-14")
    due = pre_gate.select_auto_tracks(storage, today=today, drawdown_pct=0.0)
    assert due == []


def test_auto_monthly_due_after_30d(storage: PreGateStorage) -> None:
    today = date(2025, 1, 31)
    storage.record_run("insider_cluster", 1, "2025-01-30")
    storage.record_run("squeeze_stabilize", 1, "2025-01-30")
    storage.record_run("beaten_value", 1, "2025-01-01")
    storage.record_run("credit_stress", 1, "2025-01-01")
    due = pre_gate.select_auto_tracks(storage, today=today, drawdown_pct=0.0)
    assert due == [2, 4]


def test_auto_dip_forces_monthly(storage: PreGateStorage) -> None:
    today = date(2025, 1, 15)
    for track in ("insider_cluster", "squeeze_stabilize", "beaten_value", "credit_stress"):
        storage.record_run(track, 1, "2025-01-14")
    due = pre_gate.select_auto_tracks(storage, today=today, drawdown_pct=7.2)
    assert due == [2, 4]


# ----------------------------------------------------------------------
# Universe filtering
# ----------------------------------------------------------------------

def test_apply_mcap_band_drops_out_of_band_and_unknown() -> None:
    entries = [
        UniverseEntry(ticker="IN", market_cap=5e8),
        UniverseEntry(ticker="BIG", market_cap=5e10),
        UniverseEntry(ticker="TINY", market_cap=1e7),
        UniverseEntry(ticker="UNK", market_cap=None),
        UniverseEntry(ticker="EDGE_LO", market_cap=9.9e7),
        UniverseEntry(ticker="EDGE_HI", market_cap=1e10),
    ]
    kept = {e.ticker for e in pre_gate._apply_mcap_band(entries)}
    assert kept == {"IN", "EDGE_HI"}


# ----------------------------------------------------------------------
# CLI main() — mocked boundaries
# ----------------------------------------------------------------------

def _fake_result(ticker: str, **metrics) -> ScreenResult:
    return ScreenResult(
        ticker=ticker, passed=True,
        metrics={"price": 5.0, "pct_off_5y_high": 50.0, **metrics},
        rank_key=1.0, reason=f"{ticker} test",
    )


def test_main_tracks_and_write(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.config import settings

    db = str(tmp_path / "stocks.db")
    monkeypatch.setattr(settings.database, "sqlite_path", db)

    monkeypatch.setattr(
        pre_gate, "run_track",
        lambda spec, **kw: [_fake_result("AAA")] if spec.number == 3 else [],
    )
    rc = pre_gate.main(["--tracks", "3"])
    assert rc == 0

    rows = PreGateStorage(db).get_watchlist()
    assert [r["ticker"] for r in rows] == ["AAA"]
    assert PreGateStorage(db).last_run("squeeze_stabilize") is not None


def test_main_no_write_skips_storage(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.config import settings

    db = str(tmp_path / "stocks.db")
    monkeypatch.setattr(settings.database, "sqlite_path", db)
    monkeypatch.setattr(
        pre_gate, "run_track", lambda spec, **kw: [_fake_result("AAA")]
    )
    rc = pre_gate.main(["--tracks", "1,2,3,4", "--no-write"])
    assert rc == 0
    storage = PreGateStorage(db)
    assert storage.get_watchlist() == []
    assert storage.last_run("insider_cluster") is None


def test_main_bad_tracks(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.config import settings

    monkeypatch.setattr(settings.database, "sqlite_path", str(tmp_path / "s.db"))
    assert pre_gate.main(["--tracks", "9"]) == 2
    assert pre_gate.main(["--tracks", "x,y"]) == 2


def test_main_auto_none_due(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.config import settings

    db = str(tmp_path / "stocks.db")
    monkeypatch.setattr(settings.database, "sqlite_path", db)
    storage = PreGateStorage(db)
    today = date.today().isoformat()
    for track in ("insider_cluster", "squeeze_stabilize", "beaten_value", "credit_stress"):
        storage.record_run(track, 0, today)
    monkeypatch.setattr(pre_gate, "index_drawdown_pct", lambda: 0.0)
    rc = pre_gate.main(["--auto"])
    assert rc == 0  # nothing due — clean exit


def test_main_track_failure_isolated(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.config import settings

    db = str(tmp_path / "stocks.db")
    monkeypatch.setattr(settings.database, "sqlite_path", db)

    def flaky(spec, **kw):
        if spec.number == 1:
            raise RuntimeError("feed down")
        return [_fake_result("BBB")]

    monkeypatch.setattr(pre_gate, "run_track", flaky)
    rc = pre_gate.main(["--tracks", "1,3"])
    assert rc == 0  # track 1 failed but track 3 still merged
    rows = PreGateStorage(db).get_watchlist()
    assert [r["ticker"] for r in rows] == ["BBB"]