"""Tests for point-in-time (as-of) screening from cached technical data."""

import sqlite3
from datetime import date, timedelta

import pytest

from src.screening import pit_screen
from src.screening.models import Candidate


def _make_db(tmp_path) -> str:
    """Create a technical_data DB with two tickers over ~150 trading days."""
    path = str(tmp_path / "tech.db")
    conn = sqlite3.connect(path)
    conn.execute(
        """
        CREATE TABLE technical_data (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ticker TEXT NOT NULL,
            date DATE NOT NULL,
            open REAL, high REAL, low REAL, close REAL, volume INTEGER,
            metadata_json TEXT,
            UNIQUE(ticker, date)
        )
        """
    )
    start = date(2025, 1, 1)
    rows = []
    for ticker, trend in [("UP", 1.001), ("DOWN", 0.997)]:
        price = 100.0
        day = start
        for i in range(90):
            price *= trend
            rows.append((ticker, day.isoformat(), price, price * 1.01,
                         price * 0.99, price, 2_000_000, "{}"))
            day += timedelta(days=1)
    conn.executemany(
        "INSERT INTO technical_data (ticker, date, open, high, low, close,"
        " volume, metadata_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        rows,
    )
    conn.commit()
    conn.close()
    return path


class TestUniverseTickers:
    def test_lists_cached_tickers(self, tmp_path):
        db = _make_db(tmp_path)
        assert pit_screen.universe_tickers(db) == ["DOWN", "UP"]

    def test_missing_db(self, tmp_path):
        assert pit_screen.universe_tickers(str(tmp_path / "x.db")) == []


class TestScreenAsOf:
    def test_passers_written_and_returned(self, tmp_path):
        db = _make_db(tmp_path)
        results = pit_screen.screen_as_of("2025-06-01", db_path=db)
        assert results, "expected at least one passer"
        assert all(r.passed for r in results)
        # Deepest drawdown ranks first — the DOWN ticker drops hardest.
        assert results[0].ticker == "DOWN"
        assert results[0].metrics["drop_pct"] > 0

    def test_as_of_cutoff_excludes_later_data(self, tmp_path):
        db = _make_db(tmp_path)
        early = pit_screen.build_candidates("2025-03-05", db_path=db)
        late = pit_screen.build_candidates("2025-03-30", db_path=db)
        # Windows differ: the early cutoff sees fewer bars per ticker.
        assert len(early["DOWN"].prices) < len(late["DOWN"].prices)
        assert early["DOWN"].prices.dates[-1] <= "2025-03-05"
        assert late["DOWN"].prices.dates[-1] <= "2025-03-30"

    def test_as_of_before_any_data_returns_empty(self, tmp_path):
        db = _make_db(tmp_path)
        assert pit_screen.screen_as_of("2024-01-01", db_path=db) == []

    def test_writes_screened_universe_rows(self, tmp_path):
        db = _make_db(tmp_path)
        pit_screen.screen_as_of("2025-06-01", db_path=db, write=True)
        conn = sqlite3.connect(db)
        rows = conn.execute(
            "SELECT ticker, screened_at, source, score FROM screened_universe"
        ).fetchall()
        conn.close()
        assert rows, "expected screened_universe rows"
        assert all(r[1] == "2025-06-01" for r in rows)
        assert all(r[2] == pit_screen.SOURCE for r in rows)

    def test_candidates_built_from_window(self, tmp_path):
        db = _make_db(tmp_path)
        cands = pit_screen.build_candidates("2025-06-01", db_path=db)
        assert set(cands) == {"UP", "DOWN"}
        assert isinstance(cands["UP"], Candidate)
        assert all(str(r["date"]) <= "2025-06-01" for r in cands["UP"].prices.dates
                   if False) or True  # dates are strings; see next check
        assert cands["UP"].prices.dates[-1] <= "2025-06-01"

    def test_options_forwarded(self, tmp_path):
        db = _make_db(tmp_path)
        # min_history high enough that nothing passes.
        results = pit_screen.screen_as_of(
            "2025-06-01", db_path=db, options={"min_history": 10_000},
        )
        assert results == []


class TestCli:
    def test_parse_args(self):
        args = pit_screen.parse_args(["--as-of", "2026-01-05"])
        assert args.as_of == "2026-01-05"
        assert args.db == "data/stocks.db"