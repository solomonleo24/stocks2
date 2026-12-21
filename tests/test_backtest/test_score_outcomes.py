"""Tests for the outcome-scoring CLI (scripts/score_outcomes.py)."""

import importlib.util
import json
import sqlite3
from datetime import date, timedelta
from pathlib import Path

import pytest

_REPO = Path(__file__).parent.parent.parent
_spec = importlib.util.spec_from_file_location(
    "score_outcomes", _REPO / "scripts" / "score_outcomes.py"
)
score_outcomes = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(score_outcomes)


@pytest.fixture
def scored_db(tmp_path):
    """DB with technical_data, a journal row with a BUY, and equity rows."""
    path = str(tmp_path / "score.db")
    conn = sqlite3.connect(path)
    conn.executescript("""
        CREATE TABLE technical_data (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ticker TEXT NOT NULL, date DATE NOT NULL,
            open REAL, high REAL, low REAL, close REAL, volume INTEGER,
            metadata_json TEXT, UNIQUE(ticker, date)
        );
        CREATE TABLE portfolio_backtest_journal (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            date TEXT NOT NULL UNIQUE, ran INTEGER NOT NULL,
            risk_off INTEGER DEFAULT 0, equity REAL, cash REAL,
            n_positions INTEGER, verdict_json TEXT, envelopes_json TEXT,
            fills_json TEXT
        );
        CREATE TABLE portfolio_equity (
            date TEXT PRIMARY KEY, cash REAL, equity REAL, positions_json TEXT
        );
    """)

    # 200 trading-day series: price 100 rising 0.1%/day.
    d = date(2025, 6, 2)
    price = 100.0
    rows = []
    for i in range(200):
        price *= 1.001
        rows.append(("TEST", d.isoformat(), price, price, price, price,
                     1_000_000, '{"sector": "Tech"}'))
        d += timedelta(days=1)
    conn.executemany(
        "INSERT INTO technical_data (ticker, date, open, high, low, close,"
        " volume, metadata_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        rows,
    )

    decision_day = rows[100][1]  # mid-series
    verdict = {"actions": [
        {"ticker": "TEST", "action": "BUY", "size_pct": 2.0, "conviction": 0.8,
         "rationale": "x", "cited_inputs": []},
        {"ticker": "TEST", "action": "HOLD", "size_pct": 0.0, "conviction": 0.0,
         "rationale": "y", "cited_inputs": []},
    ]}
    conn.execute(
        "INSERT INTO portfolio_backtest_journal (date, ran, equity, cash,"
        " n_positions, verdict_json) VALUES (?, 1, 100000, 98000, 1, ?)",
        (decision_day, json.dumps(verdict)),
    )
    conn.execute(
        "INSERT INTO portfolio_equity (date, cash, equity, positions_json)"
        " VALUES (?, 98000, 100000, '{}')",
        (rows[100][1],),
    )
    conn.execute(
        "INSERT INTO portfolio_equity (date, cash, equity, positions_json)"
        " VALUES (?, 98000, 105000, '{}')",
        (rows[-1][1],),
    )
    conn.commit()
    conn.close()
    return path, rows, decision_day


class TestGradeJournal:
    def test_realized_return_grades_buy(self, scored_db):
        db, rows, decision_day = scored_db
        grade = score_outcomes.grade_journal(db, [30, 90])
        assert grade["n_days"] == 1
        buys = [a for a in grade["actions"] if a["action"] == "BUY"]
        assert len(buys) == 1
        r30 = buys[0]["realized"][30]
        # 30 trading days forward from the decision-day close, +0.1%/day.
        assert r30 == pytest.approx((1.001 ** 30) - 1, rel=1e-6)
        assert buys[0]["sector"] == "Tech"

    def test_agent_vs_benchmark(self, scored_db):
        db, rows, _ = scored_db
        grade = score_outcomes.grade_journal(db, [30])
        # Equity 100k → 105k = +5%.
        assert grade["agent_return"] == pytest.approx(0.05)
        # Benchmark: single ticker B&H over the equity-curve span
        # (rows[100] → rows[199] = 99 trading days).
        assert grade["benchmark_return"] == pytest.approx((1.001 ** 99) - 1, rel=1e-6)

    def test_empty_journal(self, tmp_path):
        db = str(tmp_path / "empty.db")
        grade = score_outcomes.grade_journal(db, [30])
        assert grade["n_days"] == 0

    def test_horizon_beyond_data_is_none(self, scored_db):
        db, rows, decision_day = scored_db
        grade = score_outcomes.grade_journal(db, [500])
        buys = [a for a in grade["actions"] if a["action"] == "BUY"]
        assert buys[0]["realized"][500] is None


class TestRenderReport:
    def test_report_contains_table(self, scored_db):
        db, rows, _ = scored_db
        grade = score_outcomes.grade_journal(db, [30, 90])
        report = score_outcomes.render_report(grade)
        assert "# Portfolio Agent" in report
        assert "TEST" in report
        assert "Agent return" in report
        assert "Tech" in report