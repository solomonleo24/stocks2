"""Tests for the 2027-01 10-K/10-Q shared-row alignment.

Covers: quarterly write-time ratio derivation, annual schema migration on old
databases, and the unified pit.get_filings_as_of contract emitting ONE column
set across both filing types with read-time ratio fallback for legacy rows.
No network access.
"""

from __future__ import annotations

import sqlite3

import pytest

from src.fundamentals.pit import PIT_UNION_COLUMNS, get_filings_as_of
from src.ingest.db import FundamentalsStorage


@pytest.fixture
def storage(tmp_path):
    db = str(tmp_path / "stocks.db")
    return FundamentalsStorage(db), db


class TestQuarterlyDerivedRatios:
    def test_ratios_derived_at_write_time(self, storage):
        st, _ = storage
        st.upsert_quarterly({
            "ticker": "TST", "period_end_date": "2026-09-30", "filing_date": "2026-10-30",
            "revenue": 250.0, "operating_income": 37.5, "net_income": 30.0,
            "free_cash_flow": 22.0, "total_assets": 2000.0, "stockholders_equity": 600.0,
            "current_assets": 800.0, "current_liabilities": 400.0,
            "short_term_debt": 50.0, "long_term_debt": 300.0,
        })
        row = st.query_quarterly("TST")[0]
        assert row["operating_margin"] == pytest.approx(0.15)
        assert row["roe"] == pytest.approx(0.05)
        assert row["debt_to_equity"] == pytest.approx(350.0 / 600.0)
        assert row["current_ratio"] == pytest.approx(2.0)

    def test_explicit_ratio_wins_over_derivation(self, storage):
        st, _ = storage
        st.upsert_quarterly({
            "ticker": "TST", "period_end_date": "2026-09-30", "filing_date": "2026-10-30",
            "revenue": 250.0, "net_income": 30.0, "roe": 0.99,   # caller-supplied value kept
        })
        assert st.query_quarterly("TST")[0]["roe"] == 0.99


class TestAnnualSchemaMigration:
    def test_old_db_gains_parity_columns_on_init(self, tmp_path):
        db = str(tmp_path / "old.db")
        (tmp_path / "old.db").touch()   # init expects the file to exist or create dir path
        with sqlite3.connect(db) as conn:
            conn.execute("""CREATE TABLE fundamentals (
                id INTEGER PRIMARY KEY AUTOINCREMENT, ticker TEXT NOT NULL,
                fiscal_year_end TEXT, filing_date TEXT, period_end_date TEXT,
                revenue REAL, UNIQUE(ticker, fiscal_year_end));""")
        FundamentalsStorage(db)     # init must ALTER the legacy table additively
        cols = {r[1] for r in sqlite3.connect(db).execute("PRAGMA table_info(fundamentals)")}
        for col in ("gross_profit", "current_liabilities", "short_term_debt"):
            assert col in cols

    def test_idempotent_reinit(self, tmp_path):
        db = str(tmp_path / "stocks.db")
        FundamentalsStorage(db)
        FundamentalsStorage(db)     # second pass must not raise on existing columns


class TestUnionContractParity:
    @staticmethod
    def _seed_both_forms(db):
        """One annual row (legacy-style, no raw parity cols) + one quarterly row."""
        FundamentalsStorage(db)     # creates both tables first
        with sqlite3.connect(db) as conn:
            conn.execute(
                "INSERT INTO fundamentals (ticker, filing_date, period_end_date,"
                " revenue, net_income, operating_income, total_assets)"
                " VALUES ('PAR', '2026-05-01', '2026-03-31', 900.0, 90.0, 120.0, 3000.0)")
        st = FundamentalsStorage(db)
        st.upsert_quarterly({
            "ticker": "PAR", "period_end_date": "2026-09-30", "filing_date": "2026-10-30",
            "revenue": 240.0, "net_income": 28.0, "operating_income": 36.0,
            "total_assets": 3100.0, "stockholders_equity": 700.0,
            "current_liabilities": 500.0, "short_term_debt": 60.0, "long_term_debt": 340.0,
        })

    def test_both_forms_emit_full_column_contract(self, tmp_path):
        db = str(tmp_path / "stocks.db")
        self._seed_both_forms(db)
        rows = get_filings_as_of("PAR", "2027-01-01", limit=5, db_path=db)
        assert {r["form"] for r in rows} == {"10-K", "10-Q"}
        for r in rows:
            missing = [c for c in PIT_UNION_COLUMNS if c not in r]
            assert not missing, f"{r['form']} row missing contract columns: {missing}"

    def test_annual_ratios_filled_at_read_time(self, tmp_path):
        # The seeded annual row stores NO ratio columns; read path must derive
        # operating_margin from revenue/operating_income instead of returning None.
        db = str(tmp_path / "stocks.db")
        self._seed_both_forms(db)
        ann = [r for r in get_filings_as_of("PAR", "2027-01-01", include_quarterly=False,
                                            db_path=db)][0]
        assert ann["operating_margin"] == pytest.approx(120.0 / 900.0)
        assert ann["roe"] is None      # stockholders_equity absent on that legacy row -> stays None

    def test_cutoff_never_leaks_newer_filing(self, tmp_path):
        db = str(tmp_path / "stocks.db")
        self._seed_both_forms(db)
        early = get_filings_as_of("PAR", "2026-06-01", limit=5, db_path=db)
        assert all(r["filing_date"] <= "2026-06-01" for r in early)
