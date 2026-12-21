"""Tests for PIT fundamentals lookup and lazy EDGAR history backfill."""

import sqlite3
from pathlib import Path

import pytest

from src.fundamentals import pit


@pytest.fixture
def pit_db(tmp_path):
    """SQLite DB with a fundamentals table and three filings for TEST."""
    path = tmp_path / "pit.db"
    with sqlite3.connect(str(path)) as conn:
        conn.executescript("""
            CREATE TABLE fundamentals (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ticker TEXT NOT NULL,
                company_name TEXT,
                cik TEXT,
                fiscal_year_end TEXT,
                filing_date TEXT,
                period_end_date TEXT,
                revenue REAL, net_income REAL, operating_income REAL,
                free_cash_flow REAL, total_debt REAL, cash_and_equivalents REAL,
                total_assets REAL, stockholders_equity REAL, eps_diluted REAL,
                gross_margin REAL, operating_margin REAL, net_margin REAL,
                roa REAL, roe REAL, roic REAL,
                current_ratio REAL, quick_ratio REAL, debt_to_equity REAL,
                debt_to_assets REAL, asset_turnover REAL, fcf_margin REAL,
                fcf_conversion REAL, capex_pct_revenue REAL,
                business_description_text TEXT, risk_factors_text TEXT,
                management_discussion_text TEXT,
                stored_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(ticker, fiscal_year_end)
            );
        """)
        # FY2022, FY2023, FY2024 filings + one future-dated + one empty-date.
        rows = [
            # ticker, fy, filing_date, period_end, net_margin, debt_to_equity
            ("TEST", "2022", "2023-02-01", "2022-12-31", 0.10, 1.0),
            ("TEST", "2023", "2024-02-01", "2023-12-31", 0.12, 0.9),
            ("TEST", "2024", "2025-02-01", "2024-12-31", 0.15, 0.8),
            ("TEST", "2025", "2026-06-01", "2025-12-31", 0.20, 0.7),  # future
            ("TEST", "", "", "", 0.30, 0.1),  # undated — must be excluded
            ("OTHER", "2024", "2025-02-01", "2024-12-31", 0.99, 9.9),
        ]
        conn.executemany(
            """
            INSERT INTO fundamentals
                (ticker, fiscal_year_end, filing_date, period_end_date,
                 net_margin, debt_to_equity)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        conn.commit()
    return str(path)


class TestGetFundamentalAsOf:
    def test_returns_latest_filing_on_or_before_as_of(self, pit_db):
        row = pit.get_fundamental_as_of("TEST", "2024-06-01", db_path=pit_db)
        assert row is not None
        assert row["fiscal_year_end"] == "2023"
        assert row["filing_date"] == "2024-02-01"
        assert row["net_margin"] == pytest.approx(0.12)

    def test_exact_filing_date_included(self, pit_db):
        row = pit.get_fundamental_as_of("TEST", "2025-02-01", db_path=pit_db)
        assert row["fiscal_year_end"] == "2024"

    def test_future_filings_excluded(self, pit_db):
        row = pit.get_fundamental_as_of("TEST", "2025-12-31", db_path=pit_db)
        assert row is not None
        assert row["fiscal_year_end"] == "2024"  # not the 2026-dated FY2025 row

    def test_empty_filing_date_excluded(self, pit_db):
        row = pit.get_fundamental_as_of("TEST", "2020-01-01", db_path=pit_db)
        assert row is None  # only undated rows exist before 2023

    def test_none_before_first_filing(self, pit_db):
        assert pit.get_fundamental_as_of("TEST", "2022-01-01", db_path=pit_db) is None

    def test_ticker_isolation(self, pit_db):
        row = pit.get_fundamental_as_of("OTHER", "2025-06-01", db_path=pit_db)
        assert row["ticker"] == "OTHER"
        assert row["net_margin"] == pytest.approx(0.99)

    def test_missing_db_returns_none(self, tmp_path):
        assert pit.get_fundamental_as_of("TEST", "2025-01-01",
                                         db_path=str(tmp_path / "nope.db")) is None

    def test_invalid_as_of_raises(self, pit_db):
        with pytest.raises(ValueError):
            pit.get_fundamental_as_of("TEST", "not-a-date", db_path=pit_db)

    def test_case_insensitive_ticker(self, pit_db):
        assert pit.get_fundamental_as_of("test", "2025-01-01", db_path=pit_db) is not None


class TestNormalizeDate:
    def test_iso_passthrough(self):
        assert pit._normalize_date("2024-09-28") == "2024-09-28"

    def test_datetime_string_trimmed(self):
        assert pit._normalize_date("2024-09-28T00:00:00") == "2024-09-28"
        assert pit._normalize_date("2024-09-28 12:30") == "2024-09-28"

    def test_empty(self):
        assert pit._normalize_date("") == ""
        assert pit._normalize_date(None) == ""


class TestCountCachedFilings:
    def test_counts_all_rows(self, pit_db):
        assert pit.count_cached_filings("TEST", db_path=pit_db) == 5

    def test_missing_db_is_zero(self, tmp_path):
        assert pit.count_cached_filings("TEST", db_path=str(tmp_path / "x.db")) == 0


class TestEnsureHistory:
    def test_skips_when_history_complete(self, pit_db, monkeypatch):
        # TEST has 5 filings — above MIN_FILINGS_FOR_HISTORY.
        called = []
        import src.fundamentals.cli_backfill as cb

        monkeypatch.setattr(cb, "backfill_ticker",
                            lambda *a, **k: called.append(a) or 0)
        assert pit.ensure_history("TEST", db_path=pit_db) == 0
        assert not called

    def test_triggers_backfill_when_thin(self, pit_db, monkeypatch):
        import src.fundamentals.cli_backfill as cb

        called = []

        def fake_backfill(ticker, start_year, end_year, db_path=None):
            called.append((ticker, start_year, end_year))
            return 3

        monkeypatch.setattr(cb, "backfill_ticker", fake_backfill)
        assert pit.ensure_history("OTHER", db_path=pit_db) == 3
        assert called and called[0][0] == "OTHER"

    def test_backfill_failure_is_swallowed(self, pit_db, monkeypatch):
        import src.fundamentals.cli_backfill as cb

        def boom(*a, **k):
            raise RuntimeError("network down")

        monkeypatch.setattr(cb, "backfill_ticker", boom)
        assert pit.ensure_history("OTHER", db_path=pit_db) == 0


class TestCliBackfill:
    def test_store_row_derives_empty_fiscal_year(self, tmp_path):
        from src.fundamentals.cli_backfill import _store_row

        db = str(tmp_path / "store.db")
        with sqlite3.connect(db) as conn:
            conn.execute(
                """
                CREATE TABLE fundamentals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ticker TEXT NOT NULL, company_name TEXT, cik TEXT,
                    fiscal_year_end TEXT, filing_date TEXT, period_end_date TEXT,
                    revenue REAL, net_income REAL, operating_income REAL,
                    free_cash_flow REAL, total_debt REAL,
                    cash_and_equivalents REAL, total_assets REAL,
                    stockholders_equity REAL, eps_diluted REAL,
                    gross_margin REAL, operating_margin REAL, net_margin REAL,
                    roa REAL, roe REAL, roic REAL, current_ratio REAL,
                    quick_ratio REAL, debt_to_equity REAL, debt_to_assets REAL,
                    asset_turnover REAL, fcf_margin REAL, fcf_conversion REAL,
                    capex_pct_revenue REAL,
                    stored_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(ticker, fiscal_year_end)
                )
                """
            )
            conn.commit()

        _store_row({"ticker": "FISK", "fiscal_year_end": "",
                    "period_end_date": "2023-12-31"}, db_path=db)
        with sqlite3.connect(db) as conn:
            row = conn.execute(
                "SELECT fiscal_year_end FROM fundamentals WHERE ticker='FISK'"
            ).fetchone()
        assert row[0] == "2023"

    def test_store_row_raises_without_any_year(self, tmp_path):
        from src.fundamentals.cli_backfill import _store_row

        with pytest.raises(ValueError):
            _store_row({"ticker": "FISK"}, db_path=str(tmp_path / "x.db"))

    def test_backfill_ticker_stubs_edgar(self, tmp_path, monkeypatch):
        """backfill_ticker stores one row per stubbed fiscal year."""
        import src.fundamentals.cli_backfill as cb

        monkeypatch.setattr(cb, "REQUEST_PACING_SECONDS", 0)

        class StubFinancials:
            pass

        class StubTenK:
            period_of_report = "2023-12-31"
            filing_date = "2024-02-01"
            financials = StubFinancials()

        class StubFilings:
            def __init__(self):
                self._items = [StubTenK()]

            def __len__(self):
                return len(self._items)

            def __iter__(self):
                return iter(self._items)

            def latest(self):
                items = self._items

                class F:
                    def obj(self):
                        return items[0]

                return F()

        class StubCompany:
            name = "Stub Co"
            cik = "0000000099"

            def __init__(self, ticker):
                pass

            def get_filings(self, form=None, year=None, amendments=False):
                return StubFilings() if year == 2023 else None

        import edgar
        monkeypatch.setattr(edgar, "Company", StubCompany)
        monkeypatch.setattr(
            "src.fundamentals.dataclass.FinancialRaw.from_financials",
            classmethod(lambda cls, fin, ticker="": cls(revenue=1000.0,
                                                         net_income=100.0)),
        )

        db = str(tmp_path / "bf.db")
        with sqlite3.connect(db) as conn:
            conn.execute(
                """
                CREATE TABLE fundamentals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ticker TEXT NOT NULL, company_name TEXT, cik TEXT,
                    fiscal_year_end TEXT, filing_date TEXT, period_end_date TEXT,
                    revenue REAL, net_income REAL, operating_income REAL,
                    free_cash_flow REAL, total_debt REAL,
                    cash_and_equivalents REAL, total_assets REAL,
                    stockholders_equity REAL, eps_diluted REAL,
                    gross_margin REAL, operating_margin REAL, net_margin REAL,
                    roa REAL, roe REAL, roic REAL, current_ratio REAL,
                    quick_ratio REAL, debt_to_equity REAL, debt_to_assets REAL,
                    asset_turnover REAL, fcf_margin REAL, fcf_conversion REAL,
                    capex_pct_revenue REAL,
                    stored_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(ticker, fiscal_year_end)
                )
                """
            )
            conn.commit()

        stored = cb.backfill_ticker("STUB", 2021, 2023, db_path=db)
        assert stored == 1
        row = pit.get_fundamental_as_of("STUB", "2024-06-01", db_path=db)
        assert row["fiscal_year_end"] == "2023"
        assert row["revenue"] == 1000.0