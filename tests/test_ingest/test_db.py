"""Tests for the FundamentalsStorage SQLite layer."""

import json
import sqlite3
import tempfile
from pathlib import Path

import pytest

from src.fundamentals.dataclass import (
    Fundamental,
    FinancialRaw,
    Profitability,
    Solvency,
    Efficiency,
    CashFlowQuality,
)
from src.ingest.db import FundamentalsStorage


@pytest.fixture
def sample_fundamental():
    """Create a minimal Fundamental for testing."""
    raw = FinancialRaw(
        revenue=1000.0,
        cost_of_revenue=600.0,
        gross_profit=400.0,
        operating_expenses=200.0,
        operating_income=200.0,
        net_income=154.0,
        total_assets=2000.0,
        total_liabilities=800.0,
        current_liabilities=300.0,
        stockholders_equity=1200.0,
        total_debt=500.0,
        cash_and_cash_equivalents=200.0,
        operating_cash_flow=200.0,
        capital_expenditures=50.0,
        free_cash_flow=150.0,
        eps_diluted=1.54,
    )
    return Fundamental(
        ticker="AAPL",
        company_name="Apple Inc.",
        cik="0000320193",
        fiscal_year_end="2024",
        filing_date="2024-10-31",
        period_end_date="2024-09-28",
        financials=raw,
        profitability=Profitability.from_raw(raw),
        solvency=Solvency.from_raw(raw),
        efficiency=Efficiency.from_raw(raw),
        cash_flow_quality=CashFlowQuality.from_raw(raw),
    )


@pytest.fixture
def storage():
    """Create a temporary SQLite database for testing."""
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db_path = f.name
    try:
        db = FundamentalsStorage(db_path)
        yield db
    finally:
        Path(db_path).unlink(missing_ok=True)


def test_init_creates_tables(storage):
    """Database initialization creates tables."""
    with sqlite3.connect(storage._sqlite_path) as conn:
        tables = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
        table_names = {t[0] for t in tables}
        assert "fundamentals" in table_names
        assert "fundamental_metadata" in table_names


def test_upsert_fundamental(storage, sample_fundamental):
    """Upserting a fundamental inserts a new row."""
    count = storage.upsert_fundamental(sample_fundamental)
    assert count == 1
    assert storage.get_total_count() == 1


def test_upsert_fundamental_unique_constraint(storage, sample_fundamental):
    """Upserting same ticker + period replaces the row."""
    storage.upsert_fundamental(sample_fundamental)
    storage.upsert_fundamental(sample_fundamental)
    assert storage.get_total_count() == 1


def test_upsert_fundamental_different_years(storage, sample_fundamental):
    """Different period_end_date creates a new row."""
    raw2 = FinancialRaw(
        revenue=900.0,
        net_income=140.0,
        operating_income=180.0,
        total_assets=1800.0,
        stockholders_equity=1100.0,
        total_debt=400.0,
        cash_and_cash_equivalents=180.0,
        current_liabilities=280.0,
        total_liabilities=700.0,
        operating_cash_flow=180.0,
        capital_expenditures=40.0,
        free_cash_flow=140.0,
        eps_diluted=1.40,
        cost_of_revenue=550.0,
        gross_profit=350.0,
        operating_expenses=200.0,
    )
    fund2 = Fundamental(
        ticker="AAPL",
        company_name="Apple Inc.",
        cik="0000320193",
        fiscal_year_end="2023",
        filing_date="2023-11-01",
        period_end_date="2023-09-30",
        financials=raw2,
        profitability=Profitability.from_raw(raw2),
        solvency=Solvency.from_raw(raw2),
        efficiency=Efficiency.from_raw(raw2),
        cash_flow_quality=CashFlowQuality.from_raw(raw2),
    )
    storage.upsert_fundamental(sample_fundamental)
    storage.upsert_fundamental(fund2)
    assert storage.get_total_count() == 2


def test_upsert_flattens_metrics(storage, sample_fundamental):
    """Derived metrics are flattened into individual numeric columns.

    The storage schema is denormalized (one column per metric) — there
    are no JSON blob columns. This test guards that the flattening in
    :meth:`FundamentalsStorage.upsert_fundamental` stays in sync with the
    table schema.
    """
    storage.upsert_fundamental(sample_fundamental)

    with sqlite3.connect(storage._sqlite_path) as conn:
        row = conn.execute("SELECT * FROM fundamentals WHERE ticker = ?", ("AAPL",)).fetchone()
        cols = [desc[0] for desc in conn.execute("SELECT * FROM fundamentals").description]
        d = dict(zip(cols, row))

        assert d["revenue"] == pytest.approx(1000.0)
        assert d["net_income"] == pytest.approx(154.0)
        assert d["gross_margin"] == pytest.approx(0.4)
        assert d["operating_margin"] == pytest.approx(0.2)
        assert d["net_margin"] == pytest.approx(0.154)
        assert d["debt_to_equity"] == pytest.approx(500.0 / 1200.0)
        # Text sections stored as-is.
        assert d["business_description_text"] == ""


def test_query_by_ticker(storage, sample_fundamental):
    """Query filters by ticker."""
    storage.upsert_fundamental(sample_fundamental)

    results = storage.query(ticker="AAPL")
    assert len(results) == 1
    assert results[0]["ticker"] == "AAPL"

    results = storage.query(ticker="MSFT")
    assert len(results) == 0


def test_query_by_year(storage, sample_fundamental):
    """Query filters by fiscal year."""
    storage.upsert_fundamental(sample_fundamental)

    results = storage.query(year="2024")
    assert len(results) == 1

    results = storage.query(year="2020")
    assert len(results) == 0


def test_query_combined(storage, sample_fundamental):
    """Query filters by ticker and year combined."""
    storage.upsert_fundamental(sample_fundamental)

    results = storage.query(ticker="AAPL", year="2024")
    assert len(results) == 1

    results = storage.query(ticker="AAPL", year="2020")
    assert len(results) == 0


def test_query_returns_flattened_row(storage, sample_fundamental):
    """Query results carry the flattened numeric metric columns."""
    storage.upsert_fundamental(sample_fundamental)

    results = storage.query(ticker="AAPL")
    row = results[0]

    assert row["revenue"] == pytest.approx(1000.0)
    assert row["gross_margin"] is not None
    assert row["debt_to_equity"] is not None


def test_limit(storage, sample_fundamental):
    """Query respects the limit parameter."""
    raw2 = FinancialRaw(
        revenue=900.0, net_income=140.0, operating_income=180.0,
        total_assets=1800.0, stockholders_equity=1100.0, total_debt=400.0,
        cash_and_cash_equivalents=180.0, current_liabilities=280.0,
        total_liabilities=700.0, operating_cash_flow=180.0,
        capital_expenditures=40.0, free_cash_flow=140.0, eps_diluted=1.40,
        cost_of_revenue=550.0, gross_profit=350.0, operating_expenses=200.0,
    )
    fund2 = Fundamental(
        ticker="AAPL", company_name="Apple Inc.", cik="0000320193",
        fiscal_year_end="2023", filing_date="2023-11-01",
        period_end_date="2023-09-30",
        financials=raw2,
        profitability=Profitability.from_raw(raw2),
        solvency=Solvency.from_raw(raw2),
        efficiency=Efficiency.from_raw(raw2),
        cash_flow_quality=CashFlowQuality.from_raw(raw2),
    )
    storage.upsert_fundamental(sample_fundamental)
    storage.upsert_fundamental(fund2)

    results = storage.query(ticker="AAPL", limit=1)
    assert len(results) == 1


def test_metadata(storage):
    """Metadata can be stored and retrieved."""
    storage.update_metadata("last_update", "2024-01-01")
    meta = storage.get_metadata()
    assert meta["last_update"] == "2024-01-01"


def test_get_total_count(storage, sample_fundamental):
    """Total count reflects actual number of rows."""
    assert storage.get_total_count() == 0

    storage.upsert_fundamental(sample_fundamental)
    assert storage.get_total_count() == 1


def test_custom_sqlite_path():
    """Custom sqlite_path is respected."""
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db_path = f.name
    try:
        db = FundamentalsStorage(db_path)
        assert str(db._sqlite_path) == db_path
        assert db._sqlite_path.exists()
    finally:
        Path(db_path).unlink(missing_ok=True)


def test_derive_fiscal_year_prefers_explicit(storage, sample_fundamental):
    """An explicit fiscal_year_end is kept as-is."""
    assert FundamentalsStorage._derive_fiscal_year("2024", "2024-09-28") == "2024"


def test_derive_fiscal_year_from_period(storage, sample_fundamental):
    """Empty fiscal_year_end falls back to period_end_date year."""
    assert FundamentalsStorage._derive_fiscal_year("", "2024-09-28") == "2024"


def test_derive_fiscal_year_unusable(storage, sample_fundamental):
    """Empty fiscal_year_end and empty period → empty (skip)."""
    assert FundamentalsStorage._derive_fiscal_year("", "") == ""


def test_upsert_derives_empty_fiscal_year(storage):
    """Upserting with empty fiscal_year_end derives it from period_end_date."""
    raw = FinancialRaw(revenue=1000.0, net_income=100.0)
    fund = Fundamental(
        ticker="FISK",
        company_name="Fisk Co.",
        cik="0000000009",
        fiscal_year_end="",
        filing_date="2024-11-01",
        period_end_date="2024-09-28",
        financials=raw,
        profitability=Profitability.from_raw(raw),
        solvency=Solvency.from_raw(raw),
        efficiency=Efficiency.from_raw(raw),
        cash_flow_quality=CashFlowQuality.from_raw(raw),
    )
    assert storage.upsert_fundamental(fund) == 1
    rows = storage.query(ticker="FISK")
    assert len(rows) == 1
    assert rows[0]["fiscal_year_end"] == "2024"


def test_upsert_skips_unusable_fiscal_year(storage):
    """Rows with no derivable fiscal year are skipped, not clobbered."""
    raw = FinancialRaw(revenue=1000.0, net_income=100.0)
    fund = Fundamental(
        ticker="SKIP",
        company_name="Skip Co.",
        cik="0000000010",
        fiscal_year_end="",
        filing_date="2024-11-01",
        period_end_date="",
        financials=raw,
        profitability=Profitability.from_raw(raw),
        solvency=Solvency.from_raw(raw),
        efficiency=Efficiency.from_raw(raw),
        cash_flow_quality=CashFlowQuality.from_raw(raw),
    )
    assert storage.upsert_fundamental(fund) == 0
    assert storage.query(ticker="SKIP") == []


def test_upsert_history_retained_per_fiscal_year(storage):
    """Two filings in different fiscal years both survive (no clobber)."""
    for fy, filed in [("2023", "2023-11-01"), ("2024", "2024-11-01")]:
        raw = FinancialRaw(revenue=1000.0, net_income=100.0)
        fund = Fundamental(
            ticker="HIST",
            company_name="Hist Co.",
            cik="0000000011",
            fiscal_year_end=fy,
            filing_date=filed,
            period_end_date=f"{fy}-09-28",
            financials=raw,
            profitability=Profitability.from_raw(raw),
            solvency=Solvency.from_raw(raw),
            efficiency=Efficiency.from_raw(raw),
            cash_flow_quality=CashFlowQuality.from_raw(raw),
        )
        storage.upsert_fundamental(fund)
    assert len(storage.query(ticker="HIST")) == 2
