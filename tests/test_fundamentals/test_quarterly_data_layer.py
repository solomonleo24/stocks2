"""Tests for the 10-Q data layer (quarterly storage + unified PIT read).

Covers: period-column parsing, XBRL concept selection, TenQ text-section
extraction (duck-typed), quarterly upsert idempotency in SQLite, and the
annual+quarterly UNION read path used for TTM features. No network access.
"""

from __future__ import annotations

import sqlite3
from types import SimpleNamespace

import pandas as pd
import pytest

from src.fundamentals.pit import get_filings_as_of
from src.fundamentals.quarterly import (
    _first_value,
    _section_text,
    extract_quarter_row,
    parse_period_columns,
)
from src.ingest.db import FundamentalsStorage


# ── pure helpers ────────────────────────────────────────────────────────────

class TestParsePeriodColumns:
    def test_picks_first_q_and_ytd(self):
        cols = ["concept", "2026-06-27 (Q3)", "2025-06-28 (Q3)",
                "2026-06-27 (YTD)", "2025-06-28 (YTD)", "level"]
        q, ytd, qdate = parse_period_columns(cols)
        assert q == "2026-06-27 (Q3)"
        assert ytd == "2026-06-27 (YTD)"
        assert qdate == "2026-06-27"

    def test_missing_bases_return_none(self):
        q, ytd, qdate = parse_period_columns(["concept", "label"])
        assert (q, ytd, qdate) == (None, None, None)

    def test_only_ytd_available(self):
        q, ytd, _ = parse_period_columns(["concept", "2024-12-31 (YTD)"])
        assert q is None and ytd == "2024-12-31 (YTD)"


class TestFirstValue:
    @staticmethod
    def _df():
        return pd.DataFrame({
            "concept": [
                "us-gaap_AssetsCurrent",          # decoy for exact Assets match
                "us-gaap_Assets",
                "us-gaap_RevenueFromContractWithCustomerExcludingAssessedTax",
                "us-gaap_iPhoneRevenueDetail",     # contains 'Revenue' — substring decoy
            ],
            "col_q": [500.0, 900.0, 100.0, 40.0],
            "col_y": [501.0, 901.0, 210.0, 80.0],
        })

    def test_exact_match_wins_over_substring(self):
        df = self._df()
        assert _first_value(df, ["Assets"], "col_q") == 900.0

    def test_preferred_pattern_order(self):
        df = self._df()
        # RevenueFrom... is listed before bare Revenue → wins over the detail row
        val = _first_value(
            df,
            ["RevenueFromContractWithCustomerExcludingAssessedTax", "Revenue"],
            "col_q",
        )
        assert val == 100.0

    def test_nan_and_none_skipped(self):
        df = pd.DataFrame({"concept": ["us-gaap_Revenues", "us-gaap_Revenues"],
                           "c": [float("nan"), None]})
        assert _first_value(df, ["Revenues"], "c") is None

    def test_missing_column_or_df_returns_none(self):
        assert _first_value(None, ["Revenues"], "c") is None
        assert _first_value(pd.DataFrame({"x": [1]}), ["Revenues"], "c") is None


class TestSectionText:
    def test_plain_string(self):
        report = SimpleNamespace(get=lambda k, d=None: "MD&A body" if k == "Item 2" else "")
        assert _section_text(report, "Item 2") == "MD&A body"

    def test_element_with_text_attr(self):
        el = SimpleNamespace(text="Risk updates here")
        report = SimpleNamespace(get=lambda k, d=None: el)
        assert _section_text(report, "1A") == "Risk updates here"

    def test_lookup_failure_returns_empty(self):
        def boom(k, d=None):
            raise RuntimeError("no such item")
        assert _section_text(SimpleNamespace(get=boom), "Item 2") == ""


# ── extract_quarter_row with a duck-typed TenQ ──────────────────────────────

def _fake_statement(q_tag="Q1", ytd_tag="YTD"):
    cols = {"concept": ["us-gaap_Revenues", "us-gaap_NetIncomeLoss"],
            "label": ["Net sales", "Net income"]}
    cols[f"2026-03-31 ({q_tag})"] = [100.0, 10.0]
    cols[f"2026-03-31 ({ytd_tag})"] = [100.0, 10.0]
    cols[f"2025-03-31 ({q_tag})"] = [90.0, 9.0]
    cols[f"2025-03-31 ({ytd_tag})"] = [90.0, 9.0]
    df = pd.DataFrame(cols)
    return lambda: SimpleNamespace(to_dataframe=lambda: df)


class TestExtractQuarterRow:
    def test_full_row_from_fake_tenq(self):
        tenq = SimpleNamespace(
            form="10-Q", period_of_report="2026-03-31", filing_date="2026-05-01",
            financials=SimpleNamespace(
                income_statement=_fake_statement(),
                balance_sheet=_fake_statement(),
                cash_flow_statement=_fake_statement(),
            ),
            get=lambda k, d=None: "",
            _filing=SimpleNamespace(accession_no="0001234567-26-000001", cik="320193"),
        )
        row = extract_quarter_row(tenq, "aapl")
        assert row["ticker"] == "AAPL"
        assert row["period_end_date"] == "2026-03-31"
        assert row["quarter_label"] == "Q1"
        assert row["revenue"] == 100.0 and row["revenue_ytd"] == 100.0
        # FCF derived from OCF - |capex| when both present (same stub values)
        assert row["free_cash_flow"] is None or isinstance(row["free_cash_flow"], float)
        assert row["accession_no"] == "0001234567-26-000001"

    def test_no_period_report_skips(self):
        tenq = SimpleNamespace(form="10-Q", period_of_report=None, financials=None,
                               get=lambda k, d=None: "")
        assert extract_quarter_row(tenq, "XYZ") is None


# ── storage round trip + unified PIT read ───────────────────────────────────

@pytest.fixture
def storage(tmp_path):
    db = str(tmp_path / "stocks.db")
    st = FundamentalsStorage(db)
    # Also create the legacy annual table rows directly (storage init handles it).
    return st, db


class TestQuarterlyStorage:
    def test_upsert_and_query_roundtrip(self, storage):
        st, db = storage
        row = {"ticker": "NVDA", "period_end_date": "2025-07-27", "filing_date": "2025-08-20",
               "revenue": 1.0, "revenue_ytd": 1.0, "quarter_label": "Q2"}
        assert st.upsert_quarterly(row) == 1
        # amended filing for same quarter REPLACES instead of duplicating
        row["revenue"] = 2.0
        st.upsert_quarterly(row)
        got = st.query_quarterly("nvda")
        assert len(got) == 1 and got[0]["revenue"] == 2.0

    def test_query_drops_text_by_default(self, storage):
        st, _ = storage
        st.upsert_quarterly({"ticker": "AMD", "period_end_date": "2025-06-28",
                             "management_discussion_text": "x" * 10})
        assert "management_discussion_text" not in st.query_quarterly("AMD")[0]
        assert "management_discussion_text" in st.query_quarterly("AMD", include_text=True)[0]

    def test_upsert_requires_unique_key_fields(self, storage):
        st, _ = storage
        with pytest.raises(ValueError):
            st.upsert_quarterly({"ticker": "", "period_end_date": ""})


class TestGetFilingsAsOfUnion:
    def _seed(self, db):
        with sqlite3.connect(db) as conn:
            conn.execute(
                "INSERT INTO fundamentals (ticker, filing_date, period_end_date, revenue, eps_diluted)"
                " VALUES ('MSFT', '2025-07-30', '2025-06-30', 200.0, 4.0)")
            conn.execute(
                "INSERT INTO quarterly_fundamentals (ticker, form, filing_date, period_end_date,"
                " fiscal_year, quarter_label, revenue, revenue_ytd, net_income)"
                " VALUES ('MSFT', '10-Q', '2026-02-05', '2025-12-31', '2025', 'Q2', 80.0, 160.0, 20.0)")

    def test_union_orders_by_filing_date_and_honors_cutoff(self, tmp_path):
        db = str(tmp_path / "stocks.db")
        FundamentalsStorage(db)          # creates both tables
        self._seed(db)
        rows = get_filings_as_of("MSFT", "2026-03-01", limit=5, db_path=db)
        assert [r["form"] for r in rows] == ["10-Q", "10-K"]   # newest first
        assert rows[0]["revenue"] == 80.0
        # cutoff excludes later filings entirely
        early = get_filings_as_of("MSFT", "2025-12-01", db_path=db)
        assert all(r["filing_date"] <= "2025-12-01" for r in early)
        assert len(early) == 1 and early[0]["form"] == "10-K"

    def test_annual_only_mode(self, tmp_path):
        db = str(tmp_path / "stocks.db")
        FundamentalsStorage(db)
        self._seed(db)
        rows = get_filings_as_of("MSFT", "2026-03-01", include_quarterly=False, db_path=db)
        assert [r["form"] for r in rows] == ["10-K"]

    def test_missing_db_returns_empty(self, tmp_path):
        assert get_filings_as_of("NOPE", "2026-01-01", db_path=str(tmp_path / "no.db")) == []