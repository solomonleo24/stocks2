"""SQLite storage for fundamental analysis and valuation data.

Handles table creation, upserting fundamental data from SEC 10-K filings,
querying stored records, tracking ingestion metadata, and persisting
DCF/FCF valuation results.

Each fundamental record is uniquely identified by (ticker, fiscal_year_end).
Each valuation record is uniquely identified by (ticker, scenario, horizon, method).
"""

from __future__ import annotations

import json
import logging
import sqlite3
from pathlib import Path
from typing import Optional

from src.fundamentals import Fundamental
from src.fundamentals.valuation import ValuationSummary

logger = logging.getLogger(__name__)


DB_NAME = "stocks.db"

#: Column order for quarterly_fundamentals INSERTs (kept beside upsert_quarterly).
QUARTERLY_COLUMNS = [
    "ticker", "company_name", "cik", "accession_no", "form",
    "filing_date", "period_end_date", "fiscal_year", "quarter_label",
    "revenue", "revenue_ytd", "operating_income", "operating_income_ytd",
    "net_income", "net_income_ytd", "eps_diluted", "shares_outstanding",
    "total_assets", "cash_and_equivalents", "stockholders_equity",
    "current_assets", "current_liabilities", "long_term_debt",
    "short_term_debt", "operating_cash_flow", "capital_expenditures",
    "free_cash_flow", "management_discussion_text", "risk_update_text",
    "raw_filing_url",
    # 10-K parity additions (shared raw rows + derived ratios; see 2027-01 alignment):
    "gross_profit", "cost_of_revenue", "inventories", "accounts_receivable_net",
    "operating_leases_noncurrent", "finance_leases_current",
    "finance_leases_noncurrent", "common_shares_outstanding",
    "operating_margin", "net_margin", "roa", "roe",
    "debt_to_equity", "current_ratio", "asset_turnover", "fcf_margin",
]

#: Migration: shared raw rows the ANNUAL table lacked until the 2027-01
#: alignment (10-K parity with quarterly_fundamentals). Same additive ALTERs.
_ANNUAL_ADDED_COLUMNS = {
    "gross_profit": "REAL",
    "cost_of_revenue": "REAL",
    "inventories": "REAL",
    "accounts_receivable_net": "REAL",
    "current_assets": "REAL",
    "current_liabilities": "REAL",
    "short_term_debt": "REAL",
    "long_term_debt": "REAL",
    "operating_leases_noncurrent": "REAL",
    "finance_leases_current": "REAL",
    "finance_leases_noncurrent": "REAL",
}

#: Migration: quarterly columns added after the table first shipped. Applied on
#: every FundamentalsStorage init so old databases self-heal without a script.
_QUARTERLY_ADDED_COLUMNS = {
    "gross_profit": "REAL",
    "cost_of_revenue": "REAL",
    "inventories": "REAL",
    "accounts_receivable_net": "REAL",
    "operating_leases_noncurrent": "REAL",
    "finance_leases_current": "REAL",
    "finance_leases_noncurrent": "REAL",
    "common_shares_outstanding": "REAL",
    "operating_margin": "REAL",
    "net_margin": "REAL",
    "roa": "REAL",
    "roe": "REAL",
    "debt_to_equity": "REAL",
    "current_ratio": "REAL",
    "asset_turnover": "REAL",
    "fcf_margin": "REAL",
}


def _ratio(num, den):
    """Safe divide returning None for missing/zero denominators."""
    if num is None or den in (None, 0):
        return None
    try:
        return float(num) / float(den)
    except (TypeError, ValueError):
        return None


def _fill_derived_ratios(row: dict) -> dict:
    """Derive ratio columns from THIS row's raw values before storage.

    Annual ``fundamentals`` stores the same ratios; deriving them at write time
    keeps both tables' shared contract complete so pit.get_filings_as_of can serve
    either filing type without post-hoc computation. Mutates and returns ``row``;
    existing non-None keys are left untouched (explicit callers win).
    """
    rev = row.get("revenue")
    # YTD-basis revenue when only a quarter column exists would distort margins;
    # prefer whichever basis matches operating_income/net_income actually stored.
    oi_rev = rev if row.get("operating_income_ytd") is None else rev
    rows_map = {
        "operating_margin": (_safe(row.get("operating_income")), _safe(oi_rev)),
        "net_margin": (_safe(row.get("net_income")), _safe(rev)),
        "roa": (_safe(row.get("net_income")), _safe(row.get("total_assets"))),
        "roe": (_safe(row.get("net_income")), _safe(row.get("stockholders_equity"))),
        "debt_to_equity": (_safe(_sum_debt(row)), _safe(row.get("stockholders_equity"))),
        "current_ratio": (_safe(row.get("current_assets")), _safe(row.get("current_liabilities"))),
        "asset_turnover": (_safe(rev), _safe(row.get("total_assets"))),
        "fcf_margin": (_safe(row.get("free_cash_flow")), _safe(rev)),
    }
    for col, (num, den) in rows_map.items():
        if row.get(col) is None:
            row[col] = _ratio(num, den)
    return row


def _safe(v):
    """Float-ify a value; None/NaN pass through as None."""
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if f != f else f  # NaN -> None


def _sum_debt(row: dict):
    """Total debt = short-term + long-term (+ finance leases) components.

    Returns None only when EVERY component is missing; a single present leg
    yields that leg's value (partial coverage beats blank). Operating-lease
    liabilities are deliberately excluded — most filers tag them separately
    from borrowings and the annual path counts funded debt only.
    """
    parts = [_safe(row.get(c)) for c in ("short_term_debt", "long_term_debt",
                                         "finance_leases_current", "finance_leases_noncurrent")]
    present = [p for p in parts if p is not None]
    if not present:
        return None
    return sum(present)


class FundamentalsStorage:
    """Persist extracted fundamentals to SQLite.

    Args:
        sqlite_path: Path to the SQLite database file. Defaults to data/stocks.db.
    """

    def __init__(self, sqlite_path: Optional[str] = None) -> None:
        self._sqlite_path = Path(sqlite_path) if sqlite_path else self._default_sqlite_path()
        self._init_sqlite()
        # Self-heal legacy databases whose tables predate the shared-row
        # alignment (CREATE TABLE IF NOT EXISTS never modifies existing DDL).
        self._ensure_added_columns("fundamentals", _ANNUAL_ADDED_COLUMNS)
        self._ensure_added_columns("quarterly_fundamentals", _QUARTERLY_ADDED_COLUMNS)

    @staticmethod
    def _default_sqlite_path() -> Path:
        return Path("data") / DB_NAME

    def _init_sqlite(self) -> None:
        """Create tables if they don't exist."""
        self._sqlite_path.parent.mkdir(parents=True, exist_ok=True)

        with sqlite3.connect(str(self._sqlite_path)) as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS fundamentals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ticker TEXT NOT NULL,
                    company_name TEXT,
                    cik TEXT,
                    fiscal_year_end TEXT,
                    filing_date TEXT,
                    period_end_date TEXT,
                    -- Shared raw rows (2027-01 10-K/10-Q parity alignment):
                    gross_profit REAL,
                    cost_of_revenue REAL,
                    inventories REAL,
                    accounts_receivable_net REAL,
                    current_assets REAL,
                    current_liabilities REAL,
                    short_term_debt REAL,
                    long_term_debt REAL,
                    operating_leases_noncurrent REAL,
                    finance_leases_current REAL,
                    finance_leases_noncurrent REAL,
                    shares_outstanding REAL,
                    revenue REAL,
                    net_income REAL,
                    operating_income REAL,
                    free_cash_flow REAL,
                    total_debt REAL,
                    cash_and_equivalents REAL,
                    total_assets REAL,
                    stockholders_equity REAL,
                    eps_diluted REAL,
                    gross_margin REAL,
                    operating_margin REAL,
                    net_margin REAL,
                    roa REAL,
                    roe REAL,
                    roic REAL,
                    current_ratio REAL,
                    quick_ratio REAL,
                    debt_to_equity REAL,
                    debt_to_assets REAL,
                    asset_turnover REAL,
                    fcf_margin REAL,
                    fcf_conversion REAL,
                    capex_pct_revenue REAL,
                    business_description_text TEXT,
                    risk_factors_text TEXT,
                    management_discussion_text TEXT,
                    stored_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(ticker, fiscal_year_end)
                );

                CREATE INDEX IF NOT EXISTS idx_fundamentals_ticker ON fundamentals(ticker);
                CREATE INDEX IF NOT EXISTS idx_fundamentals_fiscal_year ON fundamentals(fiscal_year_end);
                CREATE INDEX IF NOT EXISTS idx_fundamentals_filing_date ON fundamentals(filing_date);

                -- 10-Q quarterly granularity lives HERE (same DB, own table) so the
                -- annual ``fundamentals`` semantics stay untouched: attach_pit /
                -- eps_growth / trailing-P/E code paths keep reading ANNUAL rows only,
                -- while TTM features can union both tables via pit.get_filings_as_of.
                -- Income/cash-flow values are stored per XBRL period basis:
                --   *_q columns    = single-quarter (the filing's "(Qn)" column)
                --   *_ytd columns  = year-to-date as reported (the "(YTD)" column)
                -- Balance-sheet items are instants (point-in-time, no YTD twin).
                -- Cash-flow items (operating_cash_flow, capital_expenditures,
                -- free_cash_flow) are YTD-basis in practice: 10-Q CF frames expose
                -- no quarterly split; diff consecutive YTD rows for standalone qtrs.
                -- Summing four consecutive _q rows gives a true TTM figure; diffing
                -- consecutive _ytd rows gives standalone quarters when needed.
                CREATE TABLE IF NOT EXISTS quarterly_fundamentals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ticker TEXT NOT NULL,
                    company_name TEXT,
                    cik TEXT,
                    accession_no TEXT,
                    form TEXT DEFAULT '10-Q',
                    filing_date TEXT,
                    period_end_date TEXT NOT NULL,
                    fiscal_year TEXT,
                    quarter_label TEXT,
                    revenue REAL,
                    revenue_ytd REAL,
                    operating_income REAL,
                    operating_income_ytd REAL,
                    net_income REAL,
                    net_income_ytd REAL,
                    eps_diluted REAL,
                    shares_outstanding REAL,
                    total_assets REAL,
                    cash_and_equivalents REAL,
                    stockholders_equity REAL,
                    current_assets REAL,
                    current_liabilities REAL,
                    long_term_debt REAL,
                    short_term_debt REAL,
                    operating_cash_flow REAL,
                    capital_expenditures REAL,
                    free_cash_flow REAL,
                    -- Shared raw rows (10-K parity; 2027-01 alignment so both filing
                    -- types expose the same contract for pit.get_filings_as_of):
                    gross_profit REAL,
                    cost_of_revenue REAL,
                    inventories REAL,
                    accounts_receivable_net REAL,
                    operating_leases_noncurrent REAL,
                    finance_leases_current REAL,
                    finance_leases_noncurrent REAL,
                    common_shares_outstanding REAL,
                    -- Derived ratios computed at write time from THIS row's values:
                    operating_margin REAL,
                    net_margin REAL,
                    roa REAL,
                    roe REAL,
                    debt_to_equity REAL,
                    current_ratio REAL,
                    asset_turnover REAL,
                    fcf_margin REAL,
                    management_discussion_text TEXT,
                    risk_update_text TEXT,
                    raw_filing_url TEXT,
                    stored_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(ticker, period_end_date)
                );

                CREATE INDEX IF NOT EXISTS idx_quarterly_ticker ON quarterly_fundamentals(ticker);
                CREATE INDEX IF NOT EXISTS idx_quarterly_period ON quarterly_fundamentals(period_end_date);
                CREATE INDEX IF NOT EXISTS idx_quarterly_filing_date ON quarterly_fundamentals(filing_date);

                CREATE TABLE IF NOT EXISTS fundamental_metadata (
                    key TEXT PRIMARY KEY,
                    value TEXT,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS valuation_results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ticker TEXT NOT NULL,
                    company_name TEXT,
                    current_price REAL,
                    scenario TEXT NOT NULL,
                    horizon INTEGER NOT NULL,
                    method TEXT NOT NULL,
                    enterprise_value REAL,
                    equity_value REAL,
                    fair_value_per_share REAL,
                    upside_percent REAL,
                    wacc_percent REAL,
                    terminal_value REAL,
                    eps_cagr_percent REAL,
                    projections_json TEXT,
                    result_json TEXT,
                    stored_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(ticker, scenario, horizon, method)
                );

                CREATE INDEX IF NOT EXISTS idx_valuation_ticker ON valuation_results(ticker);
                CREATE INDEX IF NOT EXISTS idx_valuation_scenario ON valuation_results(scenario);
                CREATE INDEX IF NOT EXISTS idx_valuation_horizon ON valuation_results(horizon);
            """)

    @staticmethod
    def _derive_fiscal_year(fiscal_year_end: str, period_end_date: str) -> str:
        """Derive the fiscal year label when the extractor leaves it empty.

        The 10-K extraction path sometimes stores an empty ``fiscal_year_end``
        (e.g. when period metadata is missing). An empty fiscal year collides
        on the ``(ticker, fiscal_year_end)`` unique key and clobbers history,
        so we fall back to the year of ``period_end_date``.

        Args:
            fiscal_year_end: Raw fiscal year label (may be empty).
            period_end_date: Period end date (YYYY-MM-DD) or empty.

        Returns:
            A non-empty fiscal year label (YYYY), or the empty string when
            neither input carries a year.
        """
        value = (fiscal_year_end or "").strip()
        if value:
            return value
        period = (period_end_date or "").strip()
        if len(period) >= 4 and period[:4].isdigit():
            return period[:4]
        return ""

    def upsert_fundamental(self, fundamental: Fundamental) -> int:
        """Insert or update a fundamental record.

        Upserts based on the unique constraint (ticker, fiscal_year_end).
        The Fundamental dataclass fields are flattened into individual columns.

        History is retained per fiscal year. Rows whose fiscal year cannot be
        derived (empty after the fallback) are skipped instead of colliding on
        the unique key and clobbering each other — see
        :meth:`_derive_fiscal_year`.

        Args:
            fundamental: The Fundamental object to store.

        Returns:
            Number of rows affected (1 = inserted or replaced, 0 = skipped
            because the fiscal year could not be derived).
        """
        f = fundamental
        fin = f.financials
        prof = f.profitability
        solv = f.solvency
        eff = f.efficiency
        cfq = f.cash_flow_quality

        f.fiscal_year_end = self._derive_fiscal_year(
            f.fiscal_year_end, f.period_end_date
        )
        if not f.fiscal_year_end:
            logger.warning(
                "Skipping upsert for %s: no fiscal_year_end and no "
                "period_end_date to derive one from", f.ticker,
            )
            return 0

        self._ensure_added_columns("fundamentals", _ANNUAL_ADDED_COLUMNS)
        ann_extra_cols = [
            "gross_profit", "cost_of_revenue", "inventories",
            "accounts_receivable_net", "current_assets", "current_liabilities",
            "short_term_debt", "long_term_debt",
            "operating_leases_noncurrent", "finance_leases_current",
            "finance_leases_noncurrent",
        ]
        n_base = 32
        with sqlite3.connect(str(self._sqlite_path)) as conn:
            cursor = conn.execute(f"""
                INSERT INTO fundamentals (
                    ticker, company_name, cik, fiscal_year_end,
                    filing_date, period_end_date,
                    revenue, net_income, operating_income, free_cash_flow,
                    total_debt, cash_and_equivalents, total_assets, stockholders_equity,
                    eps_diluted,
                    gross_margin, operating_margin, net_margin, roa, roe, roic,
                    current_ratio, quick_ratio, debt_to_equity, debt_to_assets,
                    asset_turnover, fcf_margin, fcf_conversion, capex_pct_revenue,
                    business_description_text, risk_factors_text, management_discussion_text,
                    {', '.join(ann_extra_cols)}
                ) VALUES ({', '.join(['?'] * (n_base + len(ann_extra_cols)))})
                ON CONFLICT(ticker, fiscal_year_end) DO UPDATE SET
                    company_name = excluded.company_name,
                    cik = excluded.cik,
                    fiscal_year_end = excluded.fiscal_year_end,
                    filing_date = excluded.filing_date,
                    period_end_date = excluded.period_end_date,
                    revenue = excluded.revenue,
                    net_income = excluded.net_income,
                    operating_income = excluded.operating_income,
                    free_cash_flow = excluded.free_cash_flow,
                    total_debt = excluded.total_debt,
                    cash_and_equivalents = excluded.cash_and_equivalents,
                    total_assets = excluded.total_assets,
                    stockholders_equity = excluded.stockholders_equity,
                    eps_diluted = excluded.eps_diluted,
                    gross_margin = excluded.gross_margin,
                    operating_margin = excluded.operating_margin,
                    net_margin = excluded.net_margin,
                    roa = excluded.roa,
                    roe = excluded.roe,
                    roic = excluded.roic,
                    current_ratio = excluded.current_ratio,
                    quick_ratio = excluded.quick_ratio,
                    debt_to_equity = excluded.debt_to_equity,
                    debt_to_assets = excluded.debt_to_assets,
                    asset_turnover = excluded.asset_turnover,
                    fcf_margin = excluded.fcf_margin,
                    fcf_conversion = excluded.fcf_conversion,
                    capex_pct_revenue = excluded.capex_pct_revenue,
                    business_description_text = excluded.business_description_text,
                    risk_factors_text = excluded.risk_factors_text,
                    management_discussion_text = excluded.management_discussion_text,
                    gross_profit = excluded.gross_profit,
                    cost_of_revenue = excluded.cost_of_revenue,
                    inventories = excluded.inventories,
                    accounts_receivable_net = excluded.accounts_receivable_net,
                    current_assets = excluded.current_assets,
                    current_liabilities = excluded.current_liabilities,
                    short_term_debt = excluded.short_term_debt,
                    long_term_debt = excluded.long_term_debt,
                    operating_leases_noncurrent = excluded.operating_leases_noncurrent,
                    finance_leases_current = excluded.finance_leases_current,
                    finance_leases_noncurrent = excluded.finance_leases_noncurrent,
                    stored_at = CURRENT_TIMESTAMP
            """, (
                f.ticker,
                f.company_name,
                f.cik,
                f.fiscal_year_end,
                f.filing_date,
                f.period_end_date,
                fin.revenue,
                fin.net_income,
                fin.operating_income,
                fin.free_cash_flow,
                fin.total_debt,
                fin.cash_and_cash_equivalents,
                fin.total_assets,
                fin.stockholders_equity,
                fin.eps_diluted,
                prof.gross_margin,
                prof.operating_margin,
                prof.net_margin,
                prof.roa,
                prof.roe,
                prof.roic,
                solv.current_ratio,
                solv.quick_ratio,
                solv.debt_to_equity,
                solv.debt_to_assets,
                eff.asset_turnover,
                cfq.fcf_margin,
                cfq.fcf_conversion,
                cfq.capex_pct_revenue,
                f.business_description_text,
                f.risk_factors_text,
                f.management_discussion_text,
                # Shared raw rows (10-K parity additions, 2027-01):
                fin.gross_profit,
                fin.cost_of_revenue,
                fin.inventory,
                fin.accounts_receivable,
                fin.current_assets,
                fin.current_liabilities,
                fin.short_term_debt,
                fin.long_term_debt,
                getattr(fin, "operating_lease_liability_noncurrent", None),
                getattr(fin, "finance_lease_liability_current", None),
                getattr(fin, "finance_lease_liability_noncurrent", None),
            ))
            conn.commit()
            return cursor.rowcount

    def query(
        self,
        ticker: Optional[str] = None,
        year: Optional[str] = None,
        limit: int = 100,
    ) -> list[dict]:
        """Query stored fundamentals.

        Args:
            ticker: Filter by ticker symbol.
            year: Filter by fiscal year end (e.g., "2024").
            limit: Maximum results to return.

        Returns:
            List of dicts with all stored fields.
        """
        conditions: list[str] = []
        params: list = []

        if ticker:
            conditions.append("ticker = ?")
            params.append(ticker.upper())

        if year:
            conditions.append("fiscal_year_end = ?")
            params.append(year)

        where = " AND ".join(conditions) if conditions else "1=1"
        query = f"SELECT * FROM fundamentals WHERE {where} ORDER BY filing_date DESC LIMIT ?"
        params.append(limit)

        with sqlite3.connect(str(self._sqlite_path)) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(query, params).fetchall()
            return [dict(row) for row in rows]

    def update_metadata(self, key: str, value: str) -> None:
        """Update ingestion metadata.

        Args:
            key: Metadata key.
            value: Metadata value.
        """
        with sqlite3.connect(str(self._sqlite_path)) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO fundamental_metadata (key, value) VALUES (?, ?)",
                (key, value),
            )
            conn.commit()

    def get_metadata(self) -> dict:
        """Retrieve ingestion metadata.

        Returns:
            Dict of metadata key-value pairs.
        """
        with sqlite3.connect(str(self._sqlite_path)) as conn:
            rows = conn.execute("SELECT * FROM fundamental_metadata").fetchall()
            return {row[0]: row[1] for row in rows}

    def get_total_count(self) -> int:
        """Return total number of fundamental records in the database."""
        with sqlite3.connect(str(self._sqlite_path)) as conn:
            return conn.execute("SELECT COUNT(*) FROM fundamentals").fetchone()[0]

    def upsert_quarterly(self, row: dict) -> int:
        """Insert or update one 10-Q record in ``quarterly_fundamentals``.

        Upserts on (ticker, period_end_date) so an amended filing for the same
        quarter replaces rather than duplicates. Unknown keys are ignored; all
        values must already be primitives (None allowed).

        Args:
            row: Column dict keyed by quarterly_fundamentals column names.

        Returns:
            Number of rows affected.

        Raises:
            ValueError: When ticker or period_end_date is missing (unique key).
        """
        if not str(row.get("ticker") or "").strip() or not str(row.get("period_end_date") or "").strip():
            raise ValueError(
                f"Cannot store quarterly row without ticker+period_end_date: {row.get('ticker')}"
            )
        self._ensure_added_columns("quarterly_fundamentals", _QUARTERLY_ADDED_COLUMNS)
        columns = list(QUARTERLY_COLUMNS)
        row = dict(row)
        _fill_derived_ratios(row)   # write-time derivation from THIS row (no lookahead)

        placeholders = ", ".join("?" for _ in columns)
        updates = ", ".join(f"{c} = excluded.{c}" for c in columns if c not in ("ticker", "period_end_date"))
        with sqlite3.connect(str(self._sqlite_path)) as conn:
            cursor = conn.execute(
                f"INSERT INTO quarterly_fundamentals ({', '.join(columns)}) "
                f"VALUES ({placeholders}) "
                f"ON CONFLICT(ticker, period_end_date) DO UPDATE SET {updates}, "
                "stored_at = CURRENT_TIMESTAMP",
                tuple(row.get(c) for c in columns),
            )
            conn.commit()
            return cursor.rowcount

    def _ensure_added_columns(self, table: str, additions: dict[str, str]) -> None:
        """Additively ALTER TABLE any missing parity columns.

        CREATE TABLE IF NOT EXISTS never modifies an existing table, so old
        databases need this migration step; it is idempotent and cheap.
        """
        with sqlite3.connect(str(self._sqlite_path)) as conn:
            have = {r[1] for r in conn.execute(f"PRAGMA table_info({table})")}
            for col, sqltype in additions.items():
                if col not in have:
                    conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {sqltype}")
            conn.commit()

    def query_quarterly(
        self,
        ticker: Optional[str] = None,
        limit: int = 200,
        include_text: bool = False,
    ) -> list[dict]:
        """Query stored 10-Q records, newest period first.

        Args:
            ticker: Filter by ticker symbol.
            limit: Maximum results to return.
            include_text: When False (default), drop the large text blobs from
                each row so analytics queries stay cheap.

        Returns:
            List of dicts with the stored fields.
        """
        _TEXT_COLS = {"management_discussion_text", "risk_update_text"}
        select = "*" if include_text else ", ".join(
            c for c in (["id"] + list(QUARTERLY_COLUMNS) + ["stored_at"]) if c not in _TEXT_COLS
        )
        conditions: list[str] = []
        params: list = []
        if ticker:
            conditions.append("ticker = ?")
            params.append(ticker.upper())
        where = " AND ".join(conditions) if conditions else "1=1"
        with sqlite3.connect(str(self._sqlite_path)) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                f"SELECT {select} FROM quarterly_fundamentals WHERE {where} "
                "ORDER BY period_end_date DESC LIMIT ?",
                (*params, limit),
            ).fetchall()
            return [dict(r) for r in rows]

    def save_valuation_summary(self, summary: ValuationSummary) -> int:
        """Save a ValuationSummary to the database.

        Stores one row per (scenario, horizon, method) combination.
        Full DCFResult data is stored as JSON in result_json.
        Key fields are also stored as individual columns for querying.

        Args:
            summary: ValuationSummary to persist

        Returns:
            Total number of rows affected
        """
        total = 0
        for scenario_name, horizons in summary.scenarios.items():
            for horizon_str, methods in horizons.items():
                horizon = int(horizon_str)
                for method, result in methods.items():
                    total += self._upsert_valuation_row(
                        summary.ticker,
                        summary.company_name,
                        summary.current_price,
                        scenario_name,
                        horizon,
                        method,
                        result,
                    )
        return total

    def _upsert_valuation_row(
        self,
        ticker: str,
        company_name: str,
        current_price: float,
        scenario: str,
        horizon: int,
        method: str,
        result: object,
    ) -> int:
        """Insert or update a single valuation result row.

        Args:
            ticker: Stock ticker symbol
            company_name: Company display name
            current_price: Current stock price
            scenario: Scenario name (bear/base/bull)
            horizon: Projection horizon in years
            method: Valuation method (dcf/fcf_multiple)
            result: DCFResult object

        Returns:
            Number of rows affected
        """
        result_dict = result.to_dict() if hasattr(result, "to_dict") else result

        with sqlite3.connect(str(self._sqlite_path)) as conn:
            cursor = conn.execute("""
                INSERT INTO valuation_results (
                    ticker, company_name, current_price, scenario, horizon, method,
                    enterprise_value, equity_value, fair_value_per_share,
                    upside_percent, wacc_percent, terminal_value, eps_cagr_percent,
                    projections_json, result_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(ticker, scenario, horizon, method) DO UPDATE SET
                    company_name = excluded.company_name,
                    current_price = excluded.current_price,
                    enterprise_value = excluded.enterprise_value,
                    equity_value = excluded.equity_value,
                    fair_value_per_share = excluded.fair_value_per_share,
                    upside_percent = excluded.upside_percent,
                    wacc_percent = excluded.wacc_percent,
                    terminal_value = excluded.terminal_value,
                    eps_cagr_percent = excluded.eps_cagr_percent,
                    projections_json = excluded.projections_json,
                    result_json = excluded.result_json,
                    stored_at = CURRENT_TIMESTAMP
            """, (
                ticker,
                company_name,
                current_price,
                scenario,
                horizon,
                method,
                result_dict.get("enterprise_value"),
                result_dict.get("equity_value"),
                result_dict.get("fair_value_per_share"),
                result_dict.get("upside_percent"),
                result_dict.get("wacc_percent"),
                result_dict.get("terminal_value"),
                result_dict.get("eps_cagr_percent"),
                json.dumps(result_dict.get("projections", [])),
                json.dumps(result_dict),
            ))
            conn.commit()
            return cursor.rowcount

    def query_valuation(
        self,
        ticker: Optional[str] = None,
        scenario: Optional[str] = None,
        horizon: Optional[int] = None,
        method: Optional[str] = None,
        limit: int = 100,
    ) -> list[dict]:
        """Query stored valuation results.

        Args:
            ticker: Filter by ticker symbol.
            scenario: Filter by scenario (bear/base/bull).
            horizon: Filter by projection horizon in years.
            method: Filter by method (dcf/fcf_multiple).
            limit: Maximum results to return.

        Returns:
            List of dicts with all stored valuation fields plus parsed JSON.
        """
        conditions: list[str] = []
        params: list = []

        if ticker:
            conditions.append("ticker = ?")
            params.append(ticker.upper())
        if scenario:
            conditions.append("scenario = ?")
            params.append(scenario)
        if horizon is not None:
            conditions.append("horizon = ?")
            params.append(horizon)
        if method:
            conditions.append("method = ?")
            params.append(method)

        where = " AND ".join(conditions) if conditions else "1=1"
        query = f"SELECT * FROM valuation_results WHERE {where} ORDER BY stored_at DESC LIMIT ?"
        params.append(limit)

        with sqlite3.connect(str(self._sqlite_path)) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(query, params).fetchall()
            results = []
            for row in rows:
                d = dict(row)
                if d.get("projections_json"):
                    d["projections"] = json.loads(d.pop("projections_json"))
                else:
                    d["projections"] = []
                if d.get("result_json"):
                    d["result"] = json.loads(d.pop("result_json"))
                else:
                    d["result"] = {}
                results.append(d)
            return results

    def get_total_valuation_count(self) -> int:
        """Return total number of valuation result records in the database."""
        with sqlite3.connect(str(self._sqlite_path)) as conn:
            return conn.execute("SELECT COUNT(*) FROM valuation_results").fetchone()[0]
