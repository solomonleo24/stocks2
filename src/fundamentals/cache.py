"""SQLite-based 10-K filing cache.

Before fetching a 10-K from EDGAR, check the local SQLite database.
If a matching filing exists (same CIK + period end date), use the cached
data instead of making a network request.

After a successful EDGAR fetch, the extracted data + raw filing URL
are cached in the `fundamentals` table.

Two-tier cache strategy:
1. Time-windowed lookup: Check for any 10-K filed within the past 12 months
2. CIK-based lookup: Check for exact CIK + period match (existing behavior)

On cache miss, the data is fetched from EDGAR and cached for future lookups.

Usage::

    from src.fundamentals.cache import (
        get_fundamental_cached,     # Time-windowed lookup (new)
        get_cached_or_fresh,        # Cache check → EDGAR fallback (new)
        get_fundamental_1y_by_year, # Year-specific time-windowed lookup
        get_cached_or_fresh_year,   # Year-specific cache → EDGAR fallback
        get_cached_fundamental,     # CIK-based lookup (existing)
        cache_filing_data,          # Write to cache (existing)
    )

    # Primary entry point for analysis graph nodes:
    fund = get_cached_or_fresh("AAPL")
"""

from __future__ import annotations

import hashlib
import logging
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

DB_PATH = Path(__file__).parent.parent.parent / "data" / "stocks.db"


def _get_db() -> sqlite3.Connection:
    """Open a connection to the stocks SQLite database."""
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def _compute_hash(cik: str, period_end: str, filing_url: str) -> str:
    """Compute a deterministic hash for cache validation."""
    key = f"{cik}|{period_end}|{filing_url}"
    return hashlib.sha256(key.encode()).hexdigest()[:16]


def get_cached_fundamental(
    ticker: str,
    cik: Optional[str] = None,
    period_end_date: Optional[str] = None,
) -> Optional[dict]:
    """Look up a cached 10-K by ticker, optionally filtering by CIK + period.

    Args:
        ticker: Stock ticker symbol
        cik: CIK number (if known, makes lookup more precise)
        period_end_date: Period end date YYYY-MM-DD (if known)

    Returns:
        Dictionary with fundamental data if cached, None otherwise
    """
    conn = _get_db()
    try:
        query = "SELECT * FROM fundamentals WHERE ticker = ?"
        params: list = [ticker]

        conditions = []
        if cik:
            conditions.append("(cik = ? OR cik = ?)")
            params.extend([cik, cik.zfill(10)])
        if period_end_date:
            conditions.append("period_end_date = ?")
            params.append(period_end_date)

        if conditions:
            query += " AND " + " AND ".join(conditions)

        query += " ORDER BY filing_date DESC LIMIT 1"
        row = conn.execute(query, params).fetchone()

        if row:
            logger.info(
                "Cache HIT: %s (CIK=%s, period=%s, filed=%s)",
                ticker, row["cik"], row["period_end_date"], row["filing_date"],
            )
            return dict(row)
        else:
            logger.info("Cache MISS: %s (CIK=%s, period=%s)", ticker, cik, period_end_date)
            return None
    finally:
        conn.close()


def cache_filing_data(fundamental_dict: dict) -> bool:
    """Insert or update a fundamental record in the cache.

    This is the "write" path — called after a fresh EDGAR fetch.
    Upserts by (ticker, CIK, period_end_date) to avoid duplicates.

    Args:
        fundamental_dict: Dict with all fundamental fields (from Fundamental dataclass)

    Returns:
        True if inserted/updated successfully
    """
    conn = _get_db()
    try:
        # Build column list and values from dict keys (skip internal fields)
        skip_keys = {"strategy", "id", "stored_at"}
        columns = [k for k in fundamental_dict if k not in skip_keys and fundamental_dict[k] is not None]
        if not columns:
            return False

        placeholders = ", ".join(["?"] * len(columns))
        col_names = ", ".join(columns)
        values = [fundamental_dict[c] for c in columns]

        # Compute a hash for cache validation
        filing_url = fundamental_dict.get("raw_filing_url") or ""
        filing_hash = _compute_hash(
            fundamental_dict.get("cik", ""),
            fundamental_dict.get("period_end_date", ""),
            filing_url,
        )

        # Use INSERT OR REPLACE (upsert)
        query = f"""
            INSERT OR REPLACE INTO fundamentals (
                ticker, company_name, cik, fiscal_year_end, filing_date,
                period_end_date, revenue, net_income, operating_income,
                free_cash_flow, total_debt, cash_and_equivalents,
                total_assets, stockholders_equity, eps_diluted,
                shares_outstanding,
                gross_margin, operating_margin, net_margin, roa, roe,
                roic, current_ratio, quick_ratio, debt_to_equity,
                debt_to_assets, asset_turnover, fcf_margin, fcf_conversion,
                capex_pct_revenue, business_description_text, risk_factors_text,
                management_discussion_text, raw_filing_url, raw_filing_hash
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        all_columns = [
            "ticker", "company_name", "cik", "fiscal_year_end", "filing_date",
            "period_end_date", "revenue", "net_income", "operating_income",
            "free_cash_flow", "total_debt", "cash_and_equivalents",
            "total_assets", "stockholders_equity", "eps_diluted",
            "shares_outstanding",
            "gross_margin", "operating_margin", "net_margin", "roa", "roe",
            "roic", "current_ratio", "quick_ratio", "debt_to_equity",
            "debt_to_assets", "asset_turnover", "fcf_margin", "fcf_conversion",
            "capex_pct_revenue", "business_description_text", "risk_factors_text",
            "management_discussion_text", "raw_filing_url", "raw_filing_hash",
        ]
        all_values = [fundamental_dict.get(c, None) for c in all_columns]

        conn.execute(query, all_values)
        conn.commit()
        logger.info(
            "Cached %s (CIK=%s, period=%s, filing=%s)",
            fundamental_dict.get("ticker"),
            fundamental_dict.get("cik"),
            fundamental_dict.get("period_end_date"),
            filing_url[:60] + "..." if len(filing_url) > 60 else filing_url,
        )
        return True
    except Exception as e:
        logger.error("Failed to cache filing: %s", e)
        return False
    finally:
        conn.close()


def is_filing_cached(ticker: str, cik: str, period_end_date: str) -> bool:
    """Quick check: does a matching cached filing exist?

    Args:
        ticker: Stock ticker
        cik: CIK number
        period_end_date: Period end date string

    Returns:
        True if a matching cached record exists
    """
    result = get_cached_fundamental(ticker, cik=cik, period_end_date=period_end_date)
    return result is not None


def get_fundamental_cached(ticker: str) -> Optional[dict]:
    """Look up the most recent 10-K for a ticker filed within the past 12 months.

    Queries the SQLite database for any cached filing where the filing_date
    is within the last 12 months. Returns the most recent match.

    This is a lenient lookup — it does not require CIK or period_end_date
    to match. If multiple filings exist within the window, the one with the
    latest filing_date is returned.

    Args:
        ticker: Stock ticker symbol (e.g., "AAPL")

    Returns:
        Dictionary with fundamental data if a recent cached filing exists,
        None otherwise (cache miss — caller should fetch from EDGAR).
    """
    conn = _get_db()
    try:
        query = """
            SELECT * FROM fundamentals
            WHERE ticker = ?
              AND filing_date >= date('now', '-12 months')
            ORDER BY filing_date DESC
            LIMIT 1
        """
        row = conn.execute(query, [ticker]).fetchone()

        if row:
            logger.info(
                "12-month cache HIT: %s (filing_date=%s, period=%s)",
                ticker, row["filing_date"], row["period_end_date"],
            )
            return dict(row)
        else:
            logger.info("12-month cache MISS: %s", ticker)
            return None
    finally:
        conn.close()


def get_cached_or_fresh(ticker: str) -> "Fundamental":
    """Get cached 10-K fundamentals within the past 12 months, or fetch from EDGAR.

    First checks the 12-month cache. If a matching filing exists, returns
    the cached Fundamental object. If the cache misses, delegates to
    `FundamentalExtractor.from_company()` which handles its own CIK-based
    cache check before hitting EDGAR.

    This is the primary entry point for the analysis graph nodes — they
    should use this instead of calling FundamentalExtractor directly.

    Args:
        ticker: Stock ticker symbol (e.g., "AAPL")

    Returns:
        Fundamental object with all raw financials, derived metrics,
        and optional NLP strategy extraction.

    Raises:
        ImportError: If the edgar package is not installed.
        ValueError: If no financial data found for the ticker.
    """
    # Fast path: 12-month cache hit
    cached = get_fundamental_cached(ticker)
    if cached is not None:
        logger.info("get_cached_or_fresh: returning cached 10-K for %s", ticker)
        # Lazy import to avoid circular dependency
        from .extraction import FundamentalExtractor
        return FundamentalExtractor._fundamental_from_cache(cached)

    # Slow path: cache miss — fetch from EDGAR (which has its own CIK cache)
    logger.info("get_cached_or_fresh: cache miss for %s, fetching from EDGAR", ticker)
    from .extraction import FundamentalExtractor
    fundamental = FundamentalExtractor.from_company(ticker)
    return fundamental


def get_fundamental_1y_by_year(ticker: str, year: int) -> Optional[dict]:
    """Look up a 10-K for a specific fiscal year filed within the past 12 months.

    Queries the SQLite database for a cached filing matching both the ticker
    and the fiscal year, where the filing_date is within the last 12 months.
    This is used to check whether a previous year's filing is still fresh
    enough to use for delta calculations (e.g., ΔWC).

    Args:
        ticker: Stock ticker symbol (e.g., "AAPL")
        year: Fiscal year to look up (e.g., 2024)

    Returns:
        Dictionary with fundamental data if a matching cached filing exists
        and was filed within the past 12 months, None otherwise.
    """
    conn = _get_db()
    try:
        query = """
            SELECT * FROM fundamentals
            WHERE ticker = ?
              AND fiscal_year_end = ?
              AND filing_date >= date('now', '-12 months')
            ORDER BY filing_date DESC
            LIMIT 1
        """
        row = conn.execute(query, [ticker, str(year)]).fetchone()

        if row:
            logger.info(
                "12-month/year cache HIT: %s FY%d (filing_date=%s)",
                ticker, year, row["filing_date"],
            )
            return dict(row)
        else:
            logger.info("12-month/year cache MISS: %s FY%d", ticker, year)
            return None
    finally:
        conn.close()


def get_cached_or_fresh_year(
    ticker: str, year: int
) -> "Fundamental | None":
    """Get cached 10-K for a specific year within the past 12 months, or fetch.

    First checks the 12-month cache for a filing matching both the ticker
    and fiscal year. If found, returns the cached Fundamental. If the cache
    misses, delegates to `FundamentalExtractor.from_year()` which always
    hits EDGAR.

    Returns None if no EDGAR data exists for the year (e.g., company didn't
    file a 10-K for that year).

    Args:
        ticker: Stock ticker symbol (e.g., "AAPL")
        year: Fiscal year to fetch (e.g., 2024)

    Returns:
        Fundamental object if found, None if no filing exists for the year.

    Raises:
        ImportError: If the edgar package is not installed.
        ValueError: If no 10-K filing found for the specified year.
    """
    # Fast path: 12-month/year cache hit
    cached = get_fundamental_1y_by_year(ticker, year)
    if cached is not None:
        logger.info(
            "get_cached_or_fresh_year: returning cached %s FY%d",
            ticker, year,
        )
        # Lazy import to avoid circular dependency
        from .extraction import FundamentalExtractor
        return FundamentalExtractor._fundamental_from_cache(cached)

    # Slow path: cache miss — fetch from EDGAR
    logger.info(
        "get_cached_or_fresh_year: cache miss for %s FY%d, fetching from EDGAR",
        ticker, year,
    )
    from .extraction import FundamentalExtractor
    return FundamentalExtractor.from_year(ticker, year)
