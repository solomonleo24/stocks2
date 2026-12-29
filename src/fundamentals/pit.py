"""Point-in-time (PIT) fundamentals lookup for backtesting.

Answers "what did the market know about this ticker on date D?" from the
local ``fundamentals`` cache only — never EDGAR. Rows are keyed by
``filing_date`` (what the market could observe), so a PIT query returns the
latest cached filing with ``filing_date <= as_of``.

Lazy history backfill lives here too (:func:`ensure_history`): when the
cache holds fewer than :data:`MIN_FILINGS_FOR_HISTORY` filings for a
ticker, the full 10-K history is fetched from EDGAR once so future PIT
queries have multiple fiscal years to choose from.
"""

from __future__ import annotations

import logging
import sqlite3
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

DB_NAME = "stocks.db"

# Below this many cached filings, the ticker is treated as history-incomplete
# and ``ensure_history`` triggers a lazy EDGAR backfill (once).
MIN_FILINGS_FOR_HISTORY = 3

# Metrics surfaced by the PIT query — the point-in-time-safe subset
# (DCF fair value and earnings power are NOT PIT and stay advisory).
PIT_METRIC_FIELDS = (
    "gross_margin",
    "operating_margin",
    "net_margin",
    "fcf_margin",
    "fcf_conversion",
    "debt_to_equity",
    "debt_to_assets",
    "current_ratio",
    "revenue",
    "net_income",
    "free_cash_flow",
    "total_debt",
    "eps_diluted",
)


def _default_sqlite_path() -> Path:
    return Path("data") / DB_NAME


def _normalize_date(value: str) -> str:
    """Normalize a date string to YYYY-MM-DD.

    Accepts ``date``/``datetime`` objects or strings (YYYY-MM-DD, possibly
    with a time suffix). Unparseable values return an empty string.

    Args:
        value: Date input.

    Returns:
        YYYY-MM-DD string, or "" when the value carries no date.
    """
    if value is None:
        return ""
    if isinstance(value, (date, datetime)):
        return value.date().isoformat() if isinstance(value, datetime) else value.isoformat()
    text = str(value).strip()
    if not text:
        return ""
    # Trim time components like "2024-09-28T00:00:00" or "2024-09-28 00:00:00".
    for sep in ("T", " "):
        if sep in text:
            text = text.split(sep, 1)[0]
    return text


def get_fundamental_as_of(
    ticker: str,
    as_of: str,
    db_path: Optional[str] = None,
) -> Optional[dict]:
    """Return the latest cached filing the market could have known on ``as_of``.

    Pure SQL — no EDGAR calls. Rows with empty or future filing dates are
    excluded so the answer never contains lookahead.

    Args:
        ticker: Stock ticker symbol.
        as_of: Point-in-time date (YYYY-MM-DD).
        db_path: SQLite database path. Defaults to data/stocks.db.

    Returns:
        Dict of PIT metrics plus period info (ticker, fiscal_year_end,
        filing_date, period_end_date), or None when no cached filing was
        filed on or before ``as_of``.
    """
    cutoff = _normalize_date(as_of)
    if not cutoff:
        raise ValueError(f"as_of is not a usable date: {as_of!r}")
    try:
        date.fromisoformat(cutoff)
    except ValueError as e:
        raise ValueError(f"as_of is not a usable date: {as_of!r}") from e

    path = Path(db_path) if db_path else _default_sqlite_path()
    if not path.exists():
        return None

    columns = ", ".join(["ticker", "fiscal_year_end", "filing_date",
                         "period_end_date", *PIT_METRIC_FIELDS])
    query = f"""
        SELECT {columns}
        FROM fundamentals
        WHERE ticker = ?
          AND filing_date IS NOT NULL AND filing_date != ''
          AND filing_date <= ?
        ORDER BY filing_date DESC
        LIMIT 1
    """
    with sqlite3.connect(str(path)) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(query, (ticker.upper(), cutoff)).fetchone()
        return dict(row) if row else None


# Columns surfaced by get_filings_as_of when quarterly rows are included.
# Annual rows fill the shared subset; quarter-only columns (ytd/q basis,
# text) stay None on annual rows. TTM feature code should UNION both tables
# via this function rather than reading ``fundamentals`` alone.
PIT_UNION_COLUMNS = (
    "ticker", "form", "filing_date", "period_end_date", "revenue",
    "net_income", "operating_income", "free_cash_flow", "eps_diluted",
    "total_assets", "cash_and_equivalents", "stockholders_equity",
    "fiscal_year", "quarter_label",
)


def get_filings_as_of(
    ticker: str,
    as_of: str,
    limit: int = 2,
    include_quarterly: bool = True,
    db_path: Optional[str] = None,
) -> list[dict]:
    """Return the latest filings (annual + optional quarterly) known at ``as_of``.

    Point-in-time-safe superset of :func:`get_fundamental_as_of`: unions the
    annual ``fundamentals`` table with ``quarterly_fundamentals`` (10-Qs),
    keyed by filing_date, so consecutive results give BOTH-basis history for
    TTM multiples — e.g. four most-recent single-quarter revenue rows sum to a
    true TTM figure, and diffing YTD columns recovers standalone quarters when
    a filing skips one. Rows filed after ``as_of`` never appear.

    Args:
        ticker: Stock ticker symbol.
        as_of: Point-in-time date (YYYY-MM-DD).
        limit: Max filings to return (newest first).
        include_quarterly: When False, only 10-K rows are returned (legacy
            behavior identical to get_fundamental_as_of's source table).
        db_path: SQLite path. Defaults to data/stocks.db.

    Returns:
        List of dicts ordered by filing_date DESC. Annual rows carry annual
        values; quarterly rows carry single-quarter values in the same keys
        (plus *_ytd / text fields via direct query_quarterly if needed).
    """
    cutoff = _normalize_date(as_of)
    if not cutoff:
        raise ValueError(f"as_of is not a usable date: {as_of!r}")
    try:
        date.fromisoformat(cutoff)
    except ValueError as e:
        raise ValueError(f"as_of is not a usable date: {as_of!r}") from e

    path = Path(db_path) if db_path else _default_sqlite_path()
    if not path.exists():
        return []

    # Annual rows have no fiscal_year/quarter_label columns in their native
    # sense; expose them as NULL so both halves share one column contract.
    annual_sql = """
        SELECT ticker, '10-K' AS form, filing_date, period_end_date, revenue,
               net_income, operating_income, free_cash_flow, eps_diluted,
               total_assets, cash_and_equivalents, stockholders_equity,
               CAST(NULL AS TEXT) AS fiscal_year, CAST(NULL AS TEXT) AS quarter_label
        FROM fundamentals
        WHERE ticker = ? AND filing_date IS NOT NULL AND filing_date != ''
          AND filing_date <= ?
    """
    with sqlite3.connect(str(path)) as conn:
        conn.row_factory = sqlite3.Row
        rows = [dict(r) for r in conn.execute(annual_sql, (ticker.upper(), cutoff))]
        if include_quarterly:
            q_cols = ", ".join(
                c if c != "form" else "COALESCE(form, '10-Q') AS form" for c in PIT_UNION_COLUMNS
            )
            quarterly_sql = f"""
                SELECT {q_cols}
                FROM quarterly_fundamentals
                WHERE ticker = ? AND filing_date IS NOT NULL AND filing_date != ''
                  AND filing_date <= ?
            """
            try:
                rows.extend(dict(r) for r in conn.execute(quarterly_sql, (ticker.upper(), cutoff)))
            except sqlite3.OperationalError:
                # Table not created yet (older DB without migration run).
                pass

    rows.sort(key=lambda r: (r.get("filing_date") or "", r.get("period_end_date") or ""), reverse=True)
    return rows[:limit]


def count_cached_filings(ticker: str, db_path: Optional[str] = None) -> int:
    """Count cached fundamental rows for a ticker.

    Args:
        ticker: Stock ticker symbol.
        db_path: SQLite database path. Defaults to data/stocks.db.

    Returns:
        Number of rows, or 0 when the database/file does not exist.
    """
    path = Path(db_path) if db_path else _default_sqlite_path()
    if not path.exists():
        return 0
    with sqlite3.connect(str(path)) as conn:
        row = conn.execute(
            "SELECT COUNT(*) FROM fundamentals WHERE ticker = ?",
            (ticker.upper(),),
        ).fetchone()
        return int(row[0]) if row else 0


def ensure_history(
    ticker: str,
    years: int = 10,
    db_path: Optional[str] = None,
) -> int:
    """Lazily backfill EDGAR 10-K history when the cache is thin.

    When the ticker has fewer than :data:`MIN_FILINGS_FOR_HISTORY` cached
    filings, fetches the last ``years`` fiscal years of 10-Ks via
    :meth:`src.fundamentals.cli_backfill.backfill_ticker` and stores each
    fiscal year as its own row. Network failures are logged and swallowed —
    backfill is best-effort and must never break the backtest day loop.

    Args:
        ticker: Stock ticker symbol.
        years: How many fiscal years of history to fetch.
        db_path: SQLite database path. Defaults to data/stocks.db.

    Returns:
        Number of filings inserted/updated by this call (0 when the cache
        was already complete, or the backfill failed).
    """
    if count_cached_filings(ticker, db_path) >= MIN_FILINGS_FOR_HISTORY:
        return 0

    latest_year = datetime.now(timezone.utc).year
    logger.info(
        "PIT history thin for %s — backfilling %d years of 10-Ks",
        ticker, years,
    )
    try:
        from src.fundamentals.cli_backfill import backfill_ticker

        return backfill_ticker(ticker, start_year=latest_year - years,
                               end_year=latest_year, db_path=db_path)
    except ImportError as e:
        logger.warning("edgartools unavailable — PIT backfill skipped for %s: %s", ticker, e)
        return 0
    except Exception as e:  # noqa: BLE001 — network failures vary
        logger.warning("PIT backfill failed for %s: %s", ticker, e)
        return 0