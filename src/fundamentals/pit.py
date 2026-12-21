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