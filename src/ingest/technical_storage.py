"""SQLite storage for raw OHLCV technical data.

Handles table creation, batch inserting OHLCV rows, querying by ticker
and date range, and tracking ingestion metadata.

Unlike the fundamentals storage (which stores denormalized summary numbers),
this stores one row per trading day per ticker — the raw time series data
that the Technical dataclass uses to compute indicators on demand.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Optional

DB_NAME = "stocks.db"


class TechnicalStorage:
    """Persist raw OHLCV data to SQLite.

    Args:
        sqlite_path: Path to the SQLite database file. Defaults to data/stocks.db.
    """

    def __init__(self, sqlite_path: Optional[str] = None) -> None:
        self._sqlite_path = Path(sqlite_path) if sqlite_path else self._default_sqlite_path()
        self._init_sqlite()

    @staticmethod
    def _default_sqlite_path() -> Path:
        return Path("data") / DB_NAME

    def _init_sqlite(self) -> None:
        """Create tables if they don't exist."""
        self._sqlite_path.parent.mkdir(parents=True, exist_ok=True)

        with sqlite3.connect(str(self._sqlite_path)) as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS technical_data (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ticker TEXT NOT NULL,
                    date DATE NOT NULL,
                    open REAL,
                    high REAL,
                    low REAL,
                    close REAL,
                    volume INTEGER,
                    metadata_json TEXT,
                    UNIQUE(ticker, date)
                );

                CREATE INDEX IF NOT EXISTS idx_technical_data_ticker ON technical_data(ticker);
                CREATE INDEX IF NOT EXISTS idx_technical_data_date ON technical_data(date);

                CREATE TABLE IF NOT EXISTS technical_metadata (
                    key TEXT PRIMARY KEY,
                    value TEXT,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)

    def get_latest_date(self, ticker: str) -> Optional[str]:
        """Return the latest date for a ticker.

        Args:
            ticker: Stock ticker symbol.

        Returns:
            Date string (YYYY-MM-DD) or None if no data exists.
        """
        with sqlite3.connect(str(self._sqlite_path)) as conn:
            row = conn.execute(
                "SELECT date FROM technical_data WHERE ticker = ? ORDER BY date DESC LIMIT 1",
                (ticker.upper(),),
            ).fetchone()
            return row[0] if row else None

    def get_row_count(self, ticker: str) -> int:
        """Return total number of rows for a ticker.

        Args:
            ticker: Stock ticker symbol.

        Returns:
            Number of rows.
        """
        with sqlite3.connect(str(self._sqlite_path)) as conn:
            row = conn.execute(
                "SELECT COUNT(*) FROM technical_data WHERE ticker = ?",
                (ticker.upper(),),
            ).fetchone()
            return row[0] if row else 0

    def upsert_ohlcv(
        self,
        ticker: str,
        rows: list[tuple[str, float, float, float, float, int]],
        metadata_json: str,
    ) -> int:
        """Insert OHLCV rows for a ticker.

        Uses INSERT OR IGNORE to make it idempotent — duplicate (ticker, date)
        pairs are silently skipped.

        Args:
            ticker: Stock ticker symbol.
            rows: List of (date, open, high, low, close, volume) tuples.
            metadata_json: JSON string with company metadata (stored on each row).

        Returns:
            Number of rows actually inserted.
        """
        if not rows:
            return 0

        self._sqlite_path.parent.mkdir(parents=True, exist_ok=True)

        with sqlite3.connect(str(self._sqlite_path)) as conn:
            cursor = conn.executemany("""
                INSERT OR IGNORE INTO technical_data (ticker, date, open, high, low, close, volume, metadata_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, [
                (ticker.upper(), date, open_, high, low, close, volume, metadata_json)
                for date, open_, high, low, close, volume in rows
            ])
            conn.commit()
            return cursor.rowcount

    def query_range(
        self,
        ticker: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> list[dict]:
        """Query OHLCV data within a date range.

        Args:
            ticker: Stock ticker symbol.
            start_date: Filter on or after this date (YYYY-MM-DD).
            end_date: Filter on or before this date (YYYY-MM-DD).

        Returns:
            List of dicts with all columns, ordered by date ascending.
        """
        conditions: list[str] = ["ticker = ?"]
        params: list = [ticker.upper()]

        if start_date:
            conditions.append("date >= ?")
            params.append(start_date)

        if end_date:
            conditions.append("date <= ?")
            params.append(end_date)

        where = " AND ".join(conditions)
        query = f"SELECT * FROM technical_data WHERE {where} ORDER BY date ASC"

        with sqlite3.connect(str(self._sqlite_path)) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(query, params).fetchall()
            result = []
            for row in rows:
                d = dict(row)
                # Parse metadata_json back to dict
                if d.get("metadata_json"):
                    d["metadata"] = json.loads(d.pop("metadata_json"))
                else:
                    d.pop("metadata_json", None)
                result.append(d)
            return result

    def update_metadata(self, key: str, value: str) -> None:
        """Update ingestion metadata.

        Args:
            key: Metadata key.
            value: Metadata value.
        """
        with sqlite3.connect(str(self._sqlite_path)) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO technical_metadata (key, value) VALUES (?, ?)",
                (key, value),
            )
            conn.commit()

    def get_metadata(self) -> dict:
        """Retrieve ingestion metadata.

        Returns:
            Dict of metadata key-value pairs.
        """
        with sqlite3.connect(str(self._sqlite_path)) as conn:
            rows = conn.execute("SELECT * FROM technical_metadata").fetchall()
            return {row[0]: row[1] for row in rows}

    def get_total_count(self) -> int:
        """Return total number of technical_data records in the database."""
        with sqlite3.connect(str(self._sqlite_path)) as conn:
            return conn.execute("SELECT COUNT(*) FROM technical_data").fetchone()[0]
