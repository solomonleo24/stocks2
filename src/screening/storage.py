"""SQLite storage for the screened universe — the trade desk intake contract.

Writes ranked screen results into the ``screened_universe`` table defined by
``trade_desk_agent_plan.md`` (unit op #1): ``(ticker, screened_at, source,
score, reason)``. The primary key is ``(ticker, screened_at)`` so daily reruns
upsert the current day's batch while recent history is retained.
"""

from __future__ import annotations

import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from .models import ScreenResult

logger = logging.getLogger(__name__)

DB_NAME = "stocks.db"


def _default_sqlite_path() -> Path:
    return Path("data") / DB_NAME


class ScreenedUniverseStorage:
    """Persist screened candidates for trade desk consumption.

    Args:
        sqlite_path: Path to the SQLite database file. Defaults to data/stocks.db.
    """

    def __init__(self, sqlite_path: Optional[str] = None) -> None:
        self._sqlite_path = Path(sqlite_path) if sqlite_path else _default_sqlite_path()
        self._init_sqlite()

    def _init_sqlite(self) -> None:
        """Create the screened_universe table if it doesn't exist."""
        self._sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(str(self._sqlite_path)) as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS screened_universe (
                    ticker TEXT NOT NULL,
                    screened_at TEXT NOT NULL,
                    source TEXT NOT NULL,
                    score REAL,
                    reason TEXT,
                    PRIMARY KEY (ticker, screened_at)
                );

                CREATE INDEX IF NOT EXISTS idx_screened_universe_date
                    ON screened_universe(screened_at);
            """)

    def write_batch(
        self,
        results: list[ScreenResult],
        source: str,
        screened_at: Optional[str] = None,
    ) -> int:
        """Upsert a batch of screen results for one screening date.

        Args:
            results: ScreenResults to write (typically top-N passers).
            source: Origin label, e.g. "screening:drawdown_3m".
            screened_at: Batch date (YYYY-MM-DD). Defaults to today (UTC).

        Returns:
            Number of rows written.
        """
        if not results:
            return 0

        batch_date = screened_at or datetime.now(timezone.utc).date().isoformat()
        with sqlite3.connect(str(self._sqlite_path)) as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO screened_universe
                    (ticker, screened_at, source, score, reason)
                VALUES (?, ?, ?, ?, ?)
                """,
                [
                    (r.ticker, batch_date, source, float(r.rank_key), r.reason)
                    for r in results
                ],
            )
            conn.commit()
        logger.info("Wrote %d rows to screened_universe (%s, %s)", len(results), source, batch_date)
        return len(results)

    def get_latest(self, source: Optional[str] = None) -> list[dict]:
        """Return rows from the most recent screening batch.

        Args:
            source: Optional source filter (e.g. "screening:drawdown_3m").

        Returns:
            List of row dicts, ordered by score descending.
        """
        query = """
            SELECT ticker, screened_at, source, score, reason
            FROM screened_universe
            WHERE screened_at = (
                SELECT MAX(screened_at) FROM screened_universe
                WHERE source = COALESCE(?, source)
            )
            ORDER BY score DESC
        """

        with sqlite3.connect(str(self._sqlite_path)) as conn:
            conn.row_factory = sqlite3.Row
            return [dict(row) for row in conn.execute(query, (source,)).fetchall()]

    def get_total_count(self) -> int:
        """Return total number of rows in screened_universe."""
        with sqlite3.connect(str(self._sqlite_path)) as conn:
            return conn.execute("SELECT COUNT(*) FROM screened_universe").fetchone()[0]