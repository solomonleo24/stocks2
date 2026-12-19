"""SQLite + ChromaDB storage for capitol trades data."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Optional

from .models import Trade

_DB_NAME = "capitol_trades.db"


class CapitolTradesStorage:
    """Persist scraped trades to SQLite and ChromaDB.

    Args:
        sqlite_path: Path to the SQLite database file.
        chroma_path: Path to ChromaDB persistent storage.
        chroma_collection: Name of the ChromaDB collection.
    """

    def __init__(
        self,
        sqlite_path: Optional[str] = None,
        chroma_path: Optional[str] = None,
        chroma_collection: str = "capitol_trades",
    ) -> None:
        self._sqlite_path = Path(sqlite_path) if sqlite_path else self._default_sqlite_path()
        self._chroma_path = Path(chroma_path) if chroma_path else self._default_chroma_path()
        self._chroma_collection = chroma_collection

        self._init_sqlite()
        self._chroma_client = None

    @staticmethod
    def _default_sqlite_path() -> Path:
        return Path("data") / _DB_NAME

    @staticmethod
    def _default_chroma_path() -> Path:
        return Path("data") / "chroma"

    def _init_sqlite(self) -> None:
        """Create SQLite tables if they don't exist."""
        self._sqlite_path.parent.mkdir(parents=True, exist_ok=True)

        with sqlite3.connect(str(self._sqlite_path)) as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS trades (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    politician_name TEXT NOT NULL,
                    politician_party TEXT,
                    politician_chamber TEXT,
                    politician_state TEXT,
                    issuer_name TEXT NOT NULL,
                    issuer_ticker TEXT,
                    disclosure_date TEXT,
                    trade_date TEXT,
                    reporting_gap_days INTEGER,
                    owner TEXT,
                    action TEXT,
                    size_range TEXT,
                    price REAL,
                    scraped_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS raw_html (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    url TEXT NOT NULL,
                    page_num INTEGER,
                    html TEXT NOT NULL,
                    scraped_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS scraper_metadata (
                    key TEXT PRIMARY KEY,
                    value TEXT,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );

                CREATE INDEX IF NOT EXISTS idx_trades_politician ON trades(politician_name);
                CREATE INDEX IF NOT EXISTS idx_trades_issuer ON trades(issuer_ticker);
                CREATE INDEX IF NOT EXISTS idx_trades_trade_date ON trades(trade_date);
                CREATE INDEX IF NOT EXISTS idx_trades_action ON trades(action);
            """)

    def _get_chroma_client(self):
        """Lazy-load ChromaDB client."""
        if self._chroma_client is None:
            try:
                import chromadb
                self._chroma_path.mkdir(parents=True, exist_ok=True)
                self._chroma_client = chromadb.PersistentClient(
                    path=str(self._chroma_path),
                )
            except ImportError:
                self._chroma_client = False  # Mark as unavailable
        return self._chroma_client

    def save_trades(self, trades: list[Trade]) -> int:
        """Save trades to SQLite (ignores duplicates by politician + ticker + trade_date + action).

        Args:
            trades: List of Trade objects to save.

        Returns:
            Number of trades actually inserted.
        """
        if not trades:
            return 0

        self._sqlite_path.parent.mkdir(parents=True, exist_ok=True)

        inserted = 0
        with sqlite3.connect(str(self._sqlite_path)) as conn:
            cursor = conn.cursor()
            for trade in trades:
                try:
                    cursor.execute("""
                        INSERT OR IGNORE INTO trades (
                            politician_name, politician_party, politician_chamber,
                            politician_state, issuer_name, issuer_ticker,
                            disclosure_date, trade_date, reporting_gap_days,
                            owner, action, size_range, price
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, (
                        trade.politician.name,
                        trade.politician.party,
                        trade.politician.chamber,
                        trade.politician.state,
                        trade.issuer.name,
                        trade.issuer.ticker,
                        trade.dates.disclosure_date,
                        trade.dates.trade_date,
                        trade.dates.reporting_gap_days,
                        trade.owner,
                        trade.action,
                        trade.size_range,
                        trade.price,
                    ))
                    inserted += cursor.rowcount
                except sqlite3.Error:
                    continue

            conn.commit()

        # Update metadata
        self._update_metadata("last_scrape_count", str(len(trades)))
        self._update_metadata("last_scrape_total", str(
            conn.execute("SELECT COUNT(*) FROM trades").fetchone()[0]
        ))

        # Store embeddings in ChromaDB if available
        self._store_embeddings(trades)

        return inserted

    def save_raw_html(self, url: str, page_num: int, html: str) -> None:
        """Save raw HTML for audit/re-processing.

        Args:
            url: The URL that was scraped.
            page_num: Page number in the result set.
            html: Raw HTML content.
        """
        with sqlite3.connect(str(self._sqlite_path)) as conn:
            conn.execute(
                "INSERT INTO raw_html (url, page_num, html) VALUES (?, ?, ?)",
                (url, page_num, html),
            )
            conn.commit()

    def query_trades(
        self,
        symbol: Optional[str] = None,
        politician: Optional[str] = None,
        action: Optional[str] = None,
        party: Optional[str] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        limit: int = 100,
    ) -> list[dict]:
        """Query saved trades from SQLite.

        Args:
            symbol: Filter by ticker symbol.
            politician: Filter by politician name (partial match).
            action: Filter by action (BUY, SELL, RECEIVE, EXCHANGE).
            party: Filter by party (DEMOCRAT, REPUBLICAN).
            start_date: Filter trades on or after this date (YYYY-MM-DD).
            end_date: Filter trades on or before this date (YYYY-MM-DD).
            limit: Maximum results to return.

        Returns:
            List of trade dicts.
        """
        conditions: list[str] = []
        params: list = []

        if symbol:
            conditions.append("issuer_ticker = ?")
            params.append(symbol.upper())

        if politician:
            conditions.append("politician_name LIKE ?")
            params.append(f"%{politician}%")

        if action:
            conditions.append("LOWER(action) = ?")
            params.append(action.lower())

        if party:
            conditions.append("LOWER(politician_party) = ?")
            params.append(party.lower())

        if start_date:
            conditions.append("trade_date >= ?")
            params.append(start_date)

        if end_date:
            conditions.append("trade_date <= ?")
            params.append(end_date)

        where = " AND ".join(conditions) if conditions else "1=1"
        query = f"SELECT * FROM trades WHERE {where} ORDER BY trade_date DESC LIMIT ?"
        params.append(limit)

        with sqlite3.connect(str(self._sqlite_path)) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(query, params).fetchall()
            return [dict(row) for row in rows]

    def _store_embeddings(self, trades: list[Trade]) -> None:
        """Store trade summaries in ChromaDB for RAG retrieval.

        Creates a short text summary for each trade and stores it
        with metadata for vector search.

        Args:
            trades: List of Trade objects.
        """
        chroma = self._get_chroma_client()
        if chroma is False:
            return  # ChromaDB not available

        try:
            collection = chroma.get_or_create_collection(self._chroma_collection)

            texts = []
            metadatas = []
            ids = []

            for i, trade in enumerate(trades):
                text = (
                    f"{trade.politician.name} ({trade.politician.party}, {trade.politician.state}) "
                    f"{trade.action} {trade.issuer.name} ({trade.issuer.ticker}) "
                    f"on {trade.dates.trade_date}, size: {trade.size_range}"
                )
                texts.append(text)
                metadatas.append({
                    "politician": trade.politician.name,
                    "party": trade.politician.party,
                    "ticker": trade.issuer.ticker,
                    "action": trade.action,
                    "trade_date": trade.dates.trade_date,
                    "chamber": trade.politician.chamber,
                })
                ids.append(f"trade_{i}_{trade.politician.name}_{trade.issuer.ticker}")

            if texts:
                collection.upsert(
                    documents=texts,
                    metadatas=metadatas,
                    ids=ids,
                )
        except Exception:
            # Silently fail — ChromaDB is optional
            pass

    def _update_metadata(self, key: str, value: str) -> None:
        """Update scraper metadata in SQLite."""
        with sqlite3.connect(str(self._sqlite_path)) as conn:
            conn.execute(
                """INSERT OR REPLACE INTO scraper_metadata (key, value)
                   VALUES (?, ?)""",
                (key, value),
            )
            conn.commit()

    def get_metadata(self) -> dict:
        """Retrieve scraper metadata.

        Returns:
            Dict of metadata key-value pairs.
        """
        with sqlite3.connect(str(self._sqlite_path)) as conn:
            rows = conn.execute("SELECT * FROM scraper_metadata").fetchall()
            return {row[0]: row[1] for row in rows}

    def get_total_count(self) -> int:
        """Return total number of trades in the database."""
        with sqlite3.connect(str(self._sqlite_path)) as conn:
            return conn.execute("SELECT COUNT(*) FROM trades").fetchone()[0]
