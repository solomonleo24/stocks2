"""Pre-Gate watchlist storage — the deduplicated multi-track tracking list.

Owns two tables in ``data/stocks.db``:

- ``pre_gate_watchlist`` — one row per ticker, accumulating ``tracks``
  across runs (a ticker seen by two different tracks gets
  ``track_count >= 2`` and ``escalate = 1``).
- ``pre_gate_runs`` — per-track cadence bookkeeping for ``--auto`` mode.

Merge semantics: union on ticker; new tracks append to the existing
``tracks`` set; ``first_seen`` is preserved; triage metric fields merge
with newest non-null values winning.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from .models import ScreenResult

logger = logging.getLogger(__name__)

DB_NAME = "stocks.db"

# Triage fields carried as first-class columns on the watchlist row.
_TRIAGE_COLUMNS = (
    "price",
    "pct_off_5y_high",
    "adv_dollar_vol",
    "si_pct",
    "insider_buy_usd_60d",
    "market_cap",
)


def _default_sqlite_path() -> Path:
    return Path("data") / DB_NAME


class PreGateStorage:
    """Persist and merge Pre-Gate screener results.

    Args:
        sqlite_path: Database file path. Defaults to data/stocks.db.
    """

    def __init__(self, sqlite_path: Optional[str] = None) -> None:
        """Initialize storage, creating tables if needed."""
        self._sqlite_path = Path(sqlite_path) if sqlite_path else _default_sqlite_path()
        self._init_sqlite()

    def _init_sqlite(self) -> None:
        """Create the watchlist and run-log tables if they don't exist."""
        self._sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(str(self._sqlite_path)) as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS pre_gate_watchlist (
                    ticker              TEXT PRIMARY KEY,
                    first_seen          TEXT NOT NULL,
                    last_seen           TEXT NOT NULL,
                    tracks              TEXT NOT NULL,
                    track_count         INTEGER NOT NULL,
                    escalate            INTEGER NOT NULL DEFAULT 0,
                    price               REAL,
                    pct_off_5y_high     REAL,
                    adv_dollar_vol      REAL,
                    si_pct              REAL,
                    insider_buy_usd_60d REAL,
                    market_cap          REAL,
                    metrics_json        TEXT
                );

                CREATE TABLE IF NOT EXISTS pre_gate_runs (
                    track    TEXT NOT NULL,
                    ran_at   TEXT NOT NULL,
                    n_passed INTEGER,
                    PRIMARY KEY (track, ran_at)
                );
            """)

    # ------------------------------------------------------------------
    # Watchlist merge
    # ------------------------------------------------------------------

    def merge_results(
        self,
        batches: dict[str, list[ScreenResult]],
        run_date: Optional[str] = None,
    ) -> int:
        """Merge per-track passing results into the watchlist.

        Args:
            batches: Mapping of track (screener) name to that track's
                ScreenResults. Only ``passed`` results are merged.
            run_date: Batch date (YYYY-MM-DD). Defaults to today (UTC).

        Returns:
            Number of tickers touched by this merge.
        """
        day = run_date or datetime.now(timezone.utc).date().isoformat()
        touched: dict[str, tuple[set[str], dict, dict]] = {}  # ticker -> (new_tracks, metrics, source)

        for track, results in batches.items():
            for result in results:
                if not result.passed:
                    continue
                new_tracks, metrics, _ = touched.get(
                    result.ticker, (set(), {}, result)
                )
                new_tracks.add(track)
                # Newest track's metrics win per field; None values never
                # overwrite existing data.
                for key, value in result.metrics.items():
                    if value is not None:
                        metrics[key] = value
                touched[result.ticker] = (new_tracks, metrics, result)

        with sqlite3.connect(str(self._sqlite_path)) as conn:
            for ticker, (new_tracks, metrics, result) in touched.items():
                row = conn.execute(
                    "SELECT first_seen, last_seen, tracks, metrics_json "
                    "FROM pre_gate_watchlist WHERE ticker = ?",
                    (ticker,),
                ).fetchone()
                if row is None:
                    first_seen, last_seen, tracks_json, prev_metrics_json = day, day, "[]", "{}"
                else:
                    first_seen, last_seen, tracks_json, prev_metrics_json = row
                    last_seen = max(last_seen, day)
                tracks = sorted(set(json.loads(tracks_json)) | new_tracks)
                merged_metrics = json.loads(prev_metrics_json or "{}")
                merged_metrics.update(metrics)
                escalate = 1 if len(tracks) >= 2 else 0
                columns = {
                    name: _as_float(merged_metrics.get(name))
                    for name in _TRIAGE_COLUMNS
                }
                conn.execute(
                    """
                    INSERT INTO pre_gate_watchlist
                        (ticker, first_seen, last_seen, tracks, track_count,
                         escalate, price, pct_off_5y_high, adv_dollar_vol,
                         si_pct, insider_buy_usd_60d, market_cap, metrics_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(ticker) DO UPDATE SET
                        last_seen = excluded.last_seen,
                        tracks = excluded.tracks,
                        track_count = excluded.track_count,
                        escalate = excluded.escalate,
                        price = COALESCE(excluded.price, pre_gate_watchlist.price),
                        pct_off_5y_high = COALESCE(excluded.pct_off_5y_high,
                                                  pre_gate_watchlist.pct_off_5y_high),
                        adv_dollar_vol = COALESCE(excluded.adv_dollar_vol,
                                                  pre_gate_watchlist.adv_dollar_vol),
                        si_pct = COALESCE(excluded.si_pct, pre_gate_watchlist.si_pct),
                        insider_buy_usd_60d = COALESCE(excluded.insider_buy_usd_60d,
                                                       pre_gate_watchlist.insider_buy_usd_60d),
                        market_cap = COALESCE(excluded.market_cap,
                                              pre_gate_watchlist.market_cap),
                        metrics_json = excluded.metrics_json
                    """,
                    (
                        ticker,
                        first_seen,
                        last_seen,
                        json.dumps(tracks),
                        len(tracks),
                        escalate,
                        columns["price"],
                        columns["pct_off_5y_high"],
                        columns["adv_dollar_vol"],
                        columns["si_pct"],
                        columns["insider_buy_usd_60d"],
                        columns["market_cap"],
                        json.dumps(merged_metrics),
                    ),
                )
        logger.info(
            "Pre-Gate watchlist merge: %d tickers touched (%s)", len(touched), day
        )
        return len(touched)

    def record_run(self, track: str, n_passed: int, run_date: Optional[str] = None) -> None:
        """Record that a track ran (cadence bookkeeping for --auto).

        Args:
            track: Track (screener) name.
            n_passed: Number of passing results in the batch.
            run_date: Batch date (YYYY-MM-DD). Defaults to today (UTC).
        """
        day = run_date or datetime.now(timezone.utc).date().isoformat()
        with sqlite3.connect(str(self._sqlite_path)) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO pre_gate_runs (track, ran_at, n_passed) "
                "VALUES (?, ?, ?)",
                (track, day, n_passed),
            )
            conn.commit()

    def last_run(self, track: str) -> Optional[str]:
        """Return the most recent run date for a track, or None if never run.

        Args:
            track: Track (screener) name.

        Returns:
            YYYY-MM-DD string or None.
        """
        with sqlite3.connect(str(self._sqlite_path)) as conn:
            row = conn.execute(
                "SELECT MAX(ran_at) FROM pre_gate_runs WHERE track = ?", (track,)
            ).fetchone()
        return row[0] if row else None

    def get_watchlist(
        self, tickers: Optional[list[str]] = None, limit: Optional[int] = None
    ) -> list[dict]:
        """Return watchlist rows, highest priority first.

        Args:
            tickers: Restrict to these tickers (e.g. today's touched set).
            limit: Max rows to return.

        Returns:
            List of row dicts (``tracks`` and ``metrics`` parsed), ordered
            by track_count desc, then last_seen desc, then ticker.
        """
        query = "SELECT * FROM pre_gate_watchlist"
        params: list = []
        if tickers:
            placeholders = ",".join("?" for _ in tickers)
            query += f" WHERE ticker IN ({placeholders})"
            params.extend(t.upper() for t in tickers)
        query += " ORDER BY track_count DESC, last_seen DESC, ticker"
        if limit:
            query += f" LIMIT {int(limit)}"
        with sqlite3.connect(str(self._sqlite_path)) as conn:
            conn.row_factory = sqlite3.Row
            rows = [dict(r) for r in conn.execute(query, params).fetchall()]
        for row in rows:
            row["tracks"] = json.loads(row.get("tracks") or "[]")
            try:
                row["metrics"] = json.loads(row.get("metrics_json") or "{}")
            except (TypeError, ValueError):
                row["metrics"] = {}
        return rows


def _as_float(value: object) -> Optional[float]:
    """Coerce a metric value to float for a REAL column, or None."""
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None