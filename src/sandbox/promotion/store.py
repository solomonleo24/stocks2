"""SQLite audit/ledger store: manifests, proposals, order ledger, events.

Ledger stores THREE ids per trade (Q5): our ref_id, broker approval_id,
final order id. Failures are logged here and the batch continues (Q7).
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any


class PromotionStore:
    """SQLite store under data/ (via ingestion-style direct writes only here)."""

    def __init__(self, path: str | Path = "data/promotion.db") -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path)
        self._conn.row_factory = sqlite3.Row
        self._init()

    def _init(self) -> None:
        self._conn.executescript("""
        CREATE TABLE IF NOT EXISTS manifests (
            hash TEXT PRIMARY KEY, payload TEXT NOT NULL, created TEXT);
        CREATE TABLE IF NOT EXISTS proposals (
            id INTEGER PRIMARY KEY AUTOINCREMENT, manifest_hash TEXT,
            tag TEXT, created TEXT, payload TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS ledger (
            ref_id TEXT PRIMARY KEY, manifest_hash TEXT, tag TEXT,
            approval_id TEXT, order_id TEXT, state TEXT,
            payload TEXT, updated TEXT);
        CREATE TABLE IF NOT EXISTS audit_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT,
            manifest_hash TEXT, tag TEXT, event TEXT, detail TEXT);
        """)
        self._conn.commit()

    def save_manifest(self, payload: dict[str, Any]) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO manifests(hash, payload, created) VALUES(?,?,?)",
            (payload["hash"], json.dumps(payload, default=str), payload.get("created", "")))
        self._conn.commit()

    def log_proposal(self, payload: dict[str, Any]) -> int:
        cur = self._conn.execute(
            "INSERT INTO proposals(manifest_hash, tag, created, payload) VALUES(?,?,?,?)",
            (payload.get("manifest_hash", ""), payload.get("tag", ""),
             payload.get("created", ""), json.dumps(payload, default=str)))
        self._conn.commit()
        return cur.lastrowid

    def record_ledger(self, ref_id: str, *, manifest_hash: str = "", tag: str = "",
                      approval_id: str | None = None, order_id: str | None = None,
                      state: str = "", payload: dict[str, Any] | None = None) -> None:
        self._conn.execute(
            """INSERT INTO ledger(ref_id, manifest_hash, tag, approval_id, order_id, state, payload, updated)
               VALUES(?,?,?,?,?,?,?,datetime('now'))
               ON CONFLICT(ref_id) DO UPDATE SET
                 approval_id=COALESCE(excluded.approval_id, ledger.approval_id),
                 order_id=COALESCE(excluded.order_id, ledger.order_id),
                 state=excluded.state, payload=excluded.payload, updated=datetime('now')""",
            (ref_id, manifest_hash, tag, approval_id, order_id, state,
             json.dumps(payload or {}, default=str)))
        self._conn.commit()

    def audit(self, event: str, *, manifest_hash: str = "", tag: str = "", detail: str = "") -> None:
        self._conn.execute(
            "INSERT INTO audit_events(ts, manifest_hash, tag, event, detail) VALUES(datetime('now'),?,?,?,?)",
            (manifest_hash, tag, event, detail))
        self._conn.commit()

    def ledger_row(self, ref_id: str) -> dict[str, Any] | None:
        row = self._conn.execute("SELECT * FROM ledger WHERE ref_id=?", (ref_id,)).fetchone()
        return dict(row) if row else None

    def close(self) -> None:
        self._conn.close()
