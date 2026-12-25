"""In-memory-first state store for the turtle-revol MCP server (D11).

One ``TickerState`` per ticker lives in the server's memory, lazily
loaded from ``data/turtle_rev/state/<TICKER>.json`` on first touch.
Tool calls mutate in-memory objects and mark the ticker dirty — no
per-call disk I/O. Disk persistence happens at flush points only:

- FastMCP lifespan shutdown + SIGTERM/SIGINT handlers (server close),
- the explicit ``turtle_flush`` tool,
- automatically after ``propose`` / ``record_decision`` (D13 audit net).

Writes are atomic (serialize to ``<T>.json.tmp`` then ``os.replace``)
and only dirty tickers are written. Single-writer assumption: one
active session per project — concurrent server processes would
last-writer-wins clobber at flush (documented, not locked).

Advisory only — never places orders (AGENTS.md).
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src.strategy.turtle_rev.models import (
    SCHEMA_VERSION,
    Position,
    SignalCandidate,
    TurtleConfig,
)

#: Event log cap (etf-regime convention).
MAX_EVENTS = 1_000
#: Run history cap (etf-regime convention).
MAX_RUNS = 60

_BAR_COLUMNS_5M = ("open", "high", "low", "close", "volume", "interpolated")
_BAR_COLUMNS_DAY = ("open", "high", "low", "close", "volume")

#: Default slot occupancy (all sleeves free).
DEFAULT_SLOTS = {
    "breakout": False,
    "underlying_breakout": False,
    "put_breakout": False,
    "hedge": False,
}

#: Config keys removed by the v1 → v2 migration (burst sleeve removal).
_V1_STRIP_CONFIG_KEYS = (
    "burst_budget",
    "burst_cooldown",
    "range_dte",
    "range_delta",
)


class StateSchemaError(Exception):
    """Raised when a state file's ``schema_version`` is unknown.

    Never silently discards state — the caller must migrate or refuse.
    """


def jsonable(obj):
    """Recursively convert numpy/pandas scalars to JSON-safe Python types.

    NaN/NaT become ``None`` (JSON has no NaN). Used for state dumps and
    MCP tool return values.

    Args:
        obj: Any nested object.

    Returns:
        JSON-safe copy.
    """
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return None if math.isnan(obj) else float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, pd.Timestamp):
        return None if pd.isna(obj) else obj.isoformat()
    if obj is pd.NaT:
        return None
    if isinstance(obj, float) and math.isnan(obj):
        return None
    return obj


def _utcnow_iso() -> str:
    """Current UTC time as an ISO-8601 string."""
    return datetime.now(UTC).isoformat(timespec="seconds")


def _empty_bars(interval: str) -> pd.DataFrame:
    """Empty bar frame with the right columns for ``interval``."""
    cols = list(_BAR_COLUMNS_5M if interval == "five_minute" else _BAR_COLUMNS_DAY)
    return pd.DataFrame({c: pd.Series(dtype=float) for c in cols})


def bars_to_records(df: pd.DataFrame) -> list[dict]:
    """Serialize a bar DataFrame (UTC ``begins_at`` index) to records.

    Args:
        df: Bar frame (may be empty).

    Returns:
        List of ``{"begins_at": iso, ...}`` dicts (JSON-safe).
    """
    if df.empty:
        return []
    out = df.reset_index(names="begins_at")
    out["begins_at"] = out["begins_at"].map(
        lambda ts: ts.tz_convert("UTC").isoformat().replace("+00:00", "Z")
        if ts.tz is not None
        else ts.tz_localize("UTC").isoformat().replace("+00:00", "Z")
    )
    return jsonable(out.to_dict("records"))


def records_to_bars(records: list[dict], interval: str) -> pd.DataFrame:
    """Deserialize bar records to a DataFrame with a UTC DatetimeIndex.

    Args:
        records: ``{"begins_at": iso, ...}`` dicts (may be empty).
        interval: ``"five_minute"`` or ``"daily"``.

    Returns:
        Bar frame sorted by ``begins_at`` (oldest first).

    Raises:
        ValueError: On a row missing required fields.
    """
    cols = list(_BAR_COLUMNS_5M if interval == "five_minute" else _BAR_COLUMNS_DAY)
    if not records:
        return _empty_bars(interval)
    df = pd.DataFrame(records)
    missing = [c for c in cols if c not in df.columns and c != "interpolated"]
    if missing or "begins_at" not in df.columns:
        raise ValueError(f"bar records missing fields: {missing + (['begins_at'] if 'begins_at' not in df.columns else [])}")
    ts = pd.DatetimeIndex(pd.to_datetime(df["begins_at"], utc=True))
    df = df.drop(columns="begins_at")
    df.index = ts  # positional assignment — stays aligned with df rows
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = df[col].astype(float)
    if interval == "five_minute":
        if "interpolated" not in df.columns:
            df["interpolated"] = False
        df["interpolated"] = df["interpolated"].astype(bool)
    df = df[cols].sort_index()
    df.index.name = "begins_at"
    return df


@dataclass
class TickerState:
    """Full in-memory state for one ticker (serialization of the state JSON).

    Attributes:
        ticker: Ticker symbol (normalized upper-case).
        schema_version: State-file schema version (must match
            :data:`SCHEMA_VERSION`).
        updated_at: Last mutation timestamp (ISO UTC).
        config: Tuned knobs (D8).
        market: Last run's spot/session snapshot.
        oscillator: Last run's oscillator read.
        regime: Last run's ADX regime read.
        slots: Slot occupancy per sleeve.
        open_positions: All positions ever proposed (status field tracks
            proposed/open/rejected/closed — audit trail).
        events: Append-only event log (capped at :data:`MAX_EVENTS`).
        runs: Append-only run snapshots (capped at :data:`MAX_RUNS`).
        signal_candidates: Latest run's candidates (replaced each run).
        daily: Daily bars (UTC date index).
        five_minute: 5m bars (UTC index).
    """

    ticker: str
    schema_version: int = SCHEMA_VERSION
    updated_at: str = field(default_factory=_utcnow_iso)
    config: TurtleConfig = field(default_factory=TurtleConfig)
    market: dict = field(default_factory=dict)
    oscillator: dict = field(default_factory=dict)
    regime: dict = field(default_factory=dict)
    slots: dict = field(default_factory=lambda: dict(DEFAULT_SLOTS))
    open_positions: list[Position] = field(default_factory=list)
    events: list[dict] = field(default_factory=list)
    runs: list[dict] = field(default_factory=list)
    signal_candidates: list[SignalCandidate] = field(default_factory=list)
    daily: pd.DataFrame = field(default_factory=lambda: _empty_bars("daily"))
    five_minute: pd.DataFrame = field(default_factory=lambda: _empty_bars("five_minute"))


class StateStore:
    """Lazy-load, dirty-track, atomic-flush store for ticker states (D11).

    Args:
        state_dir: Directory for ``<TICKER>.json`` state files (created
            on first flush).
    """

    def __init__(self, state_dir: Path | str) -> None:
        self.state_dir = Path(state_dir)
        self._states: dict[str, TickerState] = {}
        self._dirty: set[str] = set()
        #: State-file mtime (epoch seconds) at last load/flush per ticker —
        #: basis for :meth:`refresh_if_stale` (turtle_watch plan W2).
        self._seen_mtime: dict[str, float] = {}

    # --- Access ------------------------------------------------------------

    @staticmethod
    def normalize_ticker(ticker: str) -> str:
        """Normalize a ticker symbol (strip + upper)."""
        t = str(ticker).strip().upper()
        if not t:
            raise ValueError("ticker must be a non-empty string")
        return t

    def _path(self, ticker: str) -> Path:
        """State file path for a ticker."""
        return self.state_dir / f"{ticker}.json"

    def has(self, ticker: str) -> bool:
        """Whether a state file exists on disk for ``ticker``."""
        return self._path(self.normalize_ticker(ticker)).exists()

    def get(self, ticker: str) -> TickerState:
        """Lazily load (or create) the state for ``ticker``.

        First touch parses the state file; a missing file yields a fresh
        state. Loaded states are cached in memory until process exit.

        Args:
            ticker: Ticker symbol.

        Returns:
            The in-memory :class:`TickerState`.

        Raises:
            StateSchemaError: On an unknown ``schema_version``.
        """
        t = self.normalize_ticker(ticker)
        if t not in self._states:
            self._states[t] = self._load(t)
            self._seen_mtime[t] = self._file_mtime(self._path(t))
        return self._states[t]

    def _file_mtime(self, path: Path) -> float:
        """Mtime (epoch seconds) of ``path``, or 0.0 when absent."""
        try:
            return path.stat().st_mtime
        except OSError:
            return 0.0

    def reload(self, ticker: str) -> TickerState:
        """Drop the cached state for ``ticker`` and re-read it from disk.

        Used by concurrent-process coordination (turtle_watch plan W2):
        the MCP server reloads before mutating so it never clobbers state
        the watchdog flushed since this process last loaded.

        Args:
            ticker: Ticker symbol.

        Returns:
            The freshly loaded :class:`TickerState`.

        Raises:
            StateSchemaError: On an unknown ``schema_version``.
        """
        t = self.normalize_ticker(ticker)
        self._states.pop(t, None)
        self._dirty.discard(t)
        state = self._load(t)
        self._states[t] = state
        self._seen_mtime[t] = self._file_mtime(self._path(t))
        return state

    def refresh_if_stale(self, ticker: str) -> bool:
        """Reload ``ticker`` from disk when the state file changed since load.

        Compares the state file's mtime against the mtime recorded at the
        last load/flush. No-op (returns False) when the file is missing,
        unchanged, or not cached in memory.

        Args:
            ticker: Ticker symbol.

        Returns:
            True when the in-memory state was replaced by a disk reload.

        Raises:
            StateSchemaError: On an unknown ``schema_version``.
        """
        t = self.normalize_ticker(ticker)
        if t not in self._states:
            return False
        path = self._path(t)
        mtime = self._file_mtime(path)
        if mtime and mtime > self._seen_mtime.get(t, 0.0):
            self.reload(t)
            return True
        return False

    def dirty_tickers(self) -> list[str]:
        """Tickers with in-memory mutations not yet flushed."""
        return sorted(self._dirty)

    def loaded_tickers(self) -> list[str]:
        """Tickers whose state is loaded in memory (sorted)."""
        return sorted(self._states)

    def is_dirty(self, ticker: str) -> bool:
        """Whether ``ticker`` has unflushed mutations."""
        return self.normalize_ticker(ticker) in self._dirty

    # --- Mutation helpers ----------------------------------------------------

    def touch(self, ticker: str) -> None:
        """Mark ``ticker`` dirty (mutated in memory; persist at flush)."""
        self._dirty.add(self.normalize_ticker(ticker))

    def add_events(self, ticker: str, events: list[dict]) -> None:
        """Append events to a ticker's log and cap it at :data:`MAX_EVENTS`.

        Args:
            ticker: Ticker symbol.
            events: New event dicts (oldest first).
        """
        state = self.get(ticker)
        state.events = (state.events + list(events))[-MAX_EVENTS:]

    def add_run(self, ticker: str, entry: dict) -> None:
        """Append a run snapshot and cap it at :data:`MAX_RUNS`.

        Args:
            ticker: Ticker symbol.
            entry: The run entry dict.
        """
        state = self.get(ticker)
        state.runs = (state.runs + [entry])[-MAX_RUNS:]

    # --- Persistence ----------------------------------------------------------

    def flush(self, tickers: list[str] | None = None) -> dict:
        """Atomically persist dirty (or explicitly named) tickers to disk.

        Writes only dirty tickers by default; explicit ``tickers`` are
        written regardless (and cleared from the dirty set). Each file is
        serialized to ``<T>.json.tmp`` then ``os.replace``d — a crash
        mid-write can never corrupt the state file.

        Args:
            tickers: Optional explicit ticker list (None → all dirty).

        Returns:
            ``{"flushed": [tickers], "bytes": total_bytes}``.
        """
        if tickers is None:
            targets = self.dirty_tickers()
        else:
            targets = sorted({self.normalize_ticker(t) for t in tickers})

        self.state_dir.mkdir(parents=True, exist_ok=True)
        flushed: list[str] = []
        total = 0
        for t in targets:
            if t not in self._states:
                continue  # nothing in memory to write
            payload = json.dumps(self._dump(self._states[t]), indent=1, default=str)
            path = self._path(t)
            tmp = path.with_name(path.name + ".tmp")
            tmp.write_text(payload)
            os.replace(tmp, path)
            self._seen_mtime[t] = self._file_mtime(path)
            flushed.append(t)
            total += len(payload.encode("utf-8"))
            self._dirty.discard(t)
        return {"flushed": flushed, "bytes": total}

    # --- Serialization --------------------------------------------------------

    def _dump(self, state: TickerState) -> dict:
        """Serialize a :class:`TickerState` to the state-JSON dict.

        Args:
            state: In-memory state.

        Returns:
            JSON-safe dict (bars as list-of-records).
        """
        return {
            "ticker": state.ticker,
            "schema_version": state.schema_version,
            "updated_at": state.updated_at,
            "config": state.config.model_dump(mode="json"),
            "market": jsonable(state.market),
            "oscillator": jsonable(state.oscillator),
            "regime": jsonable(state.regime),
            "slots": dict(state.slots),
            "open_positions": [p.model_dump(mode="json") for p in state.open_positions],
            "events": jsonable(state.events),
            "runs": jsonable(state.runs),
            "signal_candidates": [
                c.model_dump(mode="json") for c in state.signal_candidates
            ],
            "daily": bars_to_records(state.daily),
            "five_minute": bars_to_records(state.five_minute),
        }

    def _load(self, ticker: str) -> TickerState:
        """Load (or create) one ticker's state from disk.

        Args:
            ticker: Normalized ticker symbol.

        Returns:
            Fresh state if no file exists; otherwise the deserialized
            state.

        Raises:
            StateSchemaError: On an unknown ``schema_version``.
        """
        path = self._path(ticker)
        if not path.exists():
            return TickerState(ticker=ticker)

        data = json.loads(path.read_text())
        version = data.get("schema_version")
        if version not in (1, 2, SCHEMA_VERSION):
            raise StateSchemaError(
                f"{path}: schema_version {version!r} != supported "
                f"{SCHEMA_VERSION} — migrate or refuse; never silently "
                f"discarding state"
            )
        if version == 1:
            data = _migrate_v1(data)
        if data.get("schema_version") == 2:
            data = _migrate_v2(data)

        state = TickerState(
            ticker=ticker,
            schema_version=SCHEMA_VERSION,
            updated_at=data.get("updated_at", _utcnow_iso()),
            config=TurtleConfig.model_validate(data.get("config", {})),
            market=data.get("market", {}),
            oscillator=data.get("oscillator", {}),
            regime=data.get("regime", {}),
            slots={**DEFAULT_SLOTS, **data.get("slots", {})},
            open_positions=[
                Position.model_validate(p) for p in data.get("open_positions", [])
            ],
            events=list(data.get("events", [])),
            runs=list(data.get("runs", [])),
            signal_candidates=[
                SignalCandidate.model_validate(c)
                for c in data.get("signal_candidates", [])
            ],
            daily=records_to_bars(data.get("daily", []), "daily"),
            five_minute=records_to_bars(data.get("five_minute", []), "five_minute"),
        )
        return state


def _migrate_v1(data: dict) -> dict:
    """Migrate a v1 state dict (burst sleeve) to the v2 shape.

    v2 removed the burst sleeve: strip the ``burst`` slot, the cooldowns
    block (burst-only), and the burst config keys. Historical audit data
    (events, runs, closed/rejected positions) is preserved as-is. Open
    burst positions would be a manual-intervention case — none exist as
    of the migration; refuse rather than discard.

    Args:
        data: Parsed v1 state file dict.

    Returns:
        A migrated copy (v2 shape).

    Raises:
        StateSchemaError: On an open/proposed burst position.
    """
    out = dict(data)
    bad = [
        p.get("id")
        for p in out.get("open_positions", [])
        if p.get("mode") == "burst" and p.get("status") in ("proposed", "open")
    ]
    if bad:
        raise StateSchemaError(
            f"state file has active burst position(s) {bad} — close them "
            f"manually before the burst-sleeve removal migration"
        )
    slots = dict(out.get("slots", {}))
    slots.pop("burst", None)
    out["slots"] = slots
    out.pop("cooldowns", None)
    config = dict(out.get("config", {}))
    for key in _V1_STRIP_CONFIG_KEYS:
        config.pop(key, None)
    out["config"] = config
    out["schema_version"] = 2
    return out


def _migrate_v2(data: dict) -> dict:
    """Migrate a v2 state dict to the v3 shape.

    v3 (2026-06-26) tightened the breakout trend gate: it now applies to
    ALL THREE breakout sleeves and requires ADX >= 35 AND rising vs the
    prior session. Stored configs carrying the old default (30.0, or no
    value at all) are bumped to 35.0; deliberately tuned values are
    preserved.

    Args:
        data: Parsed v2 state file dict.

    Returns:
        A migrated copy (v3 shape).
    """
    out = dict(data)
    config = dict(out.get("config", {}))
    if config.get("breakout_adx_min", 30.0) == 30.0:
        config["breakout_adx_min"] = 35.0
    out["config"] = config
    out["schema_version"] = SCHEMA_VERSION
    return out