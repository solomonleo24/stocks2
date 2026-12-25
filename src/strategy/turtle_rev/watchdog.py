"""Turtle watchdog — background 5m state-machine driver (turtle_watch plan).

Runs the :mod:`src.strategy.turtle_rev` state machine unattended on a
5-minute timer during regular trading hours across a watchlist, and
escalates triggers to the main Pi session by writing FlagFiles into
``data/turtle_rev/flags/`` (watched by the ``turtle-watch`` Pi extension,
which injects them into the session via ``pi.sendUserMessage``).

Per tick, per ticker (plan W8):

1. re-read the watchlist (hand-editable, honored every tick — W5);
2. hourly gate re-check: RV floor + RVOL gate pause tickers whose tape
   cannot trigger, so compute is not wasted (W6);
3. fetch missing 5m bars from the Robinhood MCP (programmatic client —
   W1) and backfill warmup windows when short;
4. ingest **one bar at a time**, evaluating after each (the skill's
   never-batch rule — events inside a batch would vanish);
5. collect triggers (new signals, exit candidates, regime flip, slot /
   position-status changes), dedupe (W4) and cap (W9);
6. flush state (sole writer while running — W2) and write a FlagFile
   per new trigger.

Fatal Robinhood auth failure stops the daemon cleanly with a
``flags/daemon_error.json`` marker (W10). Advisory only — the daemon
never places orders; escalation ends in a human-approved proposal flow
(W11, AGENTS.md).

Usage::

    caffeinate -i .venv/bin/python -m src.strategy.turtle_rev.watchdog
    .venv/bin/python -m src.strategy.turtle_rev.watchdog --once --tickers SPY
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import signal
import sys
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime, time as dtime, timedelta
from pathlib import Path
from typing import Any, Callable, Protocol
from zoneinfo import ZoneInfo

from src.strategy.turtle_rev import watchlist as watchlist_mod
from src.strategy.turtle_rev.daily import evaluate_ticker, merge_bars
from src.strategy.turtle_rev.rh_client import RhAuthError, RhMcpClient
from src.strategy.turtle_rev.store import StateStore

logger = logging.getLogger("turtle.watchdog")

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = PROJECT_ROOT / "data" / "turtle_rev"

#: Triggers worth escalating (turtle skill field-loop step 4).
TRIGGER_SIGNAL = "signal"
TRIGGER_EXIT = "exit_candidate"
TRIGGER_REGIME_FLIP = "regime_flip"
TRIGGER_SLOTS = "slots_changed"
TRIGGER_POSITION_STATUS = "positions_status_changed"


class BarsClient(Protocol):
    """Bar-fetch surface the watchdog needs (real: :class:`RhMcpClient`)."""

    async def historicals(
        self,
        symbol: str,
        start_time: str,
        end_time: str | None = ...,
        interval: str = "5minute",
        bounds: str = "regular",
        adjustment_type: str = "none",
    ) -> list[dict]: ...


@dataclass
class WatchdogConfig:
    """Daemon configuration (all paths relative to the project root).

    Attributes:
        state_dir: Per-ticker state JSON directory (shared with the MCP
            server — the watchdog is the sole writer while running, W2).
        flags_dir: FlagFile output directory (extension watches it).
        watchlist_path: Hand-editable watchlist JSON (W5).
        bookkeeping_path: Daemon-local JSON (last-flagged keys, flag
            timestamps, gate pauses) — kept out of TickerState so the
            state schema stays untouched.
        pidfile: PID/status file for start/stop/attach (W7).
        status_path: Human-readable status JSON, rewritten each tick.
        tick_seconds: Bar cadence (default 300 = 5 min).
        market_tz: Exchange timezone for the RTH clock.
        rth_open / rth_close: Regular trading hours (ET).
        max_flags_per_hour / max_flags_per_day: Per-ticker flag caps (W9).
        min_5m_bars / min_daily_bars: Warmup thresholds (engine-side).
        gate_recheck_seconds: RV floor / RVOL gate re-check interval (W6).
        backfill_5m_days / backfill_daily_days: Warmup fetch spans.
        max_flagged_keys: Per-ticker dedupe history bound.
    """

    state_dir: Path = DATA_DIR / "state"
    flags_dir: Path = DATA_DIR / "flags"
    watchlist_path: Path = watchlist_mod.DEFAULT_WATCHLIST_PATH
    bookkeeping_path: Path = DATA_DIR / "watchdog_state.json"
    pidfile: Path = DATA_DIR / "watchdog.pid"
    status_path: Path = DATA_DIR / "watchdog_status.json"
    tick_seconds: int = 300
    market_tz: str = "America/New_York"
    rth_open: dtime = dtime(9, 30)
    rth_close: dtime = dtime(16, 0)
    max_flags_per_hour: int = 6
    max_flags_per_day: int = 30
    min_5m_bars: int = 201
    min_daily_bars: int = 250
    gate_recheck_seconds: int = 3600
    backfill_5m_days: int = 30
    backfill_daily_days: int = 400
    max_flagged_keys: int = 200

    def ensure_dirs(self) -> None:
        """Create the state/flags directories if missing."""
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.flags_dir.mkdir(parents=True, exist_ok=True)
        self.flags_dir.joinpath("consumed").mkdir(exist_ok=True)


@dataclass
class Bookkeeping:
    """Daemon-local persistence (never written into TickerState).

    Attributes:
        last_flagged_keys: ``{ticker: [dedupe_key, ...]}`` — bounded
            dedupe history (W4).
        flag_times: ``{ticker: [ISO ts, ...]}`` — flag timestamps for
            the hourly/daily caps (W9).
        paused: ``{ticker: {"reason": str, "checked_at": str}}`` —
            gate-paused tickers (W6).
        gate_checked_at: ISO ts of the last gate re-check.
    """

    last_flagged_keys: dict[str, list[str]] = field(default_factory=dict)
    flag_times: dict[str, list[str]] = field(default_factory=dict)
    paused: dict[str, dict] = field(default_factory=dict)
    gate_checked_at: str = ""

    @classmethod
    def load(cls, path: Path) -> "Bookkeeping":
        """Load from JSON (missing/corrupt file → fresh instance).

        Args:
            path: Bookkeeping file location.

        Returns:
            The parsed :class:`Bookkeeping`.
        """
        try:
            data = json.loads(Path(path).read_text())
        except (OSError, json.JSONDecodeError):
            return cls()
        return cls(
            last_flagged_keys=data.get("last_flagged_keys", {}),
            flag_times=data.get("flag_times", {}),
            paused=data.get("paused", {}),
            gate_checked_at=data.get("gate_checked_at", ""),
        )

    def save(self, path: Path) -> None:
        """Atomically write the bookkeeping JSON.

        Args:
            path: Bookkeeping file location.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "last_flagged_keys": self.last_flagged_keys,
            "flag_times": self.flag_times,
            "paused": self.paused,
            "gate_checked_at": self.gate_checked_at,
        }
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(payload, indent=1))
        tmp.replace(path)


def is_rth(now: datetime | None = None, tz_name: str = "America/New_York",
           open_t: dtime = dtime(9, 30), close_t: dtime = dtime(16, 0)) -> bool:
    """Whether ``now`` falls inside regular trading hours (weekdays only).

    Args:
        now: Instant to test (None → current UTC).
        tz_name: Exchange timezone.
        open_t / close_t: RTH bounds in that timezone.

    Returns:
        True when the market is open for the turtle lane.
    """
    now = now or datetime.now(UTC)
    local = now.astimezone(ZoneInfo(tz_name))
    if local.weekday() >= 5:
        return False
    return open_t <= local.timetz().replace(tzinfo=None) < close_t


class Watchdog:
    """Background driver for the turtle 5m state machine.

    Args:
        config: Daemon configuration.
        client_factory: Callable returning a :class:`BarsClient`
            (default: a connected :class:`RhMcpClient` per tick batch).
        store: Optional pre-built :class:`StateStore` (tests).

    Attributes:
        store: The shared state store (sole writer while running, W2).
        bookkeeping: Daemon-local dedupe/cap/pause state.
    """

    def __init__(
        self,
        config: WatchdogConfig | None = None,
        client_factory: Callable[[], Any] | None = None,
        store: StateStore | None = None,
    ) -> None:
        self.config = config or WatchdogConfig()
        self.config.ensure_dirs()
        self._client_factory = client_factory or (lambda: RhMcpClient())
        self.store = store or StateStore(self.config.state_dir)
        self.bookkeeping = Bookkeeping.load(self.config.bookkeeping_path)
        self._stop = False
        self._last_gate_check = 0.0
        self._last_watchlist_tickers: tuple[str, ...] = ()

    # --- Lifecycle -----------------------------------------------------------

    def request_stop(self, *_: object) -> None:
        """Signal-handler callback: finish the tick, flush, exit."""
        self._stop = True

    def _write_pidfile(self, tickers: list[str], status: str = "running") -> None:
        """Write/refresh the pidfile + status JSON (W7 attach logic).

        Args:
            tickers: Tickers currently watched.
            status: Status string for the status file.
        """
        payload = {
            "pid": os.getpid(),
            "started_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "status": status,
            "tickers": tickers,
            "last_tick": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        self.config.pidfile.write_text(json.dumps(payload, indent=1))
        self.config.status_path.write_text(json.dumps(payload, indent=1))

    def _remove_pidfile(self) -> None:
        """Remove the pidfile on clean shutdown."""
        try:
            self.config.pidfile.unlink(missing_ok=True)
        except OSError:
            pass

    def _write_daemon_error(self, message: str) -> None:
        """Write the fatal-error marker the extension surfaces once (W10).

        Args:
            message: Human-readable failure description.
        """
        payload = {
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "pid": os.getpid(),
            "error": message,
        }
        path = self.config.flags_dir / "daemon_error.json"
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(payload, indent=1))
        tmp.replace(path)

    # --- Gates (W6) -----------------------------------------------------------

    def _recheck_gates(self, tickers: list[str], force: bool = False) -> None:
        """Re-run the RV floor + RVOL gate; pause failing tickers.

        Runs at startup, when the watchlist membership changes, and at
        least every ``gate_recheck_seconds``. Paused tickers are skipped
        by the tick loop so compute is not wasted on dead tape.

        Args:
            tickers: Current watchlist tickers.
            force: Skip the interval check (startup / membership change).
        """
        now = time.time()
        if not force and now - self._last_gate_check < self.config.gate_recheck_seconds:
            return
        self._last_gate_check = now
        if not tickers:
            return
        try:
            gates = watchlist_mod.run_gates(tickers)
        except Exception as exc:  # noqa: BLE001 — gates must not kill the loop
            logger.warning("gate re-check failed: %s", exc)
            return
        checked_at = datetime.now(UTC).isoformat(timespec="seconds")
        for ticker in tickers:
            verdicts = gates.get(ticker, {})
            rv = (verdicts.get("rv_floor") or {}).get("verdict", "error")
            rvol = (verdicts.get("rvol_gate") or {}).get("verdict", "error")
            if rv == "pass" and rvol == "pass":
                self.bookkeeping.paused.pop(ticker, None)
            else:
                self.bookkeeping.paused[ticker] = {
                    "reason": f"rv_floor={rv} rvol_gate={rvol}",
                    "checked_at": checked_at,
                }
        self.bookkeeping.gate_checked_at = checked_at

    # --- Flags (W3/W4/W9) ------------------------------------------------------

    def _under_caps(self, ticker: str, now: datetime) -> bool:
        """Whether ``ticker`` is still under the hourly/daily flag caps.

        Args:
            ticker: Ticker symbol.
            now: Current UTC instant.

        Returns:
            True when a new flag may be written.
        """
        times = [
            datetime.fromisoformat(ts)
            for ts in self.bookkeeping.flag_times.get(ticker, [])
        ]
        hour_ago = now.timestamp() - 3600
        day_ago = now.timestamp() - 86400
        in_hour = sum(1 for t in times if t.timestamp() > hour_ago)
        in_day = sum(1 for t in times if t.timestamp() > day_ago)
        return (in_hour < self.config.max_flags_per_hour
                and in_day < self.config.max_flags_per_day)

    def _collect_triggers(
        self, ticker: str, out: Any, now: datetime
    ) -> list[dict]:
        """Dedupe + cap the run's triggers into flag payloads (W4/W9).

        Args:
            ticker: Ticker symbol.
            out: The :class:`~src.strategy.turtle_rev.daily.RunOutput`.
            now: Current UTC instant.

        Returns:
            List of ``{trigger, dedupe_key, payload}`` dicts — new
            triggers only, under the caps.
        """
        flagged = set(self.bookkeeping.last_flagged_keys.get(ticker, []))
        triggers: list[dict] = []

        for cand in out.signal_candidates:
            key = f"signal:{cand.id}"
            if key in flagged:
                continue
            triggers.append({
                "trigger": TRIGGER_SIGNAL,
                "dedupe_key": key,
                "payload": cand.model_dump(mode="json"),
            })

        for ec in out.exit_candidates:
            key = f"exit:{ec.get('position_id') or ec.get('bar_ts')}"
            if key in flagged:
                continue
            triggers.append({
                "trigger": TRIGGER_EXIT,
                "dedupe_key": key,
                "payload": ec,
            })

        changes = out.changes or {}
        if changes.get("regime_flip"):
            value = changes["regime_flip"]
            regime_val = value if isinstance(value, str) else str(
                (out.regime or {}).get("class", value))
            key = f"regime:{regime_val}"
            if key not in flagged:
                triggers.append({"trigger": TRIGGER_REGIME_FLIP,
                                 "dedupe_key": key,
                                 "payload": {"regime": out.regime}})

        slots_changed = changes.get("slots_changed") or []
        if slots_changed:
            key = f"slots:{','.join(sorted(slots_changed))}"
            if key not in flagged:
                triggers.append({"trigger": TRIGGER_SLOTS,
                                 "dedupe_key": key,
                                 "payload": {"slots": out.slots,
                                             "changed": slots_changed}})

        status_changed = changes.get("positions_status_changed") or []
        if status_changed:
            key = f"pstatus:{','.join(sorted(status_changed))}"
            if key not in flagged:
                triggers.append({"trigger": TRIGGER_POSITION_STATUS,
                                 "dedupe_key": key,
                                 "payload": {"position_ids": status_changed}})

        if triggers and not self._under_caps(ticker, now):
            logger.warning("%s: flag caps reached — %d trigger(s) logged, "
                           "not flagged", ticker, len(triggers))
            return []
        return triggers

    def _write_flags(self, ticker: str, triggers: list[dict]) -> list[Path]:
        """Write one FlagFile per trigger; record dedupe keys + caps.

        Args:
            ticker: Ticker symbol.
            triggers: Output of :meth:`_collect_triggers`.

        Returns:
            Paths of the written FlagFiles.
        """
        if not triggers:
            return []
        now = datetime.now(UTC)
        ts = now.strftime("%Y%m%dT%H%M%SZ")
        paths: list[Path] = []
        keys = self.bookkeeping.last_flagged_keys.setdefault(ticker, [])
        times = self.bookkeeping.flag_times.setdefault(ticker, [])
        for trig in triggers:
            flag_id = f"{ts}_{ticker}_{trig['trigger'].replace('_', '-')}"
            payload = {
                "flag_id": flag_id,
                "created_at": now.isoformat(timespec="seconds"),
                "ticker": ticker,
                "trigger": trig["trigger"],
                "payload": trig["payload"],
                "state_path": str(self.config.state_dir / f"{ticker}.json"),
                "dedupe_key": trig["dedupe_key"],
            }
            path = self.config.flags_dir / f"{flag_id}.json"
            tmp = path.with_name(path.name + ".tmp")
            tmp.write_text(json.dumps(payload, indent=1, default=str))
            tmp.replace(path)
            paths.append(path)
            keys.append(trig["dedupe_key"])
            times.append(now.isoformat(timespec="seconds"))
        # Bound the dedupe history and prune stale flag timestamps.
        self.bookkeeping.last_flagged_keys[ticker] = keys[-self.config.max_flagged_keys:]
        day_ago = (now.timestamp() - 86400)
        self.bookkeeping.flag_times[ticker] = [
            ts_ for ts_ in times
            if datetime.fromisoformat(ts_).timestamp() > day_ago
        ]
        return paths

    # --- Bars ------------------------------------------------------------------

    async def _fetch(self, client: Any, ticker: str, start: str,
                     interval: str = "5minute") -> list[dict]:
        """Fetch RH bars mapped to the turtle_rev bar shape (W1).

        Args:
            client: Connected bar client.
            ticker: Ticker symbol.
            start: RFC3339 UTC start time.
            interval: ``5minute`` or ``day``.

        Returns:
            List of bar dicts (ascending ``begins_at``).
        """
        return await client.historicals(ticker, start, interval=interval)

    async def _ensure_warmup(self, client: Any, ticker: str,
                             state: Any) -> bool:
        """Backfill daily + 5m history until warmup thresholds are met.

        Daily bars merge in one call (features only — no event
        semantics); 5m bars merge in chunks ≤500 (skill backfill rule).

        Args:
            client: Connected bar client.
            ticker: Ticker symbol.
            state: The ticker's :class:`TickerState` (mutated).

        Returns:
            True when warmup is now satisfied (or was already).
        """
        cfg = self.config
        now = datetime.now(UTC)

        if len(state.daily) < cfg.min_daily_bars:
            start = (now.timestamp() - cfg.backfill_daily_days * 86400)
            start_iso = datetime.fromtimestamp(start, UTC).isoformat()
            daily_bars = await self._fetch(client, ticker, start_iso, interval="day")
            if daily_bars:
                state.daily = merge_bars(
                    state.daily, daily_bars, interval="daily",
                    window_5m_days=state.config.window_5m_days,
                    window_daily_bars=state.config.window_daily_bars,
                )
                self.store.touch(ticker)

        if len(state.five_minute) < cfg.min_5m_bars:
            start = now.timestamp() - cfg.backfill_5m_days * 86400
            start_iso = datetime.fromtimestamp(start, UTC).isoformat()
            bars_5m = await self._fetch(client, ticker, start_iso)
            for i in range(0, len(bars_5m), 500):
                chunk = bars_5m[i:i + 500]
                state.five_minute = merge_bars(
                    state.five_minute, chunk, interval="five_minute",
                    window_5m_days=state.config.window_5m_days,
                    window_daily_bars=state.config.window_daily_bars,
                )
                self.store.touch(ticker)

        return (len(state.five_minute) >= cfg.min_5m_bars
                and len(state.daily) >= cfg.min_daily_bars)

    async def _daily_refresh(self, client: Any, ticker: str,
                             state: Any) -> None:
        """Merge any newer daily bars (features/ADX feed; one merge call).

        Args:
            client: Connected bar client.
            ticker: Ticker symbol.
            state: The ticker's state (mutated in place).
        """
        last = state.daily.index[-1] if not state.daily.empty else None
        if last is not None:
            # Re-fetch from the day before the stored tail so corrections
            # land (merge replaces overlapping timestamps).
            start_iso = (last - timedelta(days=1)).isoformat()
        else:
            start = datetime.now(UTC).timestamp() - self.config.backfill_daily_days * 86400
            start_iso = datetime.fromtimestamp(start, UTC).isoformat()
        bars = await self._fetch(client, ticker, start_iso, interval="day")
        if bars:
            state.daily = merge_bars(
                state.daily, bars, interval="daily",
                window_5m_days=state.config.window_5m_days,
                window_daily_bars=state.config.window_daily_bars,
            )
            self.store.touch(ticker)

    # --- Per-ticker tick ---------------------------------------------------------

    def _apply_run(self, ticker: str, state: Any, out: Any, now_iso: str) -> None:
        """Apply a :class:`RunOutput` to the ticker state (mirrors the MCP
        ``run`` tool so both lanes produce identical state).

        Args:
            ticker: Ticker symbol.
            state: The ticker's state (mutated).
            out: The run output.
            now_iso: ISO timestamp for this run.
        """
        state.market = out.market
        state.oscillator = out.oscillator
        state.regime = out.regime
        state.slots = out.slots
        state.signal_candidates = out.signal_candidates
        state.updated_at = now_iso
        self.store.add_events(ticker, out.events)
        self.store.add_run(ticker, out.run_entry)
        self.store.touch(ticker)

    async def tick_ticker(self, client: Any, ticker: str) -> dict:
        """One watchdog cycle for a single ticker.

        Refreshes state from disk if the MCP lane wrote since the last
        flush (W2 coordination), backfills when short, then ingests new
        5m bars **one at a time**, evaluating + flagging after each.

        Args:
            client: Connected bar client.
            ticker: Ticker symbol.

        Returns:
            Summary dict ``{ticker, bars_ingested, flags, skipped, error}``.

        Raises:
            RhAuthError: Propagated — fatal for the whole daemon (W10).
        """
        cfg = self.config
        # W2: pick up agent-side writes (propose/record_decision) before
        # mutating — reload when the state file changed since our last read.
        if self.store.refresh_if_stale(ticker):
            logger.info("%s: state reloaded from disk (external write)", ticker)
        state = self.store.get(ticker)
        summary: dict[str, Any] = {"ticker": ticker, "bars_ingested": 0,
                                   "flags": [], "skipped": None, "error": None}

        warm = await self._ensure_warmup(client, ticker, state)
        if not warm:
            summary["skipped"] = (
                f"warmup short: 5m={len(state.five_minute)}/{cfg.min_5m_bars} "
                f"daily={len(state.daily)}/{cfg.min_daily_bars}"
            )
            return summary

        await self._daily_refresh(client, ticker, state)

        # New 5m bars since the stored tail (overlaps replace — corrections
        # win per D3 merge semantics).
        if state.five_minute.empty:
            start = datetime.now(UTC).timestamp() - cfg.backfill_5m_days * 86400
            start_iso = datetime.fromtimestamp(start, UTC).isoformat()
            last_ts = None
        else:
            # RFC3339 (RH requires the T separator); overlaps are replaced
            # by the D3 merge, so re-fetching the tail bar is harmless.
            last_ts = state.five_minute.index[-1].isoformat()
            start_iso = last_ts
        new_bars = await self._fetch(client, ticker, start_iso)
        # Drop bars at/before the stored tail (merge would no-op them).
        if last_ts is not None:
            cutoff = datetime.fromisoformat(last_ts)
            new_bars = [b for b in new_bars
                        if datetime.fromisoformat(str(b["begins_at"])) > cutoff]

        now_iso = datetime.now(UTC).isoformat(timespec="seconds")
        for bar in new_bars:
            # One bar at a time — never batch (skill rule; batching would
            # hide events that fire and resolve inside the batch).
            state.five_minute = merge_bars(
                state.five_minute, [bar], interval="five_minute",
                window_5m_days=state.config.window_5m_days,
                window_daily_bars=state.config.window_daily_bars,
            )
            try:
                out = evaluate_ticker(
                    ticker=ticker,
                    five_minute=state.five_minute,
                    daily=state.daily,
                    config=state.config,
                    positions=state.open_positions,
                    slots=state.slots,
                    prev_run=state.runs[-1] if state.runs else None,
                    now=now_iso,
                )
            except ValueError as exc:
                summary["error"] = str(exc)
                break
            self._apply_run(ticker, state, out, now_iso)
            summary["bars_ingested"] += 1
            triggers = self._collect_triggers(ticker, out, datetime.now(UTC))
            paths = self._write_flags(ticker, triggers)
            summary["flags"].extend(str(p) for p in paths)

        # Sole-writer flush (W2) — state on disk is the handoff.
        self.store.flush([ticker])
        return summary

    # --- Main loop ---------------------------------------------------------------

    async def tick_once(self, tickers_override: list[str] | None = None) -> dict:
        """One full daemon tick across the watchlist.

        Args:
            tickers_override: Explicit tickers (tests / ``--tickers``);
                None → read the watchlist file fresh (W5).

        Returns:
            ``{ts, tickers, results, errors, paused}`` summary.
        """
        now_iso = datetime.now(UTC).isoformat(timespec="seconds")
        if tickers_override is not None:
            tickers = [t.strip().upper() for t in tickers_override if t.strip()]
        else:
            wl = watchlist_mod.load_watchlist(self.config.watchlist_path)
            tickers = wl.tickers()

        membership_changed = tuple(tickers) != self._last_watchlist_tickers
        self._last_watchlist_tickers = tuple(tickers)
        self._recheck_gates(tickers, force=membership_changed)

        results: dict[str, Any] = {}
        errors: dict[str, str] = {}
        client_cm = self._client_factory()
        async with client_cm:
            for ticker in tickers:
                if self._stop:
                    break
                if ticker in self.bookkeeping.paused:
                    results[ticker] = {"skipped": "gate-paused: "
                                       + self.bookkeeping.paused[ticker]["reason"]}
                    continue
                try:
                    results[ticker] = await self.tick_ticker(client_cm, ticker)
                except RhAuthError:
                    raise
                except Exception as exc:  # noqa: BLE001 — per-ticker isolation
                    logger.exception("tick failed for %s", ticker)
                    errors[ticker] = str(exc)

        self._write_pidfile(tickers)
        self.bookkeeping.save(self.config.bookkeeping_path)
        return {"ts": now_iso, "tickers": tickers, "results": results,
                "errors": errors,
                "paused": dict(self.bookkeeping.paused)}

    async def run_forever(self, tickers_override: list[str] | None = None) -> None:
        """Run the 5-minute loop until stopped (SIGTERM/SIGINT) or fatal.

        Outside RTH the loop idles until the next open. Fatal Robinhood
        auth failure writes the daemon_error marker and re-raises
        (W10); the CLI maps it to exit code 2.

        Args:
            tickers_override: Explicit tickers (bypasses the watchlist).
        """
        self._write_pidfile(tickers_override or [])
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, self.request_stop)
        try:
            while not self._stop:
                if not is_rth(tz_name=self.config.market_tz,
                              open_t=self.config.rth_open,
                              close_t=self.config.rth_close):
                    logger.info("outside RTH — idling")
                    await asyncio.sleep(60)
                    continue
                try:
                    summary = await self.tick_once(tickers_override)
                    logger.info("tick %s: %d ticker(s), flags: %s",
                                summary["ts"], len(summary["tickers"]),
                                {t: r.get("flags")
                                 for t, r in summary["results"].items()
                                 if r.get("flags")})
                except RhAuthError as exc:
                    self._write_daemon_error(f"RH auth fatal: {exc}")
                    self.store.flush()
                    raise
                except Exception as exc:  # noqa: BLE001 — keep the daemon alive
                    logger.exception("tick error: %s", exc)
                await asyncio.sleep(self.config.tick_seconds)
        finally:
            self.store.flush()
            self.bookkeeping.save(self.config.bookkeeping_path)
            self._remove_pidfile()


def main(argv: list[str] | None = None) -> int:
    """CLI entry point.

    Args:
        argv: Argument list (None → ``sys.argv``).

    Returns:
        Process exit code (0 ok, 2 fatal RH auth).
    """
    parser = argparse.ArgumentParser(
        description="Turtle watchdog — background 5m state machine with "
                    "FlagFile escalation (advisory).")
    parser.add_argument("--tickers", default="",
                        help="comma-separated tickers (default: watchlist)")
    parser.add_argument("--watchlist", default=str(watchlist_mod.DEFAULT_WATCHLIST_PATH))
    parser.add_argument("--tick-seconds", type=int, default=300)
    parser.add_argument("--once", action="store_true",
                        help="single tick, then exit (testing)")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    cfg = WatchdogConfig(tick_seconds=args.tick_seconds)
    cfg.watchlist_path = Path(args.watchlist)
    override = ([t.strip().upper() for t in args.tickers.split(",") if t.strip()]
                if args.tickers else None)
    wd = Watchdog(cfg)

    async def _run() -> dict | None:
        if args.once:
            return await wd.tick_once(override)
        await wd.run_forever(override)
        return None

    try:
        result = asyncio.run(_run())
    except RhAuthError as exc:
        print(f"FATAL: Robinhood auth unusable — {exc}", file=sys.stderr)
        print(f"marker written: {cfg.flags_dir / 'daemon_error.json'}",
              file=sys.stderr)
        return 2
    if result is not None:
        print(json.dumps(result, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())