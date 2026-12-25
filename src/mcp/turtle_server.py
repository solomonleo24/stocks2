"""turtle-rev MCP server — the turtle mean-reversion daily state machine.

Thin FastMCP (stdio) wrapper around the pure engine
(:mod:`src.strategy.turtle_rev.daily`) and the in-memory state store
(:mod:`src.strategy.turtle_rev.store`), so the entire daily flow —
ingest, signal evaluation, proposals, position tracking — stays in
MCP/codemode (plan: ``.agents/plans/turtle_rev_mcp_plan.md``).

Each ticker gets its own state machine instance persisted as a single
JSON file (``data/turtle_rev/state/<TICKER>.json``) holding both its
``daily`` and ``five_minute`` bar series, open positions, and an
append-only event/change log. State lives in the server's memory;
disk persists at close (lifespan shutdown + SIGTERM/SIGINT), via
``turtle_flush``, and after audit-critical mutations (D13: ``propose``
and ``record_decision`` auto-flush).

Tool map (D9 — called from codemode scripts, like the RH flow):

- ``ingest_bars`` — bounded-queue merge of RH bars (D3)
- ``run`` — daily read: candidates + exit candidates + changes (D7 fast)
- ``propose`` — record a PROPOSED position after live-quote eval (D5)
- ``record_decision`` — approve/reject/close with human-approved fills
- ``state`` / ``positions`` / ``events`` — read-only views
- ``turtle_flush`` — explicit persist

No auto-trading (AGENTS.md): positions move proposed → open/closed
only via ``record_decision`` with human-approved fills from live RH
quotes; all option pricing shown to the human must come from live
Robinhood chain quotes — this server's marks are synthetic.

Run: ``.venv/bin/python -m src.mcp.turtle_server`` (stdio).
"""

from __future__ import annotations

import json
import os
import signal
import sys
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from fastmcp import FastMCP
from pydantic import ValidationError

from src.strategy.turtle_rev.daily import evaluate_ticker, merge_bars
from src.strategy.turtle_rev.models import (
    Fill,
    LiveQuote,
    Position,
    SyntheticSpec,
    TurtleConfig,
)
from src.strategy.turtle_rev.store import StateSchemaError, StateStore, jsonable

#: Project root derived from ``__file__`` (not cwd — pi may launch the
#: server from anywhere).
PROJECT_ROOT = Path(__file__).resolve().parents[2]
STATE_DIR = PROJECT_ROOT / "data" / "turtle_rev" / "state"

#: Module-level store — tests monkeypatch ``turtle_server.store``.
store = StateStore(STATE_DIR)

#: Watchdog pidfile (turtle_watch plan W2/W7) — when a watchdog daemon is
#: alive it is the sole writer of the state files; this server reloads
#: from disk before operating so it never clobbers daemon-side state
#: (and vice versa: the daemon reloads agent-side writes each tick).
WATCHDOG_PIDFILE = PROJECT_ROOT / "data" / "turtle_rev" / "watchdog.pid"


def _watchdog_alive() -> bool:
    """Whether a turtle watchdog daemon process is currently running.

    Returns:
        True when the pidfile exists and its PID is alive.
    """
    try:
        data = json.loads(WATCHDOG_PIDFILE.read_text())
        os.kill(int(data["pid"]), 0)
        return True
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return False


def _fresh(ticker: str):
    """Load ticker state, reloading from disk first when the watchdog runs.

    Turtle_watch plan W2 coordination: while the watchdog daemon owns the
    state files, every MCP tool reloads before reading/mutating so the
    two processes converge on last-writer-wins with tiny conflict windows.

    Args:
        ticker: Ticker symbol.

    Returns:
        The (possibly reloaded) :class:`TickerState`.
    """
    t = store.normalize_ticker(ticker)
    if _watchdog_alive():
        store.refresh_if_stale(t)
    return store.get(t)

SLOT_BY_MODE = {
    "breakout": "breakout",
    "underlying_breakout": "underlying_breakout",
    "put_breakout": "put_breakout",
}


def _now_iso() -> str:
    """Current UTC time as an ISO-8601 string."""
    return datetime.now(UTC).isoformat(timespec="seconds")


def shutdown_flush() -> dict:
    """Flush all dirty tickers to disk (close hook + signal handlers).

    Returns:
        ``{"flushed": [tickers], "bytes": n}`` from the store.
    """
    return store.flush()


@asynccontextmanager
async def _lifespan(server: FastMCP):
    """FastMCP lifespan — flush dirty state on shutdown (D11)."""
    yield
    shutdown_flush()


mcp = FastMCP(
    "turtle-rev",
    version="0.1.0",
    instructions=(
        "Turtle mean-reversion daily state machine (advisory only). "
        "Per-ticker state: bars + oscillator regime + signal candidates + "
        "positions + event log. Daily flow: ingest_bars (RH bars) → run "
        "(candidates, synthetic specs) → agent pulls live RH quotes → "
        "propose → human approval → record_decision. Never places orders; "
        "all synthetic marks must be evaluated against live Robinhood "
        "chain quotes before anything reaches the human."
    ),
    lifespan=_lifespan,
)


# ---------------------------------------------------------------------------
# Ingest (D3)
# ---------------------------------------------------------------------------


@mcp.tool()
def ingest_bars(
    ticker: str,
    interval: Literal["five_minute", "daily"],
    bars: list[dict],
) -> dict:
    """Merge Robinhood bars into a ticker's stored history (D3 queue merge).

    Enqueue RH latest, dequeue oldest: incoming bars replace existing
    timestamps (corrections win), new bars append in order, then the
    front is dequeued until within the window (5m: 20 trading days;
    daily: 250 bars). Memory-only — persist via ``turtle_flush`` or at
    server close.

    Args:
        ticker: Ticker symbol.
        interval: ``"five_minute"`` or ``"daily"``.
        bars: RH wire fields — ``begins_at``, ``open``, ``high``,
            ``low``, ``close``, ``volume`` (plus ``interpolated`` for
            5m bars).

    Returns:
        ``{ticker, interval, bars_in, bars_stored, window, first_ts,
        last_ts}``.
    """
    t = store.normalize_ticker(ticker)
    state = _fresh(t)
    existing = state.five_minute if interval == "five_minute" else state.daily
    merged = merge_bars(
        existing,
        bars,
        interval=interval,
        window_5m_days=state.config.window_5m_days,
        window_daily_bars=state.config.window_daily_bars,
    )
    if interval == "five_minute":
        state.five_minute = merged
    else:
        state.daily = merged
    state.updated_at = _now_iso()
    window = (
        f"{state.config.window_5m_days} trading days"
        if interval == "five_minute"
        else f"{state.config.window_daily_bars} bars"
    )
    store.add_events(
        t,
        [
            {
                "ts": _now_iso(),
                "bar_ts": str(merged.index[-1]) if not merged.empty else None,
                "type": "ingest",
                "detail": {
                    "interval": interval,
                    "bars_in": len(bars),
                    "bars_stored": len(merged),
                    "window": window,
                },
            }
        ],
    )
    store.touch(t)
    return {
        "ticker": t,
        "interval": interval,
        "bars_in": len(bars),
        "bars_stored": len(merged),
        "window": window,
        "first_ts": str(merged.index[0]) if not merged.empty else None,
        "last_ts": str(merged.index[-1]) if not merged.empty else None,
    }


# ---------------------------------------------------------------------------
# Run (D7 — fast, no backtest inside the server)
# ---------------------------------------------------------------------------


def _apply_knobs(state, ticker: str, knobs_t: dict | None, provenance: dict | None, now: str) -> bool:
    """Apply gamma-alignment knobs to a ticker's config (D8).

    Args:
        state: The ticker's state (mutated).
        ticker: Normalized ticker (for the event).
        knobs_t: Knob overrides for this ticker (unknown keys ignored);
            None → no change.
        provenance: Provenance record for the knob read; None → keep.
        now: ISO timestamp for the event.

    Returns:
        True if any known config field changed.
    """
    changed = False
    if knobs_t:
        known = set(TurtleConfig.model_fields)
        updates = {k: v for k, v in knobs_t.items() if k in known}
        if updates:
            before = state.config.model_dump(mode="json")
            # Validate the merged config (model_copy(update=) skips
            # validation — bad knob values must be rejected, not stored).
            new_config = TurtleConfig.model_validate({**before, **updates})
            after = new_config.model_dump(mode="json")
            if before != after:
                state.config = new_config
                changed = True
                store.add_events(
                    ticker,
                    [
                        {
                            "ts": now,
                            "bar_ts": None,
                            "type": "knobs_changed",
                            "detail": {
                                "before": {k: before[k] for k in updates},
                                "after": {k: after[k] for k in updates},
                            },
                        }
                    ],
                )
    if provenance is not None:
        state.config.knobs_provenance = provenance
    return changed


@mcp.tool()
def run(
    tickers: list[str],
    knobs: dict | None = None,
    provenance: dict | None = None,
    listed_expirations: dict | None = None,
) -> dict:
    """Daily read per ticker: signal candidates + exit candidates + changes.

    Fast by design (D7): vectorized features on the stored window plus
    open-position management — milliseconds per ticker, no backtest.
    Candidates are synthetic specs only (labeled ``synthetic_bs``); the
    agent must pull live RH chain quotes before ``propose`` (D5).

    Each ticker is processed independently (D2). Per-ticker failures are
    reported in ``errors`` without affecting the others. Memory-only —
    persist via ``turtle_flush`` or at server close (D11).

    Args:
        tickers: Ticker symbols (each processed independently).
        knobs: Per-ticker knob overrides, e.g. ``{"TSM": {"bound_mult":
            3.5, "osc_span": 36}}`` (gamma alignment; unknown keys
            ignored; a ``knobs_changed`` event fires on change, D8).
        provenance: Provenance record for the knob read (recorded in
            config when given).
        listed_expirations: Per-ticker listed expiration dates for D6
            resolution, e.g. ``{"TSM": ["2026-12-24", "2026-12-31"]}``;
            absent → candidates carry target DTE only.

    Returns:
        ``{"results": {ticker: {...}}, "errors": {ticker: message}}``.
    """
    now = _now_iso()
    results: dict[str, dict] = {}
    errors: dict[str, str] = {}
    seen: set[str] = set()

    for raw in tickers:
        t = store.normalize_ticker(raw)
        if t in seen:
            continue
        seen.add(t)
        try:
            state = _fresh(t)
            knobs_changed = _apply_knobs(
                state, t, (knobs or {}).get(t), provenance, now
            )
            out = evaluate_ticker(
                ticker=t,
                five_minute=state.five_minute,
                daily=state.daily,
                config=state.config,
                positions=state.open_positions,
                slots=state.slots,
                prev_run=state.runs[-1] if state.runs else None,
                listed_expirations=(listed_expirations or {}).get(t),
                knobs_changed=knobs_changed,
                now=now,
            )
            state.market = out.market
            state.oscillator = out.oscillator
            state.regime = out.regime
            state.slots = out.slots
            state.signal_candidates = out.signal_candidates
            state.updated_at = now
            store.add_events(t, out.events)
            store.add_run(t, out.run_entry)
            store.touch(t)
            results[t] = {
                "as_of_bar": out.market["as_of_bar"],
                "spot": out.market["spot"],
                "regime": out.regime,
                "oscillator": out.oscillator,
                "market": out.market,
                "slots": out.slots,
                "signal_candidates": [c.model_dump(mode="json") for c in out.signal_candidates],
                "exit_candidates": out.exit_candidates,
                "changes": out.changes,
                "knobs_changed": knobs_changed,
                "bars": {
                    "five_minute": len(state.five_minute),
                    "daily": len(state.daily),
                },
            }
        except (ValueError, StateSchemaError) as exc:
            # Per-ticker isolation: one bad ticker (insufficient bars,
            # incompatible schema) must not block the others.
            errors[t] = str(exc)

    return {"results": jsonable(results), "errors": errors}


# ---------------------------------------------------------------------------
# Propose (D5) — evaluated against live RH quotes; auto-flush (D13)
# ---------------------------------------------------------------------------

#: D5 warning thresholds (warn, don't block).
WARN_SPREAD_MARK = 0.10
WARN_DIVERGENCE = 0.50
WARN_MIN_OI = 50
WARN_MIN_VOLUME = 10


def _validate_live_quote(quote: LiveQuote, candidate) -> tuple[list[str], list[str]]:
    """Run D5 checks on a live quote against a candidate.

    Args:
        quote: Live RH quote for the candidate's contract.
        candidate: The signal candidate (for the synthetic premium).

    Returns:
        ``(block_reasons, warnings)`` — non-empty ``block_reasons``
        means the proposal must not proceed.
    """
    blocks: list[str] = []
    warnings: list[str] = []
    if quote.tradable is False:
        blocks.append("RH tradability flag is false")
    if quote.bid <= 0 or quote.ask <= 0:
        blocks.append("book closed (bid/ask = 0)")

    if quote.mark > 0:
        spread = (quote.ask - quote.bid) / quote.mark
        if spread > WARN_SPREAD_MARK:
            warnings.append(f"spread/mark {spread:.1%} > {WARN_SPREAD_MARK:.0%}")
    prem = candidate.synthetic.premium_est
    if prem and prem > 0 and quote.mark > 0:
        divergence = abs(quote.mark - prem) / prem
        if divergence > WARN_DIVERGENCE:
            warnings.append(
                f"live mark vs synthetic premium divergence "
                f"{divergence:.1%} > {WARN_DIVERGENCE:.0%}"
            )
    if quote.oi is not None and quote.oi < WARN_MIN_OI:
        warnings.append(f"OI {quote.oi} < {WARN_MIN_OI}")
    if quote.volume is not None and quote.volume < WARN_MIN_VOLUME:
        warnings.append(f"day volume {quote.volume} < {WARN_MIN_VOLUME}")
    return blocks, warnings


@mcp.tool()
def propose(ticker: str, candidate_id: str, live_quote: dict) -> dict:
    """Record a PROPOSED position after live-quote evaluation (D5).

    The agent pulls live Robinhood chain quotes for the candidate spec
    and passes them here. Nothing reaches the human un-evaluated: the
    position carries live pricing plus validation warnings. Blocked when
    untradable or the book is closed (bid/ask = 0); thin OI/volume, wide
    spread, and synthetic-vs-live divergence only warn.

    Auto-flushes this ticker to disk (D13 audit net). Consumes the
    candidate (a second propose of the same id errors).

    Args:
        ticker: Ticker symbol.
        candidate_id: Candidate id emitted by ``run``.
        live_quote: RH quote fields — ``contract_id``, ``mark``,
            ``bid``, ``ask`` (required); ``occ``, ``iv``, ``delta``,
            ``oi``, ``volume``, ``tradable``, ``as_of`` optional.

    Returns:
        The position dict, or ``{"error": ..., "reasons": [...],
        "warnings": [...]}`` when blocked.
    """
    t = store.normalize_ticker(ticker)
    state = _fresh(t)
    candidate = next(
        (c for c in state.signal_candidates if c.id == candidate_id), None
    )
    if candidate is None:
        return {
            "error": f"unknown candidate_id {candidate_id!r} for {t} "
            f"(candidates are replaced each run; re-run first)",
        }

    try:
        quote = LiveQuote.model_validate(live_quote)
    except ValidationError as exc:
        return {"error": f"invalid live_quote: {exc}"}

    blocks, warnings = _validate_live_quote(quote, candidate)
    if blocks:
        return {"error": "blocked", "reasons": blocks, "warnings": warnings}

    now = _now_iso()
    quote.warnings = warnings
    position = Position(
        id=candidate.id,
        ticker=t,
        mode=candidate.sleeve,
        instrument=candidate.instrument,
        type=candidate.type,
        direction=candidate.direction,
        strike=candidate.synthetic.strike,
        dte_target=candidate.target_dte,
        target_expiry=candidate.target_expiry,
        budget=candidate.budget,
        contracts_est=candidate.synthetic.contracts_est,
        entry_ts=candidate.signal_bar,
        entry_spot=candidate.spot,
        adx_entry=candidate.adx,
        sigma_entry=candidate.synthetic.sigma,
        status="proposed",
        synthetic=SyntheticSpec(
            **{
                **candidate.synthetic.model_dump(),
                "mark": candidate.synthetic.premium_est,
            }
        ),
        live=quote,
        created_at=now,
    )
    state.open_positions.append(position)
    # Candidates are consumed by propose (re-proposing errors).
    state.signal_candidates = [
        c for c in state.signal_candidates if c.id != candidate_id
    ]
    slot = SLOT_BY_MODE.get(candidate.sleeve)
    if slot:
        state.slots[slot] = True
    state.updated_at = now
    store.add_events(
        t,
        [
            {
                "ts": now,
                "bar_ts": candidate.signal_bar,
                "type": "proposal",
                "detail": {
                    "position_id": position.id,
                    "candidate_id": candidate.id,
                    "sleeve": candidate.sleeve,
                    "live_mark": quote.mark,
                    "warnings": warnings,
                },
            }
        ],
    )
    store.touch(t)
    store.flush([t])  # D13 audit net
    return jsonable(position.model_dump(mode="json"))


# ---------------------------------------------------------------------------
# record_decision (D10) — human-approved fills; auto-flush (D13)
# ---------------------------------------------------------------------------


@mcp.tool()
def record_decision(
    ticker: str,
    position_id: str,
    decision: Literal["approve", "reject", "close"],
    fill: dict | None = None,
) -> dict:
    """Move a position through its lifecycle with a human-approved decision.

    No auto-trading (AGENTS.md / D10): fills are recorded verbatim from
    live Robinhood quotes — the engine does no math on fills.

    Transitions: ``proposed`` --approve(fill)--> ``open``;
    ``proposed`` --reject--> ``rejected``; ``open`` --close(fill)-->
    ``closed``. ``approve``/``close`` require a fill; reject does not.
    Slots are released on reject/close (when no other active position
    holds the sleeve). Auto-flushes to disk (D13 audit net).

    Args:
        ticker: Ticker symbol.
        position_id: Position id (== candidate id).
        decision: ``"approve"``, ``"reject"``, or ``"close"``.
        fill: Human-approved fill fields — ``premium`` required;
            ``bid``/``ask``/``contracts``/``as_of`` and extra RH wire
            fields recorded verbatim.

    Returns:
        The position dict, or ``{"error": ...}``.
    """
    t = store.normalize_ticker(ticker)
    state = _fresh(t)
    position = next(
        (p for p in state.open_positions if p.id == position_id), None
    )
    if position is None:
        return {"error": f"unknown position_id {position_id!r} for {t}"}

    now = _now_iso()
    events: list[dict] = []

    if decision == "approve":
        if position.status != "proposed":
            return {
                "error": f"cannot approve position in status {position.status!r} "
                f"(must be 'proposed')"
            }
        if fill is None:
            return {"error": "approve requires a fill (live RH quote)"}
        try:
            position.fill = Fill.model_validate(fill)
        except ValidationError as exc:
            return {"error": f"invalid fill: {exc}"}
        position.status = "open"
        events.append(
            {
                "ts": now,
                "bar_ts": None,
                "type": "opened",
                "detail": {"position_id": position.id, "fill": position.fill.model_dump(mode="json")},
            }
        )
    elif decision == "reject":
        if position.status != "proposed":
            return {
                "error": f"cannot reject position in status {position.status!r} "
                f"(must be 'proposed')"
            }
        position.status = "rejected"
    elif decision == "close":
        if position.status != "open":
            return {
                "error": f"cannot close position in status {position.status!r} "
                f"(must be 'open')"
            }
        if fill is None:
            return {"error": "close requires a fill (live RH quote)"}
        try:
            position.fill = Fill.model_validate(fill)
        except ValidationError as exc:
            return {"error": f"invalid fill: {exc}"}
        reason = (
            position.exit_candidate.get("reason")
            if position.exit_candidate
            else "manual"
        )
        position.status = "closed"
        position.exit = {
            "reason": reason,
            "fill": position.fill.model_dump(mode="json"),
            "ts": now,
            "exit_candidate": position.exit_candidate,
        }
        events.append(
            {
                "ts": now,
                "bar_ts": None,
                "type": "closed",
                "detail": {
                    "position_id": position.id,
                    "reason": reason,
                    "fill": position.fill.model_dump(mode="json"),
                },
            }
        )
    else:  # pragma: no cover — Literal guards this
        return {"error": f"unknown decision {decision!r}"}

    events.insert(
        0,
        {
            "ts": now,
            "bar_ts": None,
            "type": "decision",
            "detail": {"position_id": position.id, "decision": decision},
        },
    )

    # Release the sleeve slot on reject/close if no active position holds it.
    if decision in ("reject", "close"):
        slot = SLOT_BY_MODE.get(position.mode)
        if slot:
            still_active = any(
                p.mode == position.mode and p.status in ("proposed", "open")
                for p in state.open_positions
                if p.id != position.id
            )
            if not still_active:
                state.slots[slot] = False

    state.updated_at = now
    store.add_events(t, events)
    store.touch(t)
    store.flush([t])  # D13 audit net
    return jsonable(position.model_dump(mode="json"))


# ---------------------------------------------------------------------------
# Read-only views (served from memory, D11)
# ---------------------------------------------------------------------------


@mcp.tool()
def state(ticker: str | None = None, include_bars: bool = False) -> dict:
    """Read state (memory-first): one ticker's full state, or a summary.

    Args:
        ticker: Ticker symbol for the full state; None → summary of all
            loaded tickers.
        include_bars: Include raw bar series in the single-ticker state
            (off by default — 5m history is large; the agent already has
            the bars from RH).

    Returns:
        Full state dict (one ticker) or ``{"tickers": [summaries]}``.
    """
    if ticker is not None:
        t = store.normalize_ticker(ticker)
        st = _fresh(t)
        payload: dict = {
            "ticker": st.ticker,
            "schema_version": st.schema_version,
            "updated_at": st.updated_at,
            "dirty": store.is_dirty(t),
            "config": st.config.model_dump(mode="json"),
            "market": jsonable(st.market),
            "oscillator": jsonable(st.oscillator),
            "regime": jsonable(st.regime),
            "slots": dict(st.slots),
            "open_positions": [p.model_dump(mode="json") for p in st.open_positions],
            "signal_candidates": [c.model_dump(mode="json") for c in st.signal_candidates],
            "runs": jsonable(st.runs),
            "events": jsonable(st.events),
            "bars": {
                "five_minute": len(st.five_minute),
                "daily": len(st.daily),
                "five_minute_first": str(st.five_minute.index[0]) if not st.five_minute.empty else None,
                "five_minute_last": str(st.five_minute.index[-1]) if not st.five_minute.empty else None,
                "daily_first": str(st.daily.index[0]) if not st.daily.empty else None,
                "daily_last": str(st.daily.index[-1]) if not st.daily.empty else None,
            },
        }
        if include_bars:
            from src.strategy.turtle_rev.store import bars_to_records

            payload["five_minute_bars"] = bars_to_records(st.five_minute)
            payload["daily_bars"] = bars_to_records(st.daily)
        return jsonable(payload)

    summaries = []
    for t in store.loaded_tickers():
        st = _fresh(t)
        by_status: dict[str, int] = {}
        for p in st.open_positions:
            by_status[p.status] = by_status.get(p.status, 0) + 1
        summaries.append(
            {
                "ticker": t,
                "updated_at": st.updated_at,
                "dirty": store.is_dirty(t),
                "spot": st.market.get("spot"),
                "regime": st.regime.get("class"),
                "adx": st.regime.get("adx"),
                "positions": by_status,
                "signal_candidates": len(st.signal_candidates),
                "runs": len(st.runs),
                "events": len(st.events),
                "bars": {
                    "five_minute": len(st.five_minute),
                    "daily": len(st.daily),
                },
            }
        )
    return {"tickers": jsonable(summaries)}


@mcp.tool()
def positions(ticker: str | None = None, status: str | None = None) -> dict:
    """List positions across loaded tickers (memory-first, D11).

    Only tickers loaded this session appear (lazy load). Filter by
    ticker and/or status (``proposed`` / ``open`` / ``rejected`` /
    ``closed``).

    Args:
        ticker: Filter to one ticker; None → all loaded tickers.
        status: Filter to one status; None → all statuses.

    Returns:
        ``{"positions": [position dicts]}``.
    """
    out = []
    targets = (
        [store.normalize_ticker(ticker)] if ticker else store.loaded_tickers()
    )
    for t in targets:
        st = _fresh(t)
        for p in st.open_positions:
            if status and p.status != status:
                continue
            out.append(p.model_dump(mode="json"))
    return {"positions": jsonable(out)}


@mcp.tool()
def events(
    ticker: str | None = None,
    since: str | None = None,
    types: list[str] | None = None,
    limit: int = 100,
) -> dict:
    """Read the append-only event log (memory-first, D11).

    Args:
        ticker: Filter to one ticker; None → all loaded tickers.
        since: ISO timestamp lower bound (inclusive).
        types: Event types to keep (e.g. ``["signal", "proposal"]``);
            None → all types.
        limit: Max events returned (most recent; default 100).

    Returns:
        ``{"events": [event dicts]}``.
    """
    out = []
    targets = (
        [store.normalize_ticker(ticker)] if ticker else store.loaded_tickers()
    )
    for t in targets:
        st = _fresh(t)
        for ev in st.events:
            if since and str(ev.get("ts", "")) < since:
                continue
            if types and ev.get("type") not in types:
                continue
            out.append({"ticker": t, **ev})
    out.sort(key=lambda e: str(e.get("ts", "")))
    return {"events": jsonable(out[-limit:])}


# ---------------------------------------------------------------------------
# Flush (D11 — the daily flow calls this at the end)
# ---------------------------------------------------------------------------


@mcp.tool()
def turtle_flush(tickers: list[str] | None = None) -> dict:
    """Persist dirty tickers to disk (atomic: tmp + os.replace).

    The daily flow calls this at the end so persistence doesn't depend
    on process exit. Default: all dirty tickers.

    Args:
        tickers: Explicit ticker list; None → all dirty.

    Returns:
        ``{"flushed": [tickers], "bytes": total}``.
    """
    return store.flush(tickers)


# ---------------------------------------------------------------------------
# Entry point — stdio + signal-safe shutdown flush
# ---------------------------------------------------------------------------


def _install_signal_handlers() -> None:
    """Flush dirty state on SIGTERM/SIGINT before exit (D11)."""

    def _handler(signum, frame):
        shutdown_flush()
        sys.exit(0)

    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, _handler)


def main() -> None:
    """Run the turtle-rev MCP server over stdio."""
    _install_signal_handlers()
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()