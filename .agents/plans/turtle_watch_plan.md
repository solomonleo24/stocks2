# Turtle Background Watcher + Escalation — Plan

**Status:** implemented 2026-12-24 — watchdog + RH MCP client +
watchlist + store/MCP coordination + Pi extension; 20 new tests green
(`tests/test_strategy/test_turtle_watchdog.py`); live smoke test on SPY
ingested the Dec-24 half-day session (42 bars, one at a time) through the
real Robinhood MCP with zero false triggers. Extension loads clean under
Node TS stripping; needs a Pi restart (`/reload`) to activate.
**Builds on:** `turtle_rev_mcp_plan.md` (engine + StateStore + MCP server,
implemented 2026-12-24) and the `turtle` skill's live MCP lane.

## Problem statement

The `turtle_rev` 5m state machine only runs when Pi manually drives the
per-bar field loop inside a session. We need it running unattended on a
5-minute timer during market hours across a multi-ticker watchlist, so
that when a trigger fires (signal candidate, exit candidate, regime flip,
slot/position change) the event **escalates into the main Pi session**,
where the agent evaluates it with live RH quotes, proposes, and — after
explicit human per-trade approval — acts via the Robinhood MCP.

## Decisions locked (from review 2026-12-27)

| # | Decision |
|---|---|
| W1 | **RH access from the daemon is programmatic MCP**: `mcp` Python SDK (2.3.0, already in venv) as a streamable-HTTP client to `https://agent.robinhood.com/mcp/trading`. Bearer token read from `~/.pi/agent/mcp-auth.json` — **read-only**; refresh only when near expiry; on 401 reload the file (Pi may have refreshed it itself) and retry once. Never write the auth file. |
| W2 | **State handoff = disk JSON.** The watchdog is the **sole writer** of `data/turtle_rev/state/<TICKER>.json` while it runs (resolves turtle_rev D11's single-writer assumption). It flushes every tick. The MCP lane reloads state from disk (mtime check) when the watchdog pidfile is alive, so `propose`/`record_decision` operate on fresh state. |
| W3 | **Escalation = FlagFile + `pi.sendUserMessage`.** Trigger fires → watchdog writes `data/turtle_rev/flags/<ts>_<TICKER>_<type>.json` and flushes state. The Pi extension (`.pi/extensions/turtle-watch/`) watches the flags dir and calls `pi.sendUserMessage(..., { deliverAs: "followUp", triggerTurn: true })` — idle session starts a turn immediately; streaming session queues it. |
| W4 | **Dedupe.** Candidate IDs are already deduped by `evaluate_ticker`'s `new_signals` (vs prior IDs); the watchdog additionally records last-flagged IDs per ticker in state. Consumed FlagFiles move to `flags/consumed/`. A trigger that was flagged once never re-flags. |
| W5 | **Watchlist auto-feeds, human-editable.** `data/turtle_rev/watchlist.json` is populated by a `/turtle-watch sync` command that runs the stock-screen passers through the RV floor + RVOL gate (turtle skill steps 2/2b) and writes survivors. The JSON is plain and hand-editable (add/remove tickers anytime); the daemon honors edits on the next tick (re-reads the file each loop). |
| W6 | **Pre-gates in the daemon.** Watchlist membership alone is not enough — the watchdog re-checks RV floor + RVOL gate per ticker per session and **pauses** tickers that fail (logs the reason, skips evaluation) so compute is not wasted on tickers that won't trigger. Gates run off cached daily data (no per-tick fetch); re-checked at session start and on watchlist change. |
| W7 | **Control surface = extension commands.** `/turtle-watch start｜stop｜status｜sync｜add <T>｜rm <T>`. `start` spawns the daemon under `caffeinate -i` (idle-sleep prevention while the child runs); pidfile/lockfile makes a second Pi session **attach** (watch flags only) instead of respawning. |
| W8 | **Market hours + catch-up.** Loop ticks every 5 min during RTH (ET, `zoneinfo`). Outside RTH: sleep until next open. On wake or gap > 1 bar: backfill missed 5m bars from RH historicals, **one bar at a time** through ingest (never batch — skill rule). Warmup thresholds unchanged: ≥201 5m bars, 250 daily bars (else regime UNKNOWN / run error — backfill first). |
| W9 | **Safety caps.** Max flags per ticker per hour (default 6) and per day (default 30); excess triggers are logged to state but not flagged. Per-tick work is bounded: ≤1 new bar + 1 `evaluate_ticker` per ticker (milliseconds, D7). |
| W10 | **Daemon failure is non-crash-looping.** Unrecoverable RH auth failure (token dead even after reload) or repeated RH errors → watchdog stops, writes `flags/daemon_error.json` marker, extension surfaces it to the agent **once** via `sendUserMessage`, then waits for `/turtle-watch start`. |
| W11 | **Advisory gate preserved (AGENTS.md).** Escalation wakes the agent to *analyze and propose*; nothing executes without the human's explicit per-trade approval. Order placement (if approved) goes through the RH MCP `place_*` tools with the in-app second gate. All pricing shown to the human comes from live RH chain quotes — never the daemon's synthetic marks. |

## Architecture

```
 ┌─ Pi main session ────────────────────────────────────────────────────┐
 │  .pi/extensions/turtle-watch/index.ts                                │
 │   • session_start → pidfile check → spawn watchdog (or attach)       │
 │       spawn: caffeinate -i .venv/bin/python \                        │
 │              -m src.strategy.turtle_rev.watchdog                     │
 │   • /turtle-watch start|stop|status|sync|add|rm                      │
 │   • watch data/turtle_rev/flags/ → on FlagFile:                      │
 │       pi.sendUserMessage("🐢 TURTLE FLAG ...",                       │
 │           {deliverAs:"followUp", triggerTurn:true})                  │
 │   • daemon_error marker → surface once                               │
 └───────────────┬──────────────────────────────────────────────────────┘
                 │ FlagFile (JSON)                 │ commands
                 ▼                                 ▼
 ┌─ Watchdog daemon ────────────────────────────────────────────────────┐
 │  src/strategy/turtle_rev/watchdog.py                                 │
 │                                                                      │
 │  loop (5m, RTH/ET):                                                  │
 │   1. read watchlist.json (honors human edits)                        │
 │   2. per ticker: pre-gate (RV floor + RVOL gate, cached data)        │
 │      └ fail → pause ticker, log reason, skip                         │
 │   3. RH MCP client (mcp SDK, bearer from mcp-auth.json, read-only)   │
 │      → get_equity_historicals five_minute → newest bar(s)            │
 │   4. catch-up: gap/warmup → backfill, ONE bar at a time              │
 │   5. ingest_bars semantics (merge_bars, bounded queue D3)            │
 │   6. evaluate_ticker → DailyRead                                     │
 │   7. trigger check + dedupe (W4) + caps (W9)                         │
 │      └ fire → flush state JSON (sole writer, W2)                     │
 │               → write FlagFile                                       │
 └──────────────────────────────────────────────────────────────────────┘
                 │ FlagFile + state JSON (handoff, W2)
                 ▼
 ┌─ Escalation → main agent ────────────────────────────────────────────┐
 │  1. read FlagFile + state (MCP reloads from disk, W2)                │
 │  2. RH MCP: live quote + chain quotes (never synthetic marks, W11)   │
 │  3. turtle_rev.propose (live quote required)                         │
 │  4. present → human explicit per-trade approval                      │
 │  5. record_decision w/ approved fills → RH MCP order if approved     │
 │  6. move FlagFile → flags/consumed/                                  │
 └──────────────────────────────────────────────────────────────────────┘
```

## Unit operations

| Block | Input | Output | Transform |
|---|---|---|---|
| `watchlist_sync` (ext cmd `/turtle-watch sync`) | screen passers (stock-screen skill) + RV floor/RVOL gate verdicts | `watchlist.json` (survivors + gate provenance) | run gates over passers, write plain editable JSON |
| `watchdog_main` | CLI args (`--tickers` override optional), config | running daemon | load config, market-hours clock, per-tick loop |
| `rh_mcp_client` | Bearer token (from `mcp-auth.json`, read-only) | RH tool results (bars, quotes) | streamable-HTTP MCP session; refresh-near-expiry; reload-on-401 |
| `pre_gate` | ticker, cached daily OHLCV | `pass` / `pause(reason)` | RV floor + RVOL gate percentiles (turtle skill steps 2/2b logic, reused) |
| `bar_catchup` | ticker, last state timestamp | list of missing `BarRecord`s | RH historicals since last bar; chunked; one-bar-at-a-time downstream |
| `ingest_one` | `BarRecord`, `TickerState` | updated `TickerState` | `merge_bars` bounded-queue merge (D3 semantics), no batching |
| `evaluate` | `TickerState` | `DailyRead` (candidates, exit candidates, changes) | `daily.evaluate_ticker` — the same pure engine the MCP server uses |
| `trigger_filter` | `DailyRead`, state event log, last-flagged IDs | list of new triggers (deduped, capped) | `new_signals`/`exit_candidates`/`regime_flip`/`slots_changed`/`positions_status_changed`; dedupe W4; caps W9 |
| `flag_write` | trigger + payload | `FlagFile` JSON on disk | atomic write (tmp + replace, like store); flush state first |
| `flag_watch` (extension) | flags dir | `sendUserMessage` call | fs.watch/poll; new FlagFile → escalate; consumed/ ignored; daemon_error surfaced once |
| `state_reload` (MCP server tweak) | state file mtime vs memory | fresh `TickerState` | when watchdog pidfile alive, `store.get()` reloads from disk if newer |
| `escalation_flow` (agent behavior) | FlagFile | proposal / approval request / record_decision | skill flow steps 4 + D5/D10/D13; human approval gate (W11) |

## Data structures

| Name | Shape | Location |
|---|---|---|
| `Watchlist` | `{tickers: [{ticker, added_at, source: "sync"\|"manual", gate: {rv_floor: str, rvol_gate: str, checked_at}}]}` | `data/turtle_rev/watchlist.json` (hand-editable) |
| `FlagFile` | `{flag_id, created_at, ticker, trigger, payload, state_path, dedupe_key}` | `data/turtle_rev/flags/` → `flags/consumed/` |
| `TickerState` | existing (bars, positions, event log) + `last_flagged_ids`, `paused` fields | `data/turtle_rev/state/<TICKER>.json` |
| `DaemonStatus` | `{pid, started_at, tickers, last_tick, flags_today}` | `data/turtle_rev/watchdog.pid` + `status.json` |

## Testing sketch

- `pre_gate`, `trigger_filter` (dedupe/caps), `bar_catchup` chunking: pure
  functions, unit-tested (`tests/test_strategy/test_turtle_watchdog.py`).
- `rh_mcp_client` token handling: fake auth file, mock 401 → reload path.
- Watchdog loop: fake RH client + temp state dir, one-bar-at-a-time
  assertion (batching raises), flag-on-trigger, no-flag-on-dedupe.
- Extension: manual — `/turtle-watch start`, inject a fake FlagFile,
  confirm the session wakes and the agent runs the escalation flow.
- End-to-end dry run: one ticker, sim bars, verify FlagFile → wake →
  propose (live quote) → approval gate.

## Out of scope (v1)

- Auto order placement (W11 — human approval always).
- Watchlist auto-rotation mid-session (sync is on-demand via command).
- Non-RTH sessions (overnight/24h bars) — RTH only.
- Replacing the MCP lane: `turtle-rev` MCP server stays for
  propose/record_decision/audit; the watchdog only adds the background
  driver + flag handoff.