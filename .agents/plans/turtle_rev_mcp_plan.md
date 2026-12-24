# Turtle-Revol MCP Server — Plan

**Status:** implemented 2026-12-24 — engine + StateStore + MCP server +
49 tests green (`tests/test_strategy/test_turtle_daily.py`); validated
against the 2026-12-23 dry run (TSM burst reproduces: spot 349.84,
ADX 19.6 RANGE, v_sigma +2.89, expiry rule → Dec 31). Branch: `turtle-rev`.
**Date:** 2026-12-23/24. Builds on the 2026-12-23 dry run
(`data/turtle_rev/dryrun_2026-12-23/REPORT_2026-12-23.md`).

## Problem statement

The tuned oscillator strategy (turtle_rev v4) currently runs via bash CLIs
between Robinhood MCP calls, forcing context/tool switching in the daily
flow. Wrap the state machine in a local MCP server (FastMCP, stdio) so the
entire daily flow — ingest, signal evaluation, proposals, position tracking —
stays in MCP/codemode. Each ticker gets its **own state machine instance**
persisted as a single JSON file holding **both its `daily` and `five_minute`
bar series as attributes**, open positions, and an append-only event/change
log. The daily path must stay fast (no backtest inside the server).

## Decisions locked (from review 2026-12-23)

| # | Decision |
|---|---|
| D1 | Bars live **inside** each per-ticker state JSON as two attributes: `daily`, `five_minute`. No side CSV store. |
| D2 | **Per-ticker state machines** — one state file per ticker; slots/cooldowns/positions are per-ticker. `run` may take several tickers but processes each independently. |
| D3 | Ingest semantics (resolved): **enqueue RH latest, dequeue oldest** — bounded-queue merge. Pulled bars replace existing timestamps (corrections win), new bars append in ts order, then dequeue from the front until within the window (5m: 20 trading days; daily: 250 bars). No special-case tail handling; state always ends with RH's newest completed bar. |
| D4 | Windows (confirmed): `five_minute` = **20 trading days** (~1,560 bars; feature min is 201, converged). `daily` = **250 bars** — NOT 20: Wilder ADX(14) needs ~29 daily bars before the first valid value; 20 daily bars → all-NaN ADX → burst gate (`ADX<20`) never passes → burst sleeve dead. |
| D5 | **RH evaluation before proposal:** `run` emits `signal_candidates` (synthetic specs only); the agent pulls live RH chain quotes; `propose` records a PROPOSED position only after live-quote evaluation. Nothing reaches the human un-evaluated. Thresholds (confirmed): warn (don't block) if spread/mark > 10%, \|live mark − synthetic premium\|/synthetic > 50%, OI < 50, or day volume < 10; block if untradable or book closed (bid/ask = 0). |
| D6 | **2 DTE expiry rule:** target expiry = first listed expiration **strictly after the next trading day** (next trading day discovered on demand — D12). Dec 23 example: next td = Dec 24 → first expiry after that = Dec 31. Breakout (30 DTE) keeps nearest-listed ≥ target DTE (default, unchanged from dry run). |
| D7 | Backtest context is a **separate concern** — not in this server. `run` must be fast: vectorized features on ≤1,560 bars + open-position management. Milliseconds per ticker. |
| D8 | Knobs passed via `run(knobs=..., provenance=...)`; recorded in state; `knobs_changed` event on change. |
| D9 | Exposure: default **codemode** (called from codemode scripts, like the RH flow today). |
| D10 | No auto-trading (AGENTS.md): positions move proposed → open/closed only via `record_decision` with human-approved fills from live RH quotes. Exit triggers surface as `exit_candidates` (synthetic marks) + agent fetches live marks before recommending to the human. |
| D11 | **Memory-first persistence:** state objects live in the server's memory (loaded lazily per ticker from disk at startup); tool calls mutate in memory — no per-call disk I/O. Disk persist happens at **close** (lifespan shutdown + SIGTERM/SIGINT), via an explicit `turtle_flush` tool, and after audit-critical mutations (D13). Atomic writes (tmp + `os.replace`); only dirty tickers written. Single-writer assumption: one active session per project (concurrent servers would last-writer-wins clobber). |
| D12 | **No static holiday table (resolved):** "next trading day" discovered on demand when the 2 DTE expiry rule needs it — codemode pulls SPY daily bars D+1..D+3 from RH; first date with bars = next trading day. Engine accepts an optional `next_trading_day` hint; absent → today+1 skipping weekends. One cheap historicals call, only when a 2 DTE candidate needs resolution. |
| D13 | **Audit-flush safety net (resolved):** auto-flush after `propose` and `record_decision` only (≤2 extra writes per daily flow); `run`/`ingest` stay memory-only per D11. Protects the decision audit trail against the crash window. |

## Architecture

```
┌────────────────────────── agent session (codemode) ──────────────────────────┐
│                                                                               │
│  robinhood MCP (remote, existing)          turtle-rev MCP server (NEW)        │
│  ┌──────────────────────────┐              ┌───────────────────────────────┐  │
│  │ get_equity_historicals   │  bars JSON   │ src/mcp/turtle_server.py      │  │
│  │   (5m, day)              │ ───────────▶ │  thin FastMCP (stdio)         │  │
│  │ get_option_chains/       │              │        │ mutates in memory    │  │
│  │   instruments/quotes     │  live quotes │        ▼                      │  │
│  │   (gamma align, fills)   │ ───────────▶ │  StateStore — dict[ticker,    │  │
│  └──────────────────────────┘              │  TickerState] in memory,      │  │
│            │                               │  bars as DataFrames, dirty    │  │
│            │ proposals/recommendations     │  set tracked                  │  │
│            ▼ (with live RH numbers)        │        │                      │  │
│  ┌─────────────────────┐                   │        ▼                      │  │
│  │ human — per-trade   │                   │  src/strategy/turtle_rev/     │  │
│  │ approval (AGENTS.md)│                   │  daily.py — pure engine       │  │
│  └─────────────────────┘                   └────────┬──────────────────────┘  │
│                                                     │ flush at close/SIGTERM/ │
│                                                     │ turtle_flush (atomic)   │
│                                                     ▼                         │
│                                      data/turtle_rev/state/<T>.json           │
│                                      (bars + positions + events, one file     │
│                                       per ticker — serialization of memory)   │
```

Registration: `.pi/mcp.json` →
`{"mcpServers": {"turtle-rev": {"command": ".venv/bin/python", "args": ["-m", "src.mcp.turtle_server"]}}}`
(project root derived from `__file__`, not cwd). fastmcp 4.2.9 already in deps.

## State lifecycle — memory-first, persist at close (D11)

```
server start ──▶ (lazy) load data/turtle_rev/state/<T>.json per ticker on first
│                 touch ──▶ TickerState object (bars as DataFrames)
│
├─ tool call ──▶ mutate in-memory object; mark ticker dirty   (no disk I/O)
│
├─ propose / record_decision ──▶ mutate + auto-flush that ticker (D13 audit net)
│
├─ turtle_flush ──▶ serialize dirty tickers, atomic write (tmp + os.replace)
│
└─ close: FastMCP lifespan shutdown + SIGTERM/SIGINT handler
          ──▶ flush all dirty tickers before exit
```

- **Lazy load / dirty set:** startup parses nothing; first touch of a ticker
  loads its file (missing → fresh state). Flush writes only dirty tickers.
- **Atomic writes:** serialize to `<T>.json.tmp` then `os.replace` — a crash
  mid-write can never corrupt the state file.
- **Crash window:** mutations since the last flush are lost on SIGKILL/power
  loss. Bars/candidates are recoverable (re-ingest + re-run from RH MCP);
  recorded decisions are the loss risk (audit trail) — see Q5 for the
  proposed safety net.
- **Single-writer assumption:** one active pi session per project. Two
  concurrent server processes would each hold memory state and clobber at
  flush (same as per-call writes, but coarser). Documented, not locked.
- **Schema:** on load, `schema_version` mismatch → migrate or refuse with a
  clear error (never silently discard).

## Unit operations

| Block | Input | Output | Transform |
|---|---|---|---|
| `ingest_bars` | ticker, interval (`five_minute`\|`daily`), bars[] (RH wire fields) | state JSON updated; `ingest` event | D3: drop last point → dedupe-append by `begins_at` → trim to window (D4); flag `interpolated` bars |
| `run` (per ticker) | state (bars, positions, config), knobs?+provenance?, listed_expirations?, next_trading_day? | state updated; `signal_candidates[]`, `exit_candidates[]`, `changes{}`; events | features(5m) → ADX(daily, mapped) → signal scan on last bar → manage open positions vs new bars → expiry resolution (D6, hint per D12) → diff vs previous run snapshot |
| `propose` | ticker, candidate_id, live_quote (RH: contract id, occ, mark, bid/ask, IV, delta, OI, volume) | PROPOSED position (live pricing + validation warnings); `proposal` event | D5 checks: tradable, book open (bid/ask>0), spread/mark, \|live mark − synthetic premium\| divergence, OI/volume floors — warnings don't block, they surface |
| `record_decision` | ticker, position_id, decision (`approve`\|`reject`\|`close`), fill? | position status update; `decision`/`opened`/`closed` event | fills recorded verbatim (live RH); no engine math on fills |
| `state` | ticker? | full state (one) or summary (all) | read-only, served from memory |
| `positions` | ticker?, status? | positions across tickers | read-only |
| `events` | ticker?, since?, types?, limit? | event log | read-only |
| `turtle_flush` | tickers? (default: all dirty) | `{flushed: [tickers], bytes}` | explicit persist — the daily flow calls it at the end so persistence doesn't depend on process exit |

All mutating tools operate on in-memory `TickerState` objects; disk I/O
happens only at flush points (D11).

Engine internals (`daily.py`), all reusing existing validated code:
- `compute_oscillator_features` (features.py) with `ema_span=osc_span`, `bound_mult`
- `compute_adx` (features.py) + `_map_adx_to_index` (from `__main__.py` — promote to a shared util)
- rolling-RV sigma (same formula as `run_osc_backtest`) for **synthetic marks only**
- sleeve/slot logic mirrors `run_osc_backtest` entries/exits: burst (ADX<20,
  within band, cooldown 12 bars, 2 DTE, \|Δ\|≈0.40), breakout (consec≥2, 30 DTE,
  \|Δ\|≈0.30), underlying_breakout (above 20d high), put_breakout (below 10d low);
  exits: tp +70%, hard_sl −50%, bo_failed (band re-entry), cap (390 bars), expiry date
- signal → candidate spec: sleeve, direction, type, target delta, target DTE,
  **resolved target expiry (D6)**, synthetic strike/premium/contracts hint — labeled synthetic

## State JSON — `data/turtle_rev/state/<TICKER>.json`

```jsonc
{
  "ticker": "TSM", "schema_version": 1, "updated_at": "...",
  "config": {
    "bound_mult": 3.5, "osc_span": 36, "adx_range_max": 20,
    "range_dte": 2, "breakout_dte": 30, "range_delta": 0.40, "breakout_delta": 0.30,
    "burst_budget": 2000, "breakout_budget": 5000,
    "underlying_breakout_budget": 750, "put_breakout_budget": 750,
    "burst_cooldown": 12, "hedge_cap": 390, "opt_tp": 0.70, "hard_sl": 0.50,
    "window_5m_days": 20, "window_daily_bars": 250,
    "knobs_provenance": {"source": "gamma_alignment", "at": "...", "read": {...}}
  },
  "market":    {"spot": 349.84, "as_of_bar": "...", "session": {...}},
  "oscillator": {"y":..., "yo":..., "sigma_yo":..., "bound":..., "v":...,
                 "sig_v":..., "v_sigma":..., "burst":..., "consec_outside":..., "outside":...},
  "regime":    {"adx": 19.6, "adx_date": "2026-12-23", "class": "RANGE",
                "prev_class": "RANGE", "flipped": false},
  "slots":     {"burst": false, "breakout": false, "underlying_breakout": false,
                "put_breakout": false, "hedge": false},
  "cooldowns": {"burst_last_entry_ts": null},
  "open_positions": [
    {"id": "TSM-20261223T2055Z-burst-call", "mode": "burst", "type": "call",
     "strike": 352.5, "dte_target": 2, "target_expiry": "2026-12-31",
     "contracts_est": 13, "budget": 2000, "entry_ts": "...", "entry_spot": 349.84,
     "adx_entry": 19.6, "sigma_entry": 0.44, "status": "proposed",
     "synthetic": {"premium_est": 1.44, "mark": 1.52, "as_of_bar": "..."},
     "live": {"contract_id": "...", "occ": "TSM261231C00352500", "mark": 5.32,
              "bid": 4.75, "ask": 5.90, "iv": 0.289, "delta": 0.474, "oi": 561,
              "volume": 0, "as_of": "...", "warnings": []},
     "fill": null, "exit": null}
  ],
  "events": [
    {"ts": "...", "bar_ts": "...", "type": "signal|proposal|decision|opened|closed|
      exit_candidate|knobs_changed|regime_flip|cooldown_set|ingest", "detail": {...}}
  ],
  "runs": [ {"generated_at": "...", "as_of_bar": "...", "spot":..., "regime":...,
             "yo_over_bound":..., "v_sigma":..., "signals":..., "changes":...} ],
  "daily":       [{"begins_at": "...", "open":..., "high":..., "low":...,
                   "close":..., "volume":...}],
  "five_minute": [{"begins_at": "...", "open":..., "high":..., "low":...,
                   "close":..., "volume":..., "interpolated": false}]
}
```

- `runs` capped at 60 (etf-regime convention); `events` capped at 1,000.
- `changes{}` per run vs previous: `{regime_flip, new_signals[], slots_changed[],
  knobs_changed, positions_status_changed[], cooldown_expired}`.
- This file format is the **serialization of the in-memory `TickerState`**
  (bars held as DataFrames in memory, list-of-objects on disk); written only
  at flush points (D11).

## Position lifecycle

```
run ──signal──▶ signal_candidate (synthetic spec + resolved expiry D6)
      agent pulls live RH quotes for the spec
propose(live_quote) ──evaluated──▶ PROPOSED (live pricing + warnings) ──▶ human
human approves ──▶ record_decision(approve, fill from live RH) ──▶ OPEN
run (each run) ──synthetic exit trigger──▶ exit_candidate ──▶ agent pulls live
      marks ──▶ human ──▶ record_decision(close, fill) ──▶ CLOSED
human rejects ──▶ record_decision(reject) ──▶ REJECTED
```

## Daily flow (all MCP, no bash)

1. **Ingest** (codemode): RH `get_equity_historicals` 5m (window from last
   stored bar − 1d) + daily (~20d) → `turtle-rev.ingest_bars` per ticker.
2. **Gamma alignment** (codemode): RH chains/quotes ATM±3% → knobs + provenance
   (mapping rules from the dry run report; calibration still open).
3. **Run**: `turtle-rev.run(tickers, knobs, listed_expirations)` → reads,
   candidates (2 DTE burst candidates carry target-DTE spec + expiry rule),
   exit candidates, changes.
4. **Evaluate + propose** (codemode): for each candidate — if 2 DTE: discover
   next trading day via RH (SPY daily bars D+1..D+3; first date with bars =
   next td — D12) → target expiry = first listed expiry strictly after it;
   RH chain → contract (\|Δ\|≈target, listed expiry) → live quote →
   `propose` (auto-flushes — D13). Present PROPOSED (with live numbers) to human.
5. **Decide**: human per-trade approval → `record_decision(approve, fill)`.
6. **Manage**: next run re-evaluates open positions; exit candidates → live
   marks → human → `record_decision(close, fill)`.

## Tests (tests/test_strategy/test_turtle_daily.py)

- ingest: D3 queue semantics — enqueue-latest/dequeue-oldest trim at window
  bounds, correction-replace on overlapping ts, gap case, interpolated flags
- expiry rule D6: weekday edges (Dec 23 → Dec 31; Friday run) +
  next_trading_day hint handling (holiday discovery is agent-side per D12)
- run: candidate emitted on burst/breakout conditions (fixture bars from dry-run CSVs);
  ADX gate blocks burst (NaN/trend); cooldown; slot exclusivity; changes diff
- propose: validation warnings (zero book, divergence, thin OI); state transitions
- record_decision: lifecycle transitions + events appended
- StateStore: lazy load, dirty tracking, flush writes only dirty tickers,
  atomic write (tmp+replace), shutdown flush hook, schema_version guard
- speed: run < 100ms per ticker on 1,560 bars in-memory (smoke assertion)

## Resolved questions (review 2026-12-24)

1. **Q1 — ingest:** enqueue RH latest, dequeue oldest (bounded-queue merge;
   corrections replace overlapping ts). → **D3**.
2. **Q2 — daily window:** 250 daily bars confirmed; 5m stays 20 trading days. → **D4**.
3. **Q3 — validation thresholds:** proposed defaults accepted. → **D5**.
4. **Q4 — holidays:** no static table; discover next trading day on demand via
   RH market data when the 2 DTE rule needs it. → **D12**.
5. **Q5 — audit flush:** safety net accepted — auto-flush after `propose` +
   `record_decision` only. → **D13**.