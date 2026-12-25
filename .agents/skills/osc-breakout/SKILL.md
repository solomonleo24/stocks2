---
name: osc-breakout
description: "Oscillator breakout finder (turtle_rev) — a displacement oscillator (ln EMA30 vs ln SMA200, detrended ±3σ bounds) gated by daily ADX (>= 30 trend) into breakout sleeves (30 DTE options, underlying stock, puts). Runs as a 5m state machine via MCP, as a background watchdog that escalates triggers to the main agent, and as a backtest CLI. Use for intraday oscillator reads, watchlist screening (RV floor + RVOL gate), running the background watcher, or backtesting. The former burst / range mean-reversion sleeve was removed 2026-06-26 — it did not survive realistic pricing."
---

# Osc-Breakout Skill — Oscillator Mean-Reversion + Breakout Hybrid

**Thesis:** price displaces from its drift anchor; on trend tape
(high ADX), displacements extend — join the move with leverage (the
**breakout** sleeves: 30 DTE options, underlying stock, puts). One
oscillator, breakout expressions only, synthetic specs always re-priced
against live Robinhood chains before anything reaches a human.

**History:** the system originally ran a second, regime-separated
**burst** sleeve (range tape, ADX < 20, ~2 DTE credit spreads betting
on snap-back). It was **removed 2026-06-26** — it did not make money:
realistic pricing flipped it negative (+37% → −3.5% on the SPY
2026-02→12 window) and no permutation pass ever cleared p<0.05. The
state schema moved to v2 (burst slot / cooldowns / burst config keys
stripped on load). Do not resurrect it without a fresh validation cycle.

This is the `turtle_rev` strategy (`src/strategy/turtle_rev/`) — the
tuned v4 oscillator hybrid. It is **not** the classic Donchian Turtle
system; that survives only as the legacy read below (and its RV floor /
RVOL gate are the hard pre-screens for this skill's universe).

**Plan / design docs:** `.agents/plans/turtle_rev_mcp_plan.md` (state
machine), `.agents/plans/turtle_watch_plan.md` (background watchdog),
`.agents/plans/turtle_skill_plan.md` (legacy classic lane).

## The oscillator (v4 validated config)

All features are backward-looking on 5m bars; the signal at bar *t*'s
close acts at *t*'s close (MOC management). Source:
`src/strategy/turtle_rev/features.py`.

| Feature | Definition |
|---|---|
| `s` | ln(EMA 30) of close — position |
| `rest` | ln(SMA 200) of close — drift anchor |
| `y` | `s − rest` — displacement from rest |
| `yo` | `y − rolling_mean(y, 156)` — detrended oscillation (~2 trading days) |
| `v` | `y.diff()` — raw, trend-inclusive velocity (detrending kills edge) |
| bound | `±3·σ_yo`, σ_yo = rolling std of `y` over 156 bars |
| breakout | ≥ 2 consecutive closes outside the bound |
| regime | Wilder ADX(14) on **daily** bars, mapped onto the 5m timeline (ffilled) — RANGE/TREND classification boundary at ADX 20; breakout entries gate on ADX >= 30 |

## Regime-separated sleeves

`TurtleConfig` (`src/strategy/turtle_rev/models.py`) — breakout sleeves
only (burst sleeve removed 2026-06-26). The ADX gate separates trend
from range tape; the breakout sleeves only fire on trend tape.

| Sleeve | Regime gate | Instrument | Target DTE | Delta | Budget | Notes |
|---|---|---|---|---|---|---|
| `breakout` | ADX ≥ 30 | option | 30 (breakout_dte) | 0.30 | $5,000 | −15% trail below peak mark; no band-reentry exit |
| `underlying_breakout` | trend | stock | — | — | $750 | direct underlying expression |
| `put_breakout` | trend (down) | put option | ≥ target | — | $750 | downside breakout |

**Risk controls:** take profit at +70% of premium (`opt_tp=0.70`), hard
stop at −50% (`hard_sl=0.50`), breakout trailing stop −15%
(`breakout_trail`), hedge cap $390. Exits: TP / trail / hard SL /
band-reentry (`bo_failed`, `cap` — underlying stock only) / expiry date.

**Expiry rule (D6):** option sleeves target the nearest listed
expiration ≥ target DTE.

**Synthetic marks (D5):** candidates carry rolling-RV Black-Scholes
specs (VRP=0) labeled `synthetic_bs` — **optimistic by construction**.
Nothing reaches the human un-evaluated: the agent must pull live RH
chain quotes before `propose`. Warn (don't block) on spread/mark > 10%,
|live − synthetic|/synthetic > 50%, OI < 50, day volume < 10; block on
untradable or closed book.

## Hard gates — RV floor + RVOL gate (universe pre-screen)

Both gates are percentile-relative per name (absolute vol/volume
thresholds don't transfer across tickers) and run off cached daily
data. They gate **this skill's universe** — the classic read and the
watchdog both honor them.

```bash
.venv/bin/python -m src.strategy.turtle.rv_floor --tickers AAPL,MSFT,GOOGL,META
.venv/bin/python -m src.strategy.turtle.rvol_gate --tickers MP,HSAI,GNRC,BILI
```

- **RV floor** (`src/strategy/turtle/rv_floor.py`): drops any name whose
  current rv20 is below the 33rd percentile of its own trailing-1y rv20
  distribution. Fewer than 120 valid observations → `insufficient`.
  Rationale (notebook §13/14): low-vol grind days ran 37% WR vs 50% on
  vol-floor days — dead tape structurally cannot pay the oscillator's
  premium.
- **RVOL gate** (`src/strategy/turtle/rvol_gate.py`): same percentile
  logic on RVOL20 (today's volume ÷ prior-20-day average, shifted).
  Breakout moves on dead volume fade — the right-tail thesis needs
  participation.
- **Earnings blackout** (`src/strategy/turtle/earnings_gate.py`, added
  2026-12-24): blacklists both sides of a report — upcoming earnings
  within 3 trading days, and names that just reported (blacklisted until
  3 trading days after). Uses live RH `get_earnings_results` (async,
  read-only MCP), not cached SQLite. The RH scan's forward-side filter
  is a calendar-day approximation; this gate is the authoritative
  trading-day check. `--blackout-days N --json`; tunable: 3/side.
- Tunables mirror: `--pctile 33 --lookback 252 --min-obs 120 --window 20
  --no-fetch --json`.
- A dropped name may still be run on explicit human instruction — the
  gates are screens, not compliance gates.

**RH scan feeders** (Robinhood MCP `run_scan`): **"Turtle Universe"**
(scan_id `23efb4ff-9454-4a03-8c1d-52f7e893e9eb` — SPY + >$1T market cap
top ~10 + >5M-share/day ETFs) and **"Turtle RVOL 15D"** (scan_id
`f6e1dbf4-a4c0-4512-bffe-8c4b7245191e` — stock-only feeder sorted by
15D RVOL; the gate itself uses 20). See
`.agents/plans/turtle_skill_plan.md` for the full universe workflow.

**Turtle RVOL 15D entry filters** (added 2026-12-24, config version 2 —
the breakout candidate screen, beyond the RV floor/RVOL gate):

| Filter | Expression | Rule |
|---|---|---|
| Earnings blackout | `abs(daysFromNow(fundamental.earningsYmd) - 2) > 5` | keep only if the next report is >7 calendar days out (≈ next 3 trading days, holiday-safe) or the stored date is >3 days stale. Calendar approximation — the `earnings_gate` CLI is the authoritative trading-day check, and RH rolls most names to the next quarter immediately after reporting, so the "just reported" side needs the gate. |
| Bull regime | `closeEma(30, candlePeriod="1d") >= closeEma(200, candlePeriod="1d")` | EMA30 < EMA200 = bear regime — no oscillator entries. (Note: the oscillator's own anchor is SMA200; this scan gate uses EMA200 per the 2026-12-24 spec.) |
| IV rank band | `ivRank >= 0.2 && ivRank <= 0.8` | IV around its historical average — not significantly elevated (premium already paid) and not significantly compressed (dead tape). `ivRank` is 0–1 on the wire despite the catalog's "0–100%" label. |

The `abs(x−2) > 5` form is required: the expression language rejects two
function calls under `||` ("non-light values"), and `update_scan_filters`
accepts enum filters only — expression filters must go through
`create_scan` with the scan_id (appends a config version; sorting/columns
survive). Verify any expression change with `preview_scan` first.

## Lane 1 — Live MCP state machine (`turtle-rev`)

The `turtle-rev` MCP server (`src/mcp/turtle_server.py`, stdio) runs the
per-ticker state machine: bars + oscillator regime + candidates +
positions + append-only event log, persisted per ticker at
`data/turtle_rev/state/<TICKER>.json`.

**Field loop — one bar at a time, never batch.** Ingesting N bars in one
call and running once skips every intermediate state: events that fire
and resolve inside the batch vanish from the trail (confirmed on the
2026-12-23 sim).

```
loop per 5m bar:
  1. Robinhood get_equity_historicals (interval=five_minute,
     bounds=regular, adjustment_type=none) — the next bar
  2. turtle_rev.ingest_bars — one bar; wire format maps
     open_price→open, high_price→high, low_price→low,
     close_price→close (+ interpolated flag when present)
  3. turtle_rev.run — evaluate the state machine
  4. trigger check: signal_candidates / exit_candidates /
     regime_flip / slots_changed / positions_status_changed
  5. event fired → stop and report; no new bars → day done;
     safety cap (~78 bars/day)
```

**Warmup / backfill (fresh server is memory-empty):**

- 5m window: 20 trading days; `run` errors "insufficient 5m bars" until
  **≥ 201 bars** (features converge ~1,450–1,530 in practice).
- Daily window: 250 bars — without them ADX is null → regime `UNKNOWN`
  and the breakout gate (ADX >= 30) can never pass (fails closed).
  Backfill daily first.
- Backfill via Robinhood `get_equity_historicals`, chunk ≤ 500 bars per
  `ingest_bars` call; the merge dequeues the front to the window (D3).
- The server is **memory-only** — `turtle_flush` at the end of every run
  (`propose`/`record_decision` auto-flush, D13).

**Tools:** `ingest_bars`, `run`, `propose` (candidates labeled
`synthetic_bs`; live RH chain quotes required), `record_decision`
(approve/reject/close — fills verbatim, no auto-trading), `state`,
`positions`, `events` (audit), `turtle_flush`.

**Session finding (2026-12-23 sim, SPY):** full-day per-bar replay, 76
bars, zero triggers — SPY ran +0.79% TREND all day but the oscillator
never crossed its bound. The state machine is quiet by design; a strong
day can pass without firing.

## Lane 2 — Background watchdog (FlagFile escalation)

The watchdog (`src/strategy/turtle_rev/watchdog.py`, plan
`turtle_watch_plan.md`) runs Lane 1's state machine **unattended** on a
5-minute RTH timer across a watchlist, and escalates triggers into the
main Pi session. Built 2026-12-24; live smoke-tested on SPY (Dec-24
half-day session, 42 bars, one at a time, zero false triggers).

```
/turtle-watch start   # spawn daemon under caffeinate -i (pidfile attach)
/turtle-watch stop
/turtle-watch status
/turtle-watch sync    # feed watchlist from screen passers through the gates
/turtle-watch add|rm <TICKER>
```

**How it works:**

- **Watchlist** `data/turtle_rev/watchlist.json` — plain, hand-editable
  JSON; the daemon re-reads it every tick. `sync` feeds it from fresh
  `data/screens/` CSVs through the RV floor + RVOL gate (both must pass;
  drops are recorded with verdicts, manual entries preserved).
- **Pre-gates (W6):** the daemon re-checks both gates hourly and
  **pauses** failing tickers — no compute wasted on dead tape.
- **Per tick:** fetch missing 5m bars from the Robinhood MCP
  (programmatic client, `rh_client.py` — reuses Pi's OAuth tokens
  read-only), backfill warmup when short, ingest **one bar at a time**
  (never batch), evaluate, dedupe triggers, cap (6/ticker/hr,
  30/ticker/day), flush state, write a FlagFile to
  `data/turtle_rev/flags/`.
- **Escalation (W3):** the `.pi/extensions/turtle-watch/` extension
  watches the flags dir and injects each new FlagFile into the session
  via `pi.sendUserMessage(..., { deliverAs: "followUp", triggerTurn:
  true })` — the main agent wakes immediately (or queues if streaming).
- **State handoff (W2):** the watchdog is the sole state-file writer
  while running and flushes every tick; the MCP server reloads from disk
  (mtime check) before every tool call when the watchdog pidfile is
  alive. Agent-side `propose`/`record_decision` writes are picked up by
  the daemon on its next tick.
- **Failure (W10):** dead Robinhood auth → daemon stops cleanly, writes
  `flags/daemon_error.json`, extension surfaces it once. Fix with
  `pi mcp login robinhood-trading`, then `/turtle-watch start`.
- **Lifecycle:** the daemon outlives the session (pidfile governs — a
  second Pi session attaches instead of respawning); `caffeinate -i`
  prevents idle sleep while it runs. Outside RTH it idles.

**Escalation flow (the agent's job on a FlagFile — W11):**

1. Read the FlagFile + the state JSON at its `state_path`.
2. Pull **live** Robinhood quotes (equity + option chain) — never the
   daemon's synthetic marks.
3. `turtle_rev.propose` (live quote required), present the proposal.
4. Only on explicit per-trade approval: `record_decision` + RH order.
5. Move the FlagFile to `data/turtle_rev/flags/consumed/`.

**Tests:** `tests/test_strategy/test_turtle_watchdog.py` (20 tests —
clock, bookkeeping, watchlist sync, trigger dedupe/caps, FlagFile shape,
state coordination, one-bar-at-a-time enforcement, gate-pause skip).

## Lane 3 — Backtest CLI

```bash
.venv/bin/python -m src.strategy.turtle_rev --ticker SPY
.venv/bin/python -m src.strategy.turtle_rev --ticker SPY --days 59 --json
```

Fetches 5m bars from Yahoo (trailing ~60 days), runs `run_osc_backtest`,
prints the performance summary + trade ledger. **`--realistic-pricing`**
upgrades the synthetic marks toward
live conditions (VRP x1.15, bid-ask spread 3% 30-DTE / 9% <=7-DTE with
half-spread on entry and exit, short-DTE OTM put skew, trading-minute
theta clock for <=2 DTE) — the legacy defaults stay optimistic by design,
so always compare both before judging an edge. Individual knobs:
`--vrp-mult`, `--vrp-add`, `--skew-slope`, `--spread-long`,
`--spread-short`, `--spread-short-dte`, `--trading-clock-dte`; all echo
into `--json`). Single band: `--bound-mult` sets the one ±c·σ_yo bound
all sleeves use (the former split-band `--bound-breakout-mult` knob went
with the burst sleeve).

**Permutation testing:** `python -m src.validation.osc_permutation
--tickers SPY AAPL GOOGL META --n-paths 200`
runs block-bootstrap nulls (78-bar blocks, zero-drift by default) of the
5m path through the same backtest (real ADX tape kept; realistic pricing
by default) and reports observed-vs-null PF + Phipson–Smyth p-values per
ticker and pooled. **Gamma alignment:** net-gamma reads map to tuned knobs —
`--bound-mult` (expected amplitude: bound = ±c·σ_yo) and `--osc-span`
(reversion speed; smaller = faster). Both echo into `--json` so the
caller can audit which config produced the result. The same knobs pass
to the live state machine via `run(knobs=..., provenance=...)` (a
`knobs_changed` event fires on change).

## Legacy lane — classic Donchian read (`src.strategy.turtle`)

The original Turtle system, kept as an advisory read on screen passers —
**not** the oscillator strategy above. 20/10 **closing**-price Donchian
breakout/breakdown, System-1 filter (skip a breakout after a winning
one; filter basis = the signal replay's own ledger), Wilder ATR(20)
unit sizing (`shares = floor(risk_pct·equity / 2N)`, default 1% of
$100k), 2N advisory stops, long-only, no pyramiding, optional 252-bar
log-regression trend gate.

```bash
.venv/bin/python -m src.strategy.turtle --tickers AAPL,MCD,AMD,KO
```

Run it on RV-floor + RVOL-gate survivors (the gates above). Output:
per-ticker state/reason/filter verdict + advisory unit size/stop/risk
for ENTRYs; appends runs to `.agents/skills/osc-breakout/state.json`
(90 kept). Full spec, presentation order (trigger table → decision
tree → per-ticker status → proposals → risk → actions), and validation
status (train-era PF 1.97, ensembles FAILED OOS 2025→present — watchlist
tool, not capital-commitment ready): `.agents/plans/turtle_skill_plan.md`
and `docs/strategy_sandbox_findings.md`.

## Tunables

Live state machine — `TurtleConfig` (`src/strategy/turtle_rev/models.py`):
`bound_mult=3`, `osc_span`/`osc_ema_span=30`, `adx_range_max=20`
(regime classification only), `breakout_adx_min=30`, `breakout_dte=30`,
`breakout_delta=0.30`, budgets (`breakout_budget=5000`,
`underlying_breakout_budget=750`, `put_breakout_budget=750`),
`hedge_cap=390`, `opt_tp=0.70`, `hard_sl=0.50`, `breakout_trail=0.15`,
windows (`window_5m_days=20`, `window_daily_bars=250`).

Watchdog — `WatchdogConfig` (`src/strategy/turtle_rev/watchdog.py`):
`tick_seconds=300`, RTH 09:30–16:00 ET, `max_flags_per_hour=6`,
`max_flags_per_day=30`, warmup thresholds (201 5m / 250 daily),
`gate_recheck_seconds=3600`.

Classic lane — `TurtleConfig` (`src/strategy/turtle/planner.py`):
`entry_window=20`, `exit_window=10`, `atr_window=20`, `risk_pct=0.01`,
`system=1`, `trend_gate=False`. Never tune these against a window whose
permutation results you've seen (separate validation cycle).

## Known gaps

- **Synthetic marks are optimistic** (rolling-RV BS, VRP=0) — every
  human-facing number must come from live RH chain quotes (D5/D10).
  The backtest CLI's `--realistic-pricing` preset (VRP x1.15, 3%/9%
  spreads, short-DTE skew, trading-minute clock) is the pessimistic
  companion read; always compare both before judging an edge.
- **The burst sleeve's removal is the validation record** (2026-06-26):
  realistic pricing flipped it +37% / PF 1.66 → −3.5% / PF 0.94 on the
  2026-02→12 SPY window, and the split-band permutation verdict
  (200 zero-drift null paths/ticker, seed 42) cleared p<0.05 on no
  ticker (SPY PF 1.03 p=0.090, META PF 1.33 p=0.065, GOOGL PF 0.97
  p=0.249, AAPL PF 0.52 p=0.841; pooled PF 0.94 p=0.080). The
  `center_revert` trigger variant died with it (its realistic-pricing
  +$97k was a gap-fill artifact). Any future mean-reversion sleeve needs
  a fresh permutation/OOS pass before promotion.
- **The breakout sleeves' own permutation status is unchanged** — the
  pre-removal verdicts covered the full four-sleeve system; a
  breakout-only re-run under the single band has not been re-validated
  yet (treat breakout proposals with the same scrutiny as before).
- **The `turtle_rev` lane is validated in simulation only** — the
  2026-12-23 per-bar sim ran clean (76 bars, zero events, as designed),
  but there is no long live-session track record yet.
- **The watchdog is new** (2026-12-24): smoke-tested live, not yet run
  through a full multi-session trading day. State coordination (W2) is
  last-writer-wins with millisecond conflict windows — documented, not
  eliminated.
- **Warmup thresholds are engine-side** (201 5m / 250 daily) — a stale
  or partial backfill silently degrades the read (regime `UNKNOWN`, no
  candidates).
- **Classic-lane gaps** (sizing/stop layer unbacktested, System-1 basis
  is the signal replay, close-based channels by design, no pyramiding /
  no shorts): `.agents/plans/turtle_skill_plan.md`.

## Rules

- No trade executes without the human's **explicit per-trade approval**
  (AGENTS.md). Pi/the watchdog propose (entry/exit + size + stop); the
  human approves; nothing auto-executes. The watchdog's escalation wakes
  the agent to *analyze and propose* — the broker's in-app
  `human_must_approve_trades` gate is the second lock.
- All option pricing shown to the human comes from **live Robinhood
  chain quotes via MCP** — never the synthetic BS numbers from the
  engine, the watchdog, or the CLI.
- Evaluate **per bar, never batch** — batching hides events that fire
  and resolve inside the batch.
- The watchdog reads `~/.pi/agent/mcp-auth.json` **read-only** — never
  write Pi's OAuth store from the daemon.
- Never tune the classic windows (20/10/2N/1%) against a window whose
  permutation results you've seen; oscillator knobs move only through
  the gamma-alignment pass with provenance recorded.
- The universe read runs on **RV-floor AND RVOL-gate survivors**; a
  dropped name may still be run on explicit human instruction.
- **No new short-dated option entries late in the day without human
  sign-off** — late entries carry thin time for the thesis and hard
  exits as quotes thin. (The former 14:00 ET burst-sleeve rule went
  with the burst sleeve; 30 DTE breakouts keep their normal gate.)