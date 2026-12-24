---
name: turtle
description: Classic Turtle trading system — 20/10 Donchian breakout, System-1 previous-breakout filter, ATR-based unit sizing and 2N stops. Long-only, no pyramiding, advisory CLI lane plus the backtested signal lane (step1–4). Use for the daily turtle read on screen passers or to propose breakout entries / exits.
---

# Turtle Skill — Classic Turtle, Advisory Money Management

**Thesis:** time-series momentum — under-reaction to new information,
anchoring on prior prices, herd acceleration of established trends.
Buy 20-day closing breakouts, exit on 10-day closing breakdowns, size
each position by volatility (Wilder ATR), stop at 2N. Low win rate,
fat right tail: the P&L comes from a few long runners, so the System-1
filter (skip a breakout after a winning one) exists to thin the
chop-and-whipsaw regime.

**Scope decisions (human, 2026-12):** long-only, **no pyramiding**
(one unit per ticker — a breakout while long is ignored, not added),
**System 1 by default** (`--system 2` takes every breakout), advisory
sizing lane.

**Plan / design decisions:** `.agents/plans/turtle_skill_plan.md`.

## System spec

| Component | Spec |
|---|---|
| Entry | close breaks above the prior 20-day **closing** high (no lookahead — channels use strictly-prior closes) |
| Exit | close breaks below the prior 10-day **closing** low |
| Filter | **System 1 (default):** skip a breakout when the *previous completed* breakout was a winner (filter basis = the signal replay's own trade history, derived from the price series — no human-confirmation dependency). System 2: take every breakout |
| N | Wilder ATR(20) on true range (full OHLCV — the engine's close-only constraint doesn't apply to the CLI) |
| Sizing | one unit: `shares = floor(risk_pct · equity / (2N))`, default 1% of $100k equity |
| Stop | `close − 2N` at entry (advisory level; the engine can't enforce per-trade stops) |
| Trend gate | optional `--trend-gate`: 252-bar log-regression slope ≥ 0 gates entries; slope flip exits while long (mirrors `TurtleTrendGateStrategy`) |

Close-based channels (not classic high/low) match the backtested
signals and survive the permutation harness, which fabricates High/Low.

## Daily workflow

### 1. Pick the universe

Turtle is a per-name trend program — feed it the day's screen passers
(the `stock-screen` skill): `drawdown_3m` / `breakout_volume` /
`trend_reclaim` candidates, or any watchlist. `--tickers` is explicit
(no default universe, unlike etf-regime).

### 2. Run the CLI

```bash
.venv/bin/python -m src.strategy.turtle --tickers AAPL,MCD,AMD,KO
```

The command:
1. Loads cached OHLCV from SQLite (fetches from Yahoo on cache miss;
   `--no-fetch` for stored-only).
2. Replays the breakout signal over the full history → trade ledger
   (entries, exits, won/lost) and the current position state **as of
   the start of the latest bar** (a breakout on the evaluated bar reads
   ENTRY, not "breakout while long").
3. Applies the System-1 filter (last completed breakout's outcome).
4. Prints per ticker: channel levels, N, state + reason, filter
   verdict, and for ENTRYs the advisory unit size / stop / risk $.
5. Appends the run to `.agents/skills/turtle/state.json`
   (`last_run` + `runs[]`, 90 kept) — the daily watch record.

Useful flags: `--system 2`, `--trend-gate`, `--equity`, `--risk-pct`,
`--entry-window/--exit-window/--atr-window`, `--no-fetch`, `--json`,
`--state-path`.

### 3. Read the output, propose, log

- **ENTRY** proposals carry the actionable numbers: unit shares, stop
  level, dollars at risk. Report them with the rationale line
  (breakout level, N, filter verdict, last-trade context).
- **EXIT** proposals on open longs: breakout-below-10d-low or (with
  `--trend-gate`) slope flip.
- **SKIP** HOLDs are information, not noise: "System-1 filter:
  previous breakout WON" means the trend is strong enough that the
  classic system deliberately stands aside.
- **Advisory only — Pi proposes, human approves; no trade executes
  without the human's explicit per-trade approval** (AGENTS.md).
- Log the day's read in the chat; `state.json` holds the machine
  record (`jq '.runs[0].summary'` to compare runs; `jq '.runs[0].results[]
  | {ticker, state, reason}'` for the detail).

**Cadence:** the turtle read fits the existing check-in rhythm — run
it alongside the ETF regime CLI on the day's screen passers. Regime
context matters: the trend/proximity family bled in the 2025→present
declining tape (see validation status below) — an Extended/Normal regime
read is favorable context for turtle entries; a confirmed downtrend is
not (the `--trend-gate` flag is the mechanical version of that caution).

## Backtest lane (the validated part)

Entry/exit signals are real `BaseStrategy`s that run through the
standard engine and the step1–step4 validation flow (the
`strategy-creator` skill):

```python
from src.backtest.engine import run_backtest
from src.signals.turtle import TurtleLongOnlyStrategy        # 20/10 + optional SMA filter
from src.signals.turtle_trend import TurtleTrendGateStrategy  # log-regression slope gate

result = run_backtest(TurtleLongOnlyStrategy(), frame, ticker="AAPL",
                      cash=100_000, target_vol=0.15)
```

**Validation status (honest, from `docs/strategy_sandbox_findings.md`):**

- Turtle 20/10 long-only: train-era PF **1.97** (41% WR, -58% DD —
  fat-tail profile exactly as theorized); two-era stability PF 1.52 /
  2.38. The edge is real but it is a slow bleed in ranges.
- Ensembles containing turtle **FAILED OOS** (2025→present: declining
  tape for the trend/proximity family; both freezes failed different
  guards). Turtle standalone was never frozen through step1–4.
- Per `strategy_validation_plan.md`, two OOS spends on this family is
  enough — treat turtle as a **watchlist/read tool now**; a formal
  freeze needs a fresh OOS window (post-2026-12 data) before any
  capital commitment.

## Tunables

`TurtleConfig` (`src/strategy/turtle/planner.py`) — picklable defaults:
`entry_window=20`, `exit_window=10`, `atr_window=20`, `risk_pct=0.01`,
`system=1`, `trend_gate=False`, `slope_lookback=252`, `min_slope=0.0`,
`slope_exit=True`. CLI flags map 1:1. The backtested signals take the
same windows as constructor kwargs (`src/signals/turtle.py`,
`src/signals/turtle_trend.py`).

## Known gaps

- **The sizing/stop layer is not backtested.** The engine is long-only
  with `position_fraction`/`target_vol`/`stop_loss_pct` sizing — it
  cannot express ATR unit sizing or per-trade 2N stops, so the classic
  money management lives in the advisory CLI only. Mechanics are
  classic; economics unverified here.
- **System-1 filter basis is the signal replay**, not human-confirmed
  fills: the "previous breakout won/lost" ledger is what the *signal*
  would have done. If the human skips a proposed entry, the filter
  state doesn't know.
- **Close-based channels** deviate from classic high/low Donchian by
  design (permutation-harness compatibility + signal consistency).
- **No pyramiding, no shorts** (scope decisions) — the classic 4-unit
  ladder and System-2 short side are out of scope.
- **Replay assumes the cached series is complete** — a stale cache
  (check `MAX(date)` in `technical_data`) shifts signals; re-run after
  ingestion.
- **step1–4 wiring** for a frozen turtle config is a directed
  follow-up (see validation status) — `scripts/step_common.py` still
  points at bands v5.

## Rules

- No trade executes without the human's **explicit per-trade approval**
  (AGENTS.md). Pi proposes (entry/exit + unit size + stop); the human
  approves; nothing auto-executes.
- Advisory numbers (unit shares, stop, risk $) come from the CLI's
  ATR math on cached OHLCV — cross-check spot against the broker
  (Robinhood MCP `get_equity_quotes`) before acting on a proposal.
- Never tune the classic windows (20/10/2N/1%) against a window whose
  permutation results you've seen — re-tuning is a separate cycle with
  its own gate (`strategy_validation_plan.md`).