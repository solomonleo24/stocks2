# Turtle Skill Plan — Classic Turtle as an Advisory Skill

**Problem statement:** Wrap the classic Turtle trading system (Dennis/
Courthouse) into a skill mirroring the etf-regime build: a backtested
entry/exit lane (existing `TurtleLongOnlyStrategy` /
`TurtleTrendGateStrategy` through `run_backtest` + step1–4) plus a new
advisory CLI lane that computes the classic money management the engine
cannot express — ATR-based unit sizing and 2N stops. Scope decisions
(human, 2026-12): **long-only, no pyramiding, System 1 default,
advisory-only sizing lane**.

## System spec (what "standard turtle" means here)

| Component | Spec | Lane |
|---|---|---|
| Entry | close breaks above prior `entry_window`(20)-day closing high | signal (backtested) + CLI |
| Exit | close breaks below prior `exit_window`(10)-day closing low | signal (backtested) + CLI |
| Filter | **System 1 (default):** skip a breakout when the *previous* completed breakout was a winner. System 2 (`--system 2`): take every breakout | CLI (replay-derived) |
| Volatility N | Wilder ATR(20) on true range (full OHLCV — engine's close-only constraint does not apply to the CLI) | CLI |
| Sizing | 1 unit/ticker: `shares = floor(risk_pct·equity / (2N))`, default 1% of $100k equity | CLI advisory |
| Stop | `close − 2N` at entry (advisory level, not engine-enforced) | CLI advisory |
| Pyramiding | **none** (out of scope by decision) | — |
| Shorting | **none** (long-only by decision; engine is long-only anyway) | — |
| Trend gate | optional (`--trend-gate`): log-regression slope(252) ≥ 0 gates entries; slope flip exits (mirrors `turtle_trend.py`) | CLI flag |

**Honest split (etf-regime pattern):** entry/exit signals are
backtestable through the frozen engine; the sizing/stop layer is
advisory mechanics, not backtested (engine has no ATR sizing / per-trade
stops). Flagged as a known gap in SKILL.md.

## Unit operations

| Block | Input | Output |
|---|---|---|
| `indicators.donchian_channels` | closes array | (entry_hi, exit_lo) on closes strictly before the evaluated bar — no lookahead |
| `indicators.wilder_atr` | OHLCV rows | N = Wilder-smoothed ATR(20) |
| `indicators.log_slope` | closes, lookback | OLS daily log growth (trend gate) |
| `planner.replay_signals` | closes + dates | `list[BreakoutRecord]` — every historical breakout w/ entry/exit, won flag, open state |
| `planner.TurtlePlanner.propose` | rows + `TurtleConfig` + equity | `TickerProposal`: state (ENTRY/EXIT/HOLD + reason), System-1 verdict, last-trade summary, unit shares, stop level, risk $ |
| `__main__` CLI | `--tickers` + flags | stdout report (+ `--json`); appends run to skill `state.json` |

## Flowchart

```
Yahoo via TechnicalStorage (SQLite cache, full OHLCV rows)
        │ rows: date/open/high/low/close
        ▼
┌────────────────────────────┐
│ indicators.py              │
│  donchian_channels(closes) │→ entry_hi / exit_lo (prior-bar only)
│  wilder_atr(rows, 20)      │→ N
│  log_slope(closes, 252)    │→ slope (trend gate, optional)
└─────────────┬──────────────┘
              ▼
┌────────────────────────────┐      ┌───────────────────────────────┐
│ planner.py                 │      │ TickerProposal                │
│  replay_signals(closes)    │─────▶│  state: ENTRY / EXIT / HOLD   │
│   → breakout history       │      │  + suppression reason         │
│  System-1 filter           │      │  System-1 verdict + last trade│
│   (last completed trade)   │      │  unit shares ⌊1%·eq/(2N)⌋     │
│  sizing + 2N stop          │      │  stop = close − 2N, risk $    │
└────────────────────────────┘      └──────────────┬────────────────┘
                                                   ▼
                                  ┌───────────────────────────────┐
                                  │ __main__.py CLI               │
                                  │  stdout report / --json       │
                                  │  append runs[] → state.json   │
                                  │  (.agents/skills/turtle/)     │
                                  └───────────────────────────────┘

Backtest lane (existing, unchanged):
TurtleLongOnlyStrategy / TurtleTrendGateStrategy
  → run_backtest(frame) → step1–4 permutation/OOS flow
  status: sandbox-validated (train PF 1.97; two-era 1.52/2.38);
  trend/proximity family FAILED OOS 2025→present (see
  docs/strategy_sandbox_findings.md §4) — stated in SKILL.md.
```

## Files

- `src/strategy/turtle/{__init__,indicators,planner,__main__}.py` (new)
- `tests/test_strategy/test_turtle_planner.py` (new)
- `.agents/skills/turtle/SKILL.md` (new) + `state.json` (written on first run)
- `AGENTS.md` — one-line workflow pointer (new)

## Validation status to carry into SKILL.md (honesty section)

- Turtle 20/10 long-only: train PF 1.97 (41% WR, -58% DD, fat tail),
  two-era PF 1.52 / 2.38 — real edge, slow bleed in ranges.
- Ensembles containing turtle FAILED OOS (2025→present declining tape);
  turtle standalone was never frozen through step1–4. Two OOS spends on
  the family is enough per `strategy_validation_plan.md`.
- Sizing/stop/pyramid layer: classic mechanics, unbacktested here.