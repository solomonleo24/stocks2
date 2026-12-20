# Trade Desk Agent Plan — Signal-Consuming Decision Workflow

## Problem Statement

The regression bands strategy works as a sensor (MCD 2026 dislocation is the
verified case) but emits only a bare `Action` with no quantified context, and
is evaluated on 1–3 trades per ticker per 19 years — statistically
meaningless. The real artifact is an **agentic trade-desk workflow** that
consumes (1) a screened universe, (2) fundamentals to classify the dip as
buyable (weighting-machine flows) vs. structural (voting-machine distress),
(3) one or more strategy sensors, and (4) deterministic upside/probability/EV
quantification, before the local Qwen4-35B MoE reasons to a BUY/HOLD/SELL
verdict. The workflow itself is the test target: a scenario replay suite and a
forward paper loop grade its decisions, not just the indicator's backtest.

## Related

- Strategy history: `regression_bands_signals_plan.md`,
  `strategy_v2_log_bands_plan.md`, `strategy_v3_exits_sizing_plan.md`,
  `backtest_strategy_findings.md` (v1→v5 evolution, current v5 config).
- Agent patterns: `src/agents/daily_prep/` (6-node LangGraph workflow — the
  template), `.agents/skills/create-agent/SKILL.md`.
- Local models: `scripts/start_servers.sh` — Server A `:8080` = **Qwen4-35B-A3B**
  (deep reasoning), Server B `:8081` = Qwen2.5-7B (fast).

## Design Decisions (resolved during planning)

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Agent shape | New LangGraph agent `src/agents/trade_desk/`; sequential nodes, no concurrency | Matches `daily_prep` pattern; llama-server not thread-safe for one model |
| Screening input | **Build it**: new SQLite table `screened_universe` (ticker PK per batch, screened_at, source, score, reason) + CLI `--tickers` override; a stub writer CLI ships now, the future screener writes the same table | Minimal contract lets screener and trade desk be built independently |
| Distress assessment | `daily_prep`'s fundamental logic gets repurposed as the provider; trade_desk calls it and adds the decline-cause classification | Design owner direction — daily_prep evolves into the fundamentals/distress node |
| Decline-cause classes | `FLOW` (weighting machine: sentiment/flows/mechanical selling, fundamentals intact), `DISTRESS` (voting machine: margins/debt/cashflow deterioration), `UNCLEAR` | The "is this dip buyable?" gate; DISTRESS blocks entry regardless of signal |
| Strategy sensor interface | **Sensor registry**: `SensorProtocol` with `fit/predict/snapshot`; v1 registers `LogRegressionBandsStrategy`; interface designed for N sensors from day one | Design owner: more indicators likely later; leave open for expansion |
| Strategy output | New `SetupSnapshot` dataclass: action, z-score vs band, sigma, slope, EMA state, band levels (targets), distance-to-trigger, sensor id | Verdict quantification needs state, not just an IntEnum; backward compatible with existing `predict()` |
| Probability of success | Base rates from a **setup library**: mine every historical walk-forward entry event (ticker, date, features), score outcomes (MFE/MAE, days-to-target) from `technical_data` | P(rebound \| features) measured on our own data, pooled across the universe — fixes statistical starvation for evaluation; never an LLM guess |
| Upside targets | Band targets (+1σ/+2σ line) + DCF base fair value from `valuation_results` when present | Scale-free technical targets anchored by fundamental value |
| EV | Deterministic: `EV = p·upside − (1−p)·downside`, downside from historical MAE at similar setups; size hint = vol-target ∩ EV-scaled | LLM reasons over the quant case; it does not compute it |
| LLM role | reason + verdict nodes on **Server A (Qwen4-35B)**; structured JSON verdict with mandatory cited inputs; LLM may override the signal but must justify against the numbers | Numbers are computed; the model is the synthesizer, not the calculator |
| Decision auditability | Every run appends to SQLite `trade_decisions` (full QuantCase + verdict JSON) and writes a markdown report | Human-in-the-loop review; no auto-trading (AGENTS.md rule); feeds outcome scoring |
| Workflow testing | **Scenario replay suite** (curated point-in-time setups with hindsight labels) + **forward paper loop** (daily runs, auto-scored at 30/90/180d) | The workflow is the test target; replay grades Qwen4-35B reasoning quality vs. Qwen2.5-7B |
| Point-in-time limit (accepted) | Fundamentals node is *today's* data only; scenario replays grade strategy+quant nodes strictly and fundamentals node as "advisory" | PIT fundamentals backfill is out of scope; noted as known limitation |

## Unit Operations

| # | Block | Input Type | Output Type | Description |
|---|-------|-----------|-------------|-------------|
| 1 | `screened_universe` table + `seed_screening` CLI *(new, `intake.py`)* | ticker list (CLI) | SQLite rows `(ticker, screened_at, source, score, reason)` | The screening contract. Stub writer now; real screener writes the same table later. CLI `--tickers` bypasses the table |
| 2 | `intake_node` | `screened_universe` rows / CLI tickers | `TradeDeskState.candidates: list[Candidate]` | Resolve tickers, fetch price history via existing `get_technical_or_fetch` (SQLite cache + Yahoo fallback) |
| 3 | `sensor_registry` *(new, `src/signals/sensors.py`)* | sensor id string | `SensorProtocol` impl | `register/get/list`; v1 registers `LogRegressionBandsStrategy` (v5 config); future RSI/Bollinger/momentum sensors plug in without workflow changes |
| 4 | `SensorProtocol.snapshot` *(new, `src/signals/base.py`)* | fitted sensor state | `SetupSnapshot` dataclass | z-score vs band, σ, slope, EMA state, band levels, distance-to-trigger, action, sensor id. Existing strategies keep `predict()`; snapshot added alongside |
| 5 | `strategy_node` | `Candidate` + enabled sensor ids | `dict[ticker, list[SetupSnapshot]]` | Per ticker × sensor: walk-forward fit on data ≤ t−1 (no lookahead), emit snapshot. Pure Python, deterministic |
| 6 | `fundamental_node` *(repurposed from `daily_prep`)* | ticker, current price | `FundamentalAssessment` | Reuse daily_prep fundamental logic (DCF, margins, EPS peak, debt) + news sentiment (finnhub); classify decline cause `FLOW / DISTRESS / UNCLEAR` with evidence strings |
| 7 | `setup_library` *(new, `src/signals/setup_library.py`)* | walk-forward backtest runs | SQLite `setup_events` rows | Mine entry events: (ticker, date, z, slope, σ, realized vol, features). Outcome scorer backfills MFE/MAE/days-to-target from `technical_data` at +90/+180/+365d |
| 8 | `base_rates` query *(new, `src/signals/setup_library.py`)* | `SetupSnapshot` features | `BaseRateStats` | Nearest-neighbor / binned lookup over `setup_events`: P(target within horizon), median MFE, median MAE, sample N. Returns explicit `insufficient_data` when N < threshold |
| 9 | `quant_node` | `SetupSnapshot` + `FundamentalAssessment` + `BaseRateStats` + DCF | `QuantCase` | upside (band targets, DCF gap), prob (base rates), EV, suggested size (vol-target ∩ EV-scaled), caveats list. Pure Python, deterministic — **the core node** |
| 10 | `reason_node` *(LLM, Server A)* | formatted `QuantCase` + `FundamentalAssessment` + snapshots | `ReasoningResult` (narrative + flags) | Qwen4-35B weighs signal vs. distress cause vs. quant case; may veto an entry but must cite numbers. Empty-output retry per create-agent pitfalls |
| 11 | `verdict_node` *(LLM, Server A)* | `ReasoningResult` | `VerdictResult` (action, conviction, target, stop, size_hint, rationale, cited_inputs[]) | Structured JSON; parse-guarded; fallback action HOLD on unparseable output |
| 12 | `journal_node` | `VerdictResult` + full state | SQLite `trade_decisions` row + markdown report in `src/agents/trade_desk/` | Append-only decision log for audit, human review, and outcome scoring |
| 13 | `score_outcomes` CLI *(new)* | `trade_decisions` rows older than horizon | scored rows (realized return vs. verdict) | Forward paper loop accounting; also scores replay-suite outputs |
| 14 | `replay_scenarios` CLI *(new, `scripts/`)* | scenario suite JSON (ticker, as-of date, label, notes) | per-scenario verdict + grade | Curated eval set: MCD 2026-07 (BUY), NVDA 2022-06 (avoid), ADBE 2022-11 (avoid), AAPL 2009 (BUY), AMZN 2020-03 (BUY) + counter-examples. Runs nodes 1–12 as-of date; fundamentals node advisory-only |

## Flowchart Block Diagram

```
┌─────────────────────────────────────────────────────────────┐
│ screened_universe (SQLite)          [built here; screener   │
│ ticker, screened_at, source, reason  writes same table later]│
│        + CLI --tickers override                             │
└──────────────┬──────────────────────────────────────────────┘
               │ list[Candidate] (ticker, screening_reason)
               ▼
┌─────────────────────────────┐
│ 2 intake_node (Python)      │  get_technical_or_fetch (existing)
│   TechnicalStorage cache →  │
│   close/dates arrays        │
└──────────────┬──────────────┘
               │ Technical (windowed closes ≤ t−1)     ┌──────────────┐
               ▼                                       │sensor_registry│
┌─────────────────────────────┐                        │ bands (v1)    │
│ 5 strategy_node (Python)    │◄───────────────────────│ rsi (future)  │
│   per enabled sensor:       │                        │ momentum (...)│
│   fit → SetupSnapshot       │                        └──────────────┘
│   z, σ, slope, EMA,         │
│   bands, dist-to-trigger    │
└──────────────┬──────────────┘
               │ dict[ticker, list[SetupSnapshot]]
               ▼
┌───────────────────────────────────────────────────────────┐
│ 6 fundamental_node (daily_prep logic repurposed + news)   │
│   DCF fair value · margins/debt/FCF trend · finnhub news  │
│   → decline cause: FLOW │ DISTRESS │ UNCLEAR              │
└──────────────┬────────────────────────────────────────────┘
               │ FundamentalAssessment
               ▼
┌───────────────────────────────────────────────────────────┐
│ 9 quant_node (Python — THE CORE)                          │
│   ┌─────────────────────────────┐                         │
│   │ setup_library (SQLite)      │◄── mined from walk-     │
│   │ setup_events + outcomes     │    forward backtests    │
│   └──────────┬──────────────────┘                         │
│              │ BaseRateStats (p, MFE, MAE, N)             │
│   upside = band targets + DCF gap                         │
│   EV = p·upside − (1−p)·MAE-downside                      │
│   size = vol-target ∩ EV-scaled                           │
└──────────────┬────────────────────────────────────────────┘
               │ QuantCase {upside, prob, ev, size, caveats}
               ▼
┌───────────────────────────────────────────────────────────┐
│ 10 reason_node (LLM · Qwen4-35B · Server A :8080)         │
│   weigh signal vs. distress cause vs. quant case;         │
│   veto power, but must cite numbers; retry on empty out   │
└──────────────┬────────────────────────────────────────────┘
               │ ReasoningResult
               ▼
┌───────────────────────────────────────────────────────────┐
│ 11 verdict_node (LLM · structured JSON)                   │
│   action · conviction · target · stop · size_hint ·       │
│   rationale · cited_inputs[]   (unparseable → HOLD)       │
└──────────────┬────────────────────────────────────────────┘
               │ VerdictResult
               ▼
┌───────────────────────────────────────────────────────────┐
│ 12 journal_node (Python)                                  │
│   trade_decisions (SQLite, append-only) + markdown report │
└──────────────┬─────────────────────────────┬─────────────┘
               │                             │
               ▼                             ▼
┌──────────────────────────┐   ┌──────────────────────────────┐
│ 13 score_outcomes (CLI)  │   │ 14 replay_scenarios (CLI)    │
│  forward paper loop:     │   │  eval suite, as-of dates:    │
│  30/90/180d realized vs. │   │  MCD'26 ✓ NVDA'22 ✗ ADBE'22 ✗│
│  verdict                 │   │  AAPL'09 ✓ AMZN'20 ✓         │
└──────────────────────────┘   └──────────────────────────────┘
```

## File Layout

```
src/agents/trade_desk/
├── __init__.py
├── state.py            # TradeDeskState TypedDict + result dataclasses
├── workflow.py         # build_workflow() — sequential StateGraph
├── nodes.py            # intake / strategy / fundamental / quant / reason / verdict / journal
├── prompts.py          # reason + verdict prompt templates (Qwen4-35B tuned)
├── tools.py            # summary formatters (LLM input builders)
└── cli.py              # python -m src.agents.trade_desk [--tickers ...] [--replay SUITE]

src/signals/
├── base.py             # + SetupSnapshot dataclass, SensorProtocol
├── sensors.py          # sensor registry
└── setup_library.py    # event mining + outcome scoring + base-rate queries

scripts/
├── replay_scenarios.py # scenario replay harness
└── scenarios_v1.json   # curated eval suite (labelled setups)

data/stocks.db          # new tables: screened_universe, setup_events, trade_decisions
```

## Testing

1. **Unit** — `SetupSnapshot` math on synthetic series (z-score, band levels,
   distance-to-trigger); base-rate lookup on fixture events (incl.
   `insufficient_data` path); EV arithmetic; verdict JSON parse-guard
   (garbage in → HOLD fallback).
2. **Node integration** — strategy_node no-lookahead (fit ≤ t−1, verify band
   levels match manual polyfit); quant_node with stubbed base rates.
3. **Replay suite** — the graded eval set above; fundamentals node scored
   advisory-only; report per-node correctness so LLM failures are
   distinguishable from data/signal failures.
4. **create-agent checklist** — state-only inputs (no kwargs), model name from
   server config, empty-LLM-output retry, WARNING-level logging.

## Validation Protocol

- Replay suite must pass **before** trusting any live verdict: all positive
  scenarios produce BUY-with-thesis, all DISTRESS counter-examples produce
  HOLD/SELL with cited distress evidence.
- Model A/B: run the suite on Qwen4-35B (Server A) vs. Qwen2.5-7B (Server B);
  the 35B must win or tie — otherwise the reasoning node design is wrong,
  not the prompt.
- Forward paper loop runs ≥ 4 weeks before any verdict is shown to the user
  as actionable; decisions remain human-approved (AGENTS.md: no auto-trading).

## Out of Scope (deferred)

- The screener itself (only the `screened_universe` contract + stub writer).
- Point-in-time fundamentals backfill (replay grades it advisory-only).
- Auto-execution / broker APIs (permanent per AGENTS.md until revisited).
- New strategy sensors beyond regression bands (registry is the extension
  point; sensors added later without workflow changes).
- Portfolio-level capital allocation across tickers (single-candidate
  decisions for v1; journal schema supports batch runs).

## Open Items

- Scenario suite curation: confirm the five anchor scenarios + add any the
  user has seen fail in live use.
- `daily_prep` repurposing sequence: extract fundamental logic into a shared
  module vs. import from `daily_prep` directly (decide at implementation).
- Base-rate binning strategy (z-score buckets only vs. feature nearest-
  neighbor) — start with z-buckets, demand plateau behavior.
- Qwen4-35B context/JSON reliability check before writing final prompts
  (35B MoE UD-Q4_K_M via llama-server; verify structured-output behavior).