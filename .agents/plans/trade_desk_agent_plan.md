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

---

# Approved Sketch — First Workflow Pseudocode (sketch phase, 2026-02)

## Scope of "the very first workflow"

**In:** units 2, 3, 4, 5, 6, 9, 10, 11, 12 + CLI.
**Deferred:** #7/#8 (setup library — replaced by a prior-stats stub),
#13/#14 (scoring + replay CLIs — but state carries `as_of`/`replay` now so
replay is a thin CLI later).

## Codebase findings that changed plan assumptions

| Plan unit | Status found during sketch |
|---|---|
| #1 `screened_universe` | ✅ **Done** — `src/screening/storage.py` (`ScreenedUniverseStorage.get_latest()`), full screener in `src/screening/`. Intake just reads it. |
| #3/#4 Sensor registry + `SetupSnapshot` | ❌ Missing — `BaseStrategy` has `fit/predict/bands_snapshot/band_level`, but no snapshot dataclass or registry. |
| #7/#8 Setup library + base rates | ❌ Missing entirely. |
| v5 strategy config | ✅ Frozen in `scripts/step_common.py` `FROZEN_SPEC`: `window_years=5.0, buy_below_sigma=2.5, sell_above_sigma=2.0, require_ema_reclaim=True, stop_below_sigma=None`. |
| `LlamaServerManager` (create-agent skill) | ⚠️ **Doesn't exist** — `daily_prep` takes `--base-url`/`--model` flags instead. trade_desk CLI follows the daily_prep pattern + a preflight health check. |

## Key trade-offs decided

1. **Base rates (EV=None is a first-class outcome):** without `setup_events`,
   `quant_node` can't produce real `p`. Per the plan, base rates are never an
   LLM guess, so v1 ships a `StaticPriorsProvider` returning
   `status=insufficient_data` + caveat; `ev=None` flows to the LLM with
   *"base rates not yet mined — size conservatively."* The `BaseRateProvider`
   protocol means the mining CLI drops in later with zero workflow changes.
   Hardcoding optimistic priors was rejected — it would fabricate confidence.
2. **daily_prep reuse:** import its valuation helpers directly
   (`get_cached_or_fresh`, `ValuationMultiples`, `EarningsPower`) rather than
   extracting a shared module now (resolves the plan's open item — extract is
   a later refactor once the shape is proven).
3. **Decline-cause classification runs on Server B (Qwen2.5-7B)** — short
   classification prompt; only reason/verdict need Server A (Qwen4-35B).
4. **DISTRESS gate is deterministic** — enforced in `verdict_node` code, not
   left to the LLM ("blocks entry regardless of signal" per plan).

## File layout

```
src/agents/trade_desk/
├── __init__.py
├── state.py        # TradeDeskState + result dataclasses
├── workflow.py     # build_workflow() — sequential StateGraph (daily_prep template)
├── nodes.py        # intake / strategy / fundamental / quant / reason / verdict / journal
├── prompts.py      # DECLINE_CAUSE (Server B), REASON + VERDICT (Server A)
├── tools.py        # formatters + JSON parse-guard + LLM retry helper (from daily_prep)
├── cli.py + __main__.py

src/signals/
├── base.py         # + SetupSnapshot dataclass, SensorProtocol, BaseRateProvider protocol
└── sensors.py      # registry; v1 registers log_regression_bands @ v5 frozen config
```

## State & dataclasses (`state.py`)

```python
class TradeDeskState(TypedDict, total=False):
    run_date: str                      # today
    as_of: str | None                  # replay cutoff (None = live/today)
    tickers: list[str]
    candidates: dict[str, Candidate]   # ticker -> (screening_reason, source, score)
    windows: dict[str, PriceWindow]    # ticker -> (dates[], closes[]) filtered ≤ as_of
    snapshots: dict[str, list[SetupSnapshot]]
    fundamentals: dict[str, FundamentalAssessment]
    quant_cases: dict[str, QuantCase]
    reasoning: dict[str, ReasoningResult]
    verdicts: dict[str, TradeDeskVerdict]
    base_url_a: str; model_name_a: str   # Server A — Qwen4-35B (reason/verdict)
    base_url_b: str; model_name_b: str   # Server B — Qwen2.5-7B (decline cause)
    db_path: str
    replay: bool                        # fundamentals marked advisory
    errors: Annotated[list, _merge_errors]

@dataclass
class Candidate:  ticker, screening_reason, source, screen_score

@dataclass
class FundamentalAssessment:
    ticker
    decline_cause: str        # FLOW | DISTRESS | UNCLEAR
    evidence: list[str]       # cited strings, e.g. "gross margin -4pp y/y"
    dcf_fair_value: float|None
    valuation_summary: str    # raw_summary-style line for prompts
    news_summary: str         # finnhub headlines digest
    advisory: bool            # True in replay mode (today's data ≠ as-of)

@dataclass
class BaseRateStats:
    status: str               # "ok" | "insufficient_data"
    n: int; p_target: float|None; horizon_days: int|None
    median_mfe_pct: float|None; median_mae_pct: float|None

@dataclass
class QuantCase:
    ticker; price; sensor_id
    upside_targets: dict[str, float]   # {"+1σ": …, "+2σ": …, "dcf": …}
    p_success: float|None; ev: float|None
    size_hint_pct: float|None
    caveats: list[str]
    distress_blocked: bool

@dataclass
class TradeDeskVerdict:
    ticker; action; conviction: float
    target: float|None; stop: float|None; size_hint_pct: float|None
    rationale: str; cited_inputs: list[str]
```

## `src/signals/base.py` — additions

```python
@dataclass
class SetupSnapshot:
    sensor_id: str; ticker: str; as_of_date: str; price: float
    action: Action                    # from predict()
    z_score: float                    # (log(price) − log_line) / sigma
    sigma: float; slope: float
    ema_state: str                    # "above" | "below"
    line: float; lower_buy: float; upper_sell: float
    targets: dict[str, float]         # {"+1σ": band_level(1), "+2σ": band_level(2)}
    distance_to_trigger_pct: float    # (price − lower_buy) / price

class SensorProtocol(Protocol):       # structural — BaseStrategy subclasses qualify
    strategy_id: str
    def fit(t, Technical): ...
    def predict(price) -> Action: ...
    def snapshot(ticker, as_of_date, price) -> SetupSnapshot: ...

class BaseRateProvider(Protocol):
    def query(features: dict) -> BaseRateStats: ...
```

## `src/signals/sensors.py` — registry

```python
_SENSORS: dict[str, Callable[[], BaseStrategy]] = {}

def register(sensor_id):  # decorator
    def deco(factory): _SENSORS[sensor_id] = factory; return factory
    return deco

def get(sensor_id) -> BaseStrategy: return _SENSORS[sensor_id]()
def list_ids() -> list[str]: ...

@register("log_regression_bands")
def _bands_v5():
    # mirrors FROZEN_SPEC in scripts/step_common.py — keep in sync (comment cites it)
    return LogRegressionBandsStrategy(window_years=5.0, buy_below_sigma=2.5,
                                      sell_above_sigma=2.0, require_ema_reclaim=True,
                                      stop_below_sigma=None)

DEFAULT_SENSORS = ["log_regression_bands"]
```

`snapshot()` on `LogRegressionBandsStrategy` (added alongside `predict`):
reuses already-fitted state — `z = (log(price) − line[-1]) / sigma`,
`ema_state` from `close[-1] vs ema_latest`, targets from existing
`band_level()`. ~15 lines, no new math.

## `workflow.py` — sequential chain (daily_prep template)

```
START → intake → strategy → fundamental → quant → reason → verdict → journal → END
```

## `nodes.py` — per node

```python
def intake_node(state):
    # tickers already resolved by CLI (--tickers OR ScreenedUniverseStorage.get_latest())
    for t in tickers:
        rows = get_technical_or_fetch(t, db_path)          # SQLite cache + Yahoo fallback
        if as_of: rows = [r for r in rows if r["date"] <= as_of]   # no-lookahead window
        windows[t] = PriceWindow(dates, closes)
    # errors on fetch failure → skip ticker, continue batch

def strategy_node(state):
    for t, window in windows:
        snaps = []
        for sensor_id in enabled_sensors:
            s = sensors.get(sensor_id)
            try:
                s.fit(Technical.from_raw(...))               # fit on data ≤ t−1
                snaps.append(s.snapshot(t, as_of, window.closes[-1]))
            except ValueError:                                # insufficient history
                errors.append((t, f"{sensor_id}: {e}"))
        snapshots[t] = snaps                                  # may be empty → verdict HOLD

def fundamental_node(state):
    for t in tickers:
        fund = get_cached_or_fresh(t)                         # daily_prep helper (import)
        valuation = ValuationSummary.from_fundamental(...)    # DCF base fair value
        earnings = EarningsPower.from_ticker(...)             # peak-EPS indicator
        news = get_company_news(t, days=10, max_results=15)   # finnhub, format via tools.py
        # deterministic evidence lines: margin trend, FCF trend, debt, TTM vs 5y EPS
        evidence = _build_evidence(fund, earnings)
        cause = _llm_classify(Server B, DECLINE_CAUSE_PROMPT, evidence + news,
                              fallback="UNCLEAR")             # short prompt — 7B is fine
        fundamentals[t] = FundamentalAssessment(..., advisory=state.replay)

def quant_node(state):
    for t in tickers:
        snap = pick_actionable(snapshots[t])                  # prefer non-HOLD; else max |z|
        if snap is None: caveats=["no sensor signal"]; continue
        br = BaseRateProvider().query(features=snap_features(snap))   # v1: insufficient_data
        upside = {**snap.targets, "dcf": fund.dcf_fair_value if present}
        if fund.decline_cause == "DISTRESS":
            distress_blocked = True; ev = None; size = 0.0
            caveats.append("DISTRESS decline cause — entry blocked regardless of signal")
        else:
            ev = br.p*upside_primary − (1−br.p)*mae_downside if br.status=="ok" else None
            size = vol_target_size(realized_vol, ev) if ev else None
            if br.status != "ok": caveats.append("base rates unmined — EV unavailable")
        quant_cases[t] = QuantCase(...)                       # pure Python, deterministic

def reason_node(state):                                        # Server A :8080
    for t:
        prompt = format_reason_input(quant, fund, snap)        # tools.py, numbers only
        out = _llm_with_retry(url_a, model_a, REASON_PROMPT, fallback=None, max_retries=2)
        reasoning[t] = ReasoningResult(narrative=out.text, flags=out.get("flags", []))
        # retry on empty output; on total failure → narrative="(reasoning unavailable)"

def verdict_node(state):                                       # Server A, structured JSON
    for t:
        resp = _llm_with_retry(url_a, model_a, VERDICT_PROMPT, fallback=HOLD_FALLBACK)
        parsed = _parse_llm_json(resp)                          # daily_prep pattern
        if not parsed or parsed["action"] not in {BUY,SELL,HOLD,SELL_ALL}:
            verdict = HOLD fallback + caveat "unparseable verdict"
        # DISTRESS hard gate (deterministic, not LLM):
        # cause==DISTRESS ∧ action==BUY → HOLD
        verdicts[t] = TradeDeskVerdict(...)

def journal_node(state):
    CREATE TABLE IF NOT EXISTS trade_decisions(
        id INTEGER PK, run_date, as_of, ticker, action, conviction,
        quant_json, verdict_json, reasoning, errors, scored INTEGER DEFAULT 0)
    INSERT one row per ticker (full blobs — auditability)
    write reports/{run_date}_{tickers}.md (verdict + quant case + caveats)
    print summary table to stdout
```

## `prompts.py` — shapes

- **DECLINE_CAUSE_SYSTEM** (Server B): *"Classify the cause of this decline as
  FLOW (sentiment/mechanical selling, fundamentals intact), DISTRESS
  (deteriorating margins/debt/cashflow), or UNCLEAR. Cite your evidence.
  Reply JSON: {cause, evidence[]}."*
- **REASON_SYSTEM** (Server A): trade-desk analyst role; weigh sensor
  dislocation vs decline cause vs quant case; **may veto a BUY but must cite
  specific numbers**; no new numbers may be invented.
- **VERDICT_SYSTEM** (Server A): strict JSON schema
  `{action, conviction, target_price, stop_loss, size_hint_pct, rationale,
  cited_inputs[]}`; rationale must reference ≥2 quant inputs; unparseable →
  HOLD downstream.

## `cli.py`

```
python -m src.agents.trade_desk [--tickers MCD] [--as-of 2026-07-10]
                                [--sensors log_regression_bands]
                                [--base-url-a http://localhost:8080/v1 --model-a <gguf path>]
                                [--base-url-b http://localhost:8081/v1] [--db data/stocks.db]
```

- No `--tickers` → read `ScreenedUniverseStorage.get_latest()`; `--as-of`
  implies `replay=True`.
- Preflight: `GET {url}/v1/models` on both servers; fail fast with
  "run scripts/start_servers.sh" message (since `LlamaServerManager` doesn't
  exist).
- Model A default = full GGUF path from `start_servers.sh`
  (create-agent pitfall #2).

## Edge cases handled

1. **No snapshots** (young ticker / fetch failure) → verdict HOLD with
   caveat, not an exception.
2. **DISTRESS gate is deterministic** — enforced in `verdict_node` code.
3. **`as_of` windowing** lives in `intake_node`, so replay (unit 14) reuses
   everything; fundamentals get `advisory=True`.
4. **EV=None is a first-class outcome** — prompts instruct the LLM to demand
   higher conviction when base rates are missing.
5. **Errors accumulate, never abort** the batch (daily_prep pattern),
   surfaced in journal + report.

## Rough edges flagged for implement

- ⚠️ `create-agent` and `run-agent` skills both reference
  `src.agents.server_manager` which **doesn't exist** — worth fixing
  separately; v1 works around it with CLI flags + preflight.
- ⚠️ v5 config is duplicated (registry vs `step_common.py`) —
  cross-referenced by comment; a shared frozen-config import is a later
  cleanup.
- ⚠️ Without base rates, every v1 EV is None. **Recommendation: build unit 7
  (setup library mining) immediately after this workflow's first replay**,
  since walk-forward entry events are already produced by the backtest engine.

## Ready for implementation

Sketch approved 2026-02. Next step: `implement` skill, building in order —
`signals/base.py` additions → `sensors.py` → `state.py` → `workflow.py` →
`nodes.py` (+ prompts/tools) → `cli.py` → tests per the plan's Testing section.