# Regime Filter Plan

## Problem statement

Build a simple, ticker-agnostic daily-close **regime classifier** that maps price
data → four regimes (Drift up / Pullback / Bear / Sideways) and routes each read to
a **regime-specific engine** inside the options sandbox. v1 is a single-ticker CLI
emitting one signal envelope per run, with DriftRevEngine registered as an engine
and the other three engines stubbed. Engines gain real strategies incrementally;
the router never needs code changes to add a regime/engine pairing.

## Design decisions (approved 2026)

1. **Pullback sharp-drop threshold = −10%** off the 1-month high. Other thresholds:
   `trend_3m ≥ +5%` ("clearly positive"), bear drawdown ≥ 15%. All live in one
   pydantic config — nothing hardcoded inline.
2. **Engines live in the sandbox** (`src/sandbox/strategies/`) so they inherit the
   backtest harness, pricing, promotion bridge for free. The classifier/router/CLI
   live in a new thin package `src/sandbox/regime/`.
3. **v1 scope: single ticker**, CLI emits one `SignalEnvelope`, all engines except
   drift are no-op stubs.
4. **DriftRevEngine becomes one of the regime engines.** It registers under
   `DRIFT_UP` as its home regime. Note the tension it carries internally: the
   engine's own z-score table bands sleeves across *its* four regimes (including
   dip tiers). Resolution for v1: the outer gate decides *whether* DriftRevEngine
   runs at all; when it runs, its internal classification still drives sleeve
   banding unchanged. Whether to retire its internal regime or feed it this
   filter's read is deferred until after backtests.

## Rule table (coded precedence order)

Evaluated top-down; first match wins:

| Order | Regime | Rule |
|-------|--------|------|
| 1 | **BEAR** | close < SMA200 AND (trend_3m < 0 OR drawdown ≥ 15%) |
| 2 | **PULLBACK** | close > SMA200 AND off_high_1m ≤ −10% |
| 3 | **DRIFT_UP** | close > SMA200 AND trend_3m ≥ +5% |
| 4 | **SIDEWAYS** | everything else |

## Data structures

```python
RegimeFeatures          # computed per ticker/day
    close: float
    sma_200: float
    trend_3m: float     # pct change over ~63 trading days
    off_high_1m: float  # % below 1-month high (negative)
    drawdown: float     # % below rolling peak (for bear rule)
    as_of: date

RegimeRead              # classifier output
    regime: Regime      # enum: DRIFT_UP | PULLBACK | BEAR | SIDEWAYS
    features: RegimeFeatures

SignalEnvelope          # engine output, router → consumer contract
    ticker: str
    regime: Regime
    engine: str         # registered engine name ("drift", "stub:...")
    action: str         # HOLD for stubs; real actions later
    confidence: float
    rationale: str
    as_of: date

RegimeConfig            # pydantic — all thresholds tunable
    sma_period=200, trend_window=63, trend_min_pct=+0.05,
    pullback_drop_pct=-0.10, bear_drawdown_pct=0.15
```

## Unit operations

| Block | Location | Input | Output | Transform |
|-------|----------|-------|--------|-----------|
| **FeatureCalculator** | `src/sandbox/regime/features.py` | daily bars (`pd.DataFrame`, closes/dates) | `RegimeFeatures` | Pure functions over the frame — SMA, 3m pct change, 1m high deviation, rolling-peak drawdown. Mirrors `calc_sma` conventions in `src/technical/calculations.py`; fully pytest-able on synthetic series. |
| **RegimeClassifier** | `src/sandbox/regime/classifier.py` | `RegimeFeatures` + `RegimeConfig` | `RegimeRead` | Ordered precedence rule table above. Single source of truth for regime logic; no engine-specific knowledge. |
| **Engine registry / Router** | `src/sandbox/regime/router.py` | `RegimeRead` | engine dispatch or NO_SIGNAL | Dict `{Regime: EngineSpec}`. Unregistered/unmatched regime → explicit `HOLD/no-op SignalEnvelope` with reason. Adding a pairing = one registry entry. |
| **DriftRevEngine (registered)** | existing `src/sandbox/strategies/drift_rev.py` | sandbox `Context` | orders (unchanged) | No code change to the engine itself; wrapped/adapted by the router so it can be invoked from the regime CLI path. Internal z-score banding untouched (decision #4). |
| **Stub engines ×3** | `src/sandbox/strategies/regime_stubs.py` | params dict | `SignalEnvelope(HOLD)` | Placeholder classes implementing `Strategy.on_bar` contract minimally, one per PULLBACK / BEAR / SIDEWAYS, ready to receive real strategies later. |
| **CLI** | `src/sandbox/regime/__main__.py` | `--ticker X [--config overrides] [--json]` | printed envelope + exit code | Loads bars via `load_or_download` (`src/sandbox/data/cache.py`), runs features → classify → route → emit. Warmup guard: < 200 trading days of history → refuse with clear error. |

## Flowchart

```mermaid
flowchart TB
    A[("Daily closes<br/>sandbox cache · load_or_download")]
    B["FeatureCalculator<br/>features.py"]
    RF["RegimeClassifier<br/>classifier.py<br/>(precedence rule table,<br/>RegimeConfig thresholds)"]
    REG[/"RegimeRead"/]
    R{"Router · registry<br/>router.py"}
    E1["DriftRevEngine<br/>(registered under DRIFT_UP;<br/>internal z-banding unchanged)"]
    E2["Stub: pullback"]
    E3["Stub: bear"]
    E4["Stub: sideways"]
    NS["No-op HOLD envelope<br/>(unmatched regime fallback)"]
    SIG[/"SignalEnvelope"/]
    OUT(["stdout --json / consumer:<br/>verdict pipeline, promote CLI,<br/>flip log vs prev run"])

    A -->|"pd.DataFrame (bars)"| B
    B -->|"RegimeFeatures"| RF
    RF --> REG
    REG --> R
    R -->|"DRIFT_UP"| E1
    R -->|"PULLBACK"| E2
    R -->|"BEAR"| E3
    R -->|"SIDEWAYS"| E4
    R -.->|"no match"| NS
    E1 & E2 & E3 & E4 --> SIG
    NS --> SIG
    SIG --> OUT
```

## Test plan

- `tests/sandbox/test_regime_classifier.py` — synthetic price series pinning every
  rule-table branch incl. precedence edge cases (e.g. below SMA with positive
  trend → BEAR only via drawdown/trend clause; above SMA + −9% high drop → not
  PULLBACK).
- Registry smoke test: each enum member routes to exactly one engine or the
  documented no-op fallback.
- CLI smoke test on a cached symbol with monkeypatched data loader.

## Out of scope for v1

- Multi-ticker batch mode and scheduled/night-check integration.
- Replacing DriftRevEngine's internal z-score classification (deferred, decision #4).
- Real strategy logic in the three stub engines.
- Backtesting the classifier itself against forward returns (future validation pass).