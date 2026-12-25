---
name: strategy-creator
description: Create a new signal strategy compatible with the walk-forward backtest engine and validation flow. Use this skill to implement new strategies in src/signals/, write their tests, and run the backtest / permutation-test steps.
---

# Strategy-Creator Skill — New Signal Strategies

Use this when building a new trading signal strategy that plugs into the
backtest engine (`src/backtest/engine.py`) and the validation harness
(`src/validation/`).

## 1. Create the Strategy

Subclass `src.signals.base.BaseStrategy`.

Required interface:

```python
from src.signals.base import Action, BaseStrategy
from src.technical.dataclass import Technical

class MyStrategy(BaseStrategy):
    def __init__(self, window: int = 100, threshold: float = 2.0) -> None:
        # ALL tunables are constructor kwargs — the engine and the
        # permutation harness pickle strategies as StrategySpec(cls, params).
        ...

    @property
    def strategy_id(self) -> str:
        return "my_strategy"          # unique, stable, lowercase

    @property
    def required_lookback_years(self) -> float | None:
        return self.window_years      # or bars/252; None = use harness default (10y)

    def fit(self, technical: Technical) -> None:
        raw = technical.raw           # ONLY raw.dates / raw.close are populated
        # Compute indicator state, store on self.
        # Raise ValueError on insufficient data — the engine treats it as
        # "warmup, stay flat" and retries on the next bar.

    def predict(self, price: float) -> Action:
        # Map current price to Action.BUY / Action.HOLD / Action.SELL
        # using fitted state. Raise RuntimeError if not fitted.
        pass
```

Optional overrides:

- `bands_snapshot() -> dict` and `band_level(sigma_multiple) -> float | None`
  — expose a fitted line + σ so the engine's partial take-profit ladder
  (`tp_half_sigma` / `tp_full_sigma`) can work with your strategy. Without
  these, SELL always closes the whole position (v2 behavior).

## 2. Compatibility Rules (hard requirements)

The engine (`src/backtest/engine.py::run_backtest`) is a simple bar loop
with two evaluation points per bar — the open and the close — filling at
the evaluated price. Refits happen **only at the bar's close**, on a
rolling window (new close appended, oldest dropped, capacity from
`required_lookback_years`); open evaluations reuse the prior bar's fitted
state:

1. **No lookahead at the open.** At bar *t*'s open, the fitted state comes
   from data through bar *t−1*'s close. At bar *t*'s close, the fit
   includes bar *t*'s close and the fill happens at that same close
   (MOC-style) — never predict on anything beyond `technical.raw`.
2. **`predict()` is called twice per bar** (open, then close) and must be
   safe to call repeatedly — no side effects that assume one call per bar
   (state machines that advance per call will run 2× faster than intended).
3. **Fit every bar's close.** `fit()` runs on every bar (~4,500 calls for
   18y of daily data) on a rolling window. Keep it O(window), no I/O, no
   global state, deterministic.
4. **Only `technical.raw` is populated.** The engine builds a minimal
   `Technical` with `dates` (str) and `close` (float array) only — all
   indicator dataclasses are empty defaults. Fit against raw closes.
5. **One instance per run/ticker.** Strategies hold fit state on `self`;
   never share instances across tickers or runs.
6. **Picklable.** Constructor kwargs must be plain values (float/int/bool/
   str). The permutation harness runs strategies in
   `ProcessPoolExecutor` via `StrategySpec(cls=..., params={...})`.
7. **Raise `ValueError` when data is insufficient** (e.g. fewer than 30
   observations) — that is the engine's warmup signal, not an error.
8. **Long-only execution assumptions.** The engine is long-only, whole
   shares, allows add-ons (a BUY while long merges into the position and
   re-arms the TP ladder), and SELL-when-flat is a no-op. Don't emit
   signals that assume shorting.
9. **Declare `required_lookback_years`** so the engine can cap its rolling
   fit window; without it the full history is kept and refits slow down
   on long frames.

## 3. Test the Strategy

Add `tests/test_signals/test_<name>.py`. Minimum coverage:

- `fit()` raises `ValueError` on short history (warmup contract).
- `predict()` raises `RuntimeError` before fit.
- Signal thresholds fire exactly at the boundary (hand-computed fixtures).
- No lookahead: fitting on `close[:t]` then predicting on `close[t]` uses
  no information from bar `t` onward.
- Seed-free determinism: same input → same signals.

## 4. Run the Backtest and Permutation Tests

The harness lives in `src/backtest/` (engine) and `src/validation/`
(permutation protocol) — drive it directly, one human check-in per stage.

**Observed backtest** on any era of daily bars:

```python
from src.backtest.data import load_raw, to_ohlcv_frame
from src.backtest.engine import run_backtest

raw = load_raw("AAPL")
frame = to_ohlcv_frame(raw)
result = run_backtest(MyStrategy(window=100, threshold=2.0), frame,
                      ticker="AAPL", cash=10_000, target_vol=0.15)
print(result)  # stats, trade log, buy & hold benchmark
```

Engine kwargs reference: `position_fraction` (entry sizing, fraction of
available cash), `target_vol` (vol-targeted entries), `tp_half_sigma` /
`tp_full_sigma` (partial TP ladder — requires `band_level()` overrides),
`stop_loss_pct` (exit everything when price falls that far below the
average entry; checked at every open/close evaluation). Fills happen at
the evaluated price: a signal at the open fills at the open, a signal at
the close fills at the close.

**Permutation test** — block-bootstrap null paths via `StrategySpec`
(picklable; runs in a `ProcessPoolExecutor`):

```python
from src.validation.permutation import (
    StrategySpec, run_observed, run_null_batch, aggregate_null,
    permutation_pvalue, trade_metrics,
)

spec = StrategySpec(cls=MyStrategy, params=dict(window=100, threshold=2.0))
observed = run_observed(spec, frame)                 # real-data run
nulls = run_null_batch(spec, frame, n_paths=300)     # bootstrap paths
null = aggregate_null(nulls)
p = permutation_pvalue(trade_metrics(observed).profit_factor,
                       null.profit_factors)
```

Window helpers (`src/validation/annual.py`): `window_bounds`,
`warmup_window` / `warmup_frame` (real warmup into day 0 — warmup length
= the strategy's `required_lookback_years`), `resolve_lookback_years`.
Pre-register the protocol (test year / OOS window, n-paths, p-threshold)
**before** running; long runs are fine in the background.

## 5. Reading the Results

- **Primary metric is profit factor** (exposure-invariant), not Sharpe —
  the strategy's high cash exposure distorts Sharpe.
- Permutation output: observed PF vs. null PF distribution + one-sided
  p-value (`permutation_pvalue`). A new strategy must beat the
  block-bootstrap null (`p < 0.10`) before the OOS window is worth
  spending.
- The OOS verdict is pre-registered: PASS = validation PF ≥ 1.0 AND no
  trade worse than train-era worst AND DD within 1.2× train DD;
  zero validation trades = INCONCLUSIVE, never PASS.
- Small trade counts (1–3) are statistically meaningless — pool across
  the universe and treat short windows as sanity checks.

## Pitfalls

- **Forgetting `required_lookback_years`** — the harness falls back to a
  10-year warmup; if your indicator needs more, permutation day-0 state
  won't match the observed run.
- **Mutable default params or module-level caches** — break pickling and
  leak state across worker processes.
- **Using High/Low/Volume in `fit()`** — they're available in the frame
  but synthetic permutation paths fabricate High/Low with noise; signals
  keyed to intraday range pick up synthesis artifacts. Close-based
  indicators only.
- **Tuning after seeing permutation results** — the whole harness exists
  to test a *locked* config. Re-tuning is a separate cycle with its own
  permutation gate.