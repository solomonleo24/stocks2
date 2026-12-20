---
name: strategy-creator
description: Create a new signal strategy compatible with the walk-forward backtest engine and validation flow. Use this skill to implement new strategies in src/signals/, write their tests, and run the backtest / permutation-test steps.
---

# Strategy-Creator Skill — New Signal Strategies

Use this when building a new trading signal strategy that plugs into the
backtest engine (`src/backtest/`) and the 4-step validation flow
(`scripts/step1..step4`).

## 1. Create the Strategy

Subclass `src.signals.base.BaseStrategy`. Reference implementations:
`src/signals/log_regression_bands.py` (v5, current best) and
`src/signals/regression_bands.py` (v1, kept as A/B control).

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

## 4. Run the Backtests and Permutation Tests

The 4-step flow lives in `scripts/` (one step per file, human check-in
between steps). **Before running, point the flow at your strategy** by
editing `FROZEN_SPEC` / `FROZEN_ENGINE` in `scripts/step_common.py`:

```python
FROZEN_SPEC = StrategySpec(
    cls=MyStrategy,
    params=dict(window=100, threshold=2.0),
)
FROZEN_ENGINE = dict(tp_half_sigma=2.0, tp_full_sigma=None, target_vol=0.15)
```

Engine kwargs reference: `position_fraction` (entry sizing, fraction of
available cash), `target_vol` (vol-targeted entries), `tp_half_sigma` /
`tp_full_sigma` (partial TP ladder — requires `band_level()` overrides),
`stop_loss_pct` (exit everything when price falls that far below the
average entry; checked at every open/close evaluation). Fills happen at
the evaluated price: a signal at the open fills at the open, a signal at
the close fills at the close.

Then run the steps (each saves `results/step*_*.csv` and prints a
check-in prompt):

```bash
# Step 1 — observed backtest on the train era (2007–2024):
.venv/bin/python scripts/step1_train_backtest.py --tickers AAPL,MCD,NVDA

# Step 2 — permutation test of a target year (real warmup into day 0 +
# block-bootstrap year; warmup = strategy's required_lookback_years):
.venv/bin/python scripts/step2_annual_permutation.py --tickers AAPL,MCD \
    --test-year 2025 --probe-only          # fast observed-only probe first
.venv/bin/python scripts/step2_annual_permutation.py --tickers AAPL,MCD \
    --test-year 2025 --n-paths 300         # full run (background recommended)

# Step 3 — out-of-sample validation 2025 → present + pre-registered verdict:
.venv/bin/python scripts/step3_oos_validation.py --tickers AAPL,MCD

# Step 4 — same permutation protocol applied to the 2025 → present window:
.venv/bin/python scripts/step4_oos_permutation.py --tickers AAPL,MCD \
    --n-paths 300
```

Long permutation runs (background pattern):

```bash
TQDM_DISABLE=1 nohup .venv/bin/python scripts/step2_annual_permutation.py \
    --n-paths 300 > /tmp/step2_perm.log 2>&1 &
```

Ad-hoc single backtest (no flow):

```python
from src.backtest.engine import run_backtest
result = run_backtest(MyStrategy(), frame, ticker="AAPL",
                      cash=10_000, target_vol=0.15)
print(result)  # stats, trade log, buy & hold benchmark
```

## 5. Reading the Results

- **Primary metric is profit factor** (exposure-invariant), not Sharpe —
  the strategy's high cash exposure distorts Sharpe (findings §5.7).
- Step 2/4 output: observed PF vs. null PF distribution + one-sided
  p-value. A new strategy must beat the block-bootstrap null
  (`p < 0.10`) before the OOS window is worth spending.
- Step 3 verdict is pre-registered: PASS = validation PF ≥ 1.0 AND no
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
  permutation gate (see `.agents/plans/strategy_validation_plan.md`).