---
name: strategy-creator
description: Create a new signal strategy compatible with the options sandbox. Use this skill to implement new strategies in src/sandbox/strategies/, write their tests, and run the sandbox backtest, sweep, and permutation gate. (The walk-forward engine src/backtest and src/validation were deleted 2026-12-25; the sandbox is the only backtest path.)
---

# Strategy-Creator Skill — New Sandbox Strategies

The sandbox (`src/sandbox/`) is the only backtest engine. Strategies are
order emitters: `on_bar(ctx) -> list[Order]`, filled at the *next* close.
Strike selection goes through `src/sandbox/strategies/builders.py`; only
the engine changes cash or positions.

## 1. Create the Strategy

Subclass `src.sandbox.strategies.base.Strategy` in
`src/sandbox/strategies/<name>.py`:

```python
from src.sandbox.core.types import Leg, Order, Stock
from src.sandbox.strategies.base import Strategy

class MyStrategy(Strategy):
    def __init__(self, params: dict | None = None) -> None:
        super().__init__(params)
        self.window: int = self.params.get("window", 100)
        # ALL tunables are params-dict entries (plain values only).

    def on_bar(self, ctx) -> list[Order]:
        history = ctx.history()          # bars through today, never future
        spot = float(history["Close"].iloc[-1])
        if len(history) < self.window:
            return []                    # warmup: stay flat
        # ... compute signal from history / ctx.chain_builder / ctx.quote ...
        return [Order(legs=(Leg(Stock(ctx.symbol), 1),), tag="my-entry")]
```

Context (`src/sandbox/engine/harness.py::Context`): `ctx.date`,
`ctx.history()`, `ctx.chain_builder` (synthetic BS chain from the vol
model), `ctx.quote(instrument)`, `ctx.realized_vol(window)`,
`ctx.portfolio` (read-only view). Builders: `put_credit_spread`,
`spread_from_bands`, `strike_by_band`, `atr_contracts`, `pmcc_entry`.

Register it in `src/sandbox/run.py::STRATEGIES` (and in
`_WARMUP_STRATEGIES` if it needs multi-year pre-start history, e.g. the
5y regime regression).

## 2. Compatibility Rules (hard requirements)

1. **No lookahead.** `ctx.history()` is point-in-time (≤ today). Orders
   fill at the next close — decide on today's close, fill tomorrow.
   `test_no_lookahead.py` guards this; keep it green.
2. **State is per-instance.** One instance per run. Never share across
   runs/tickers; reset any entry/exit bookkeeping in `__init__`.
3. **Plain-value params only** — no module-level caches, no mutable
   defaults, no I/O in `__init__` or `on_bar`.
4. **Roll/exit rules live in the strategy** (TP, DTE rolls, stops);
   builders only construct entry orders.
5. **Close-based indicators only.** The vol model / chain is synthetic;
   signals keyed to intraday High/Low pick up synthesis artifacts.
6. **OTM-only option entries** — pause when the short strike is
   at/above spot (a deep-ITM spread is a financing position, not a
   premium sale).

## 3. Test the Strategy

Add `src/sandbox/tests/test_<name>.py`. Use the synthetic fixtures in
`src/sandbox/tests/conftest.py` (`make_market`, `business_days`) — no
network. Minimum coverage:

- Warmup: returns `[]` on short history.
- Gate logic fires / does not fire on hand-built paths.
- Determinism: same market → same order log.
- No margin breaches in `result.margin_events`.

## 4. Run the Backtest, Sweep, and Permutation Gate

```bash
.venv/bin/python -m src.sandbox.run --symbol SPY --start 2025-12-24 \
  --end 2026-12-24 --strategy <name> --cash 100000
# Sweep (tune / hold-out / stress): --sweep '{"param": [a, b]}'
# Permutation gate: --permutations 20 --seed 42
```

- Single run writes `data/sandbox_reports/<SYM>_<name>.md` + `.json`
  (metrics: CAGR, max drawdown, Sharpe, win rate, buy-and-hold).
- `--sweep` writes `*_sweep.json` (best tune-period params).
- `--permutations N` runs the baseline plus N walks with daily log
  returns shuffled and rebuilt from the starting price
  (`src/sandbox/analysis/permutation.py`); writes
  `*_permutation.json` with the one-sided p-value on Sharpe. A strategy
  must beat the shuffled null (p < 0.10) before OOS spending.
  Tuning after seeing permutation results is a separate cycle.
- Synthetic BS pricing tests strategy *logic* and relative behavior —
  not evidence of real profitability. Quote live RH chain numbers for
  any proposal (see `drift-rev` skill).

## 5. Reading the Results

- Read the trade-P&L-by-tag table, not just totals: a spread sleeve
  whose P&L is all roll losses is bleeding through rolls; deep-OTM
  synthetic spreads pay a bid-ask friction floor (~$6–7/contract) that
  is an artifact of the chain's spread floor, not signal quality.
- Small trade counts are statistically meaningless — pool across
  windows/tickers and treat short runs as sanity checks.
- Pre-register the protocol (window, n permutations, p-threshold)
  before running; long runs are fine in the background.
