# Unified Setup Labels Plan — momentum/reversion × long/short candidate classification

Status: IMPLEMENTED 2026-XX (all units landed; tests/test_signals green incl.
t_new suites test_setups.py + unified-mode dataset tests).
Prerequisite bug FIX shipped: `barrier_labels` now records the ACTUAL exit-bar
date in `t_exit` (barrier-fill or timeout), regression-tested.

## Problem statement

The labelling code (`src/signals/labels.py`) labels one long-only dip trade family
(`y_barrier ∈ {+1,−1,0}`), and the momentum mirror lives separately in
`src/ml_momentum`. We need ONE framework that defines four declarable setup classes
(momentum/reversion × long/short) from criteria tables, evaluates them at close of
signal day t with no lookahead, and labels every surviving candidate with an
outcome-relative **1 / 0 / −1** under direction-aware barrier geometry — so a single
meta-labeler target means "did the bet pay off" across all classes.

## Settled decisions (from planning review)

- **D1 — Thresholds are intentionally asymmetric:** momentum ±0.5, reversion ∓1.5.
  The old frozen ±1.5 for momentum (`.agents/notes/ml_phase9_momentum.md`) is
  superseded; document it, don't preserve it.
  **AMENDED then REVERTED 2026-12-30:** momentum was briefly bumped to ±1.0 sigma,
  then reverted back to this original ±0.5 after the q60 head-to-head comparison
  (`notebooks/q60_method_comparison.ipynb`) showed no edge at 1σ on refreshed data.
  Registry/tests are verbatim D1 again.
- **D2 — Two-part stretch condition (recency kept):** the z-score must have been
  stretched beyond its threshold *somewhere within the last N bars* (rolling-max/min,
  default N=5, matching legacy `select_signal_rows`) **AND** a qualifying trigger bar
  fires at t against prior day's high/low. Per-bar z comes from the trailing
  distribution ending at each bar (`z_w = (C_t − SMA_w,t)/SD_w,t`, as produced by
  `feat_stretch_reversal`). Momentum uses the same rolling recency semantics with
  its own ±0.5 thresholds on its side. Legacy functions stay untouched; new selector
  reproduces their behavior exactly.
- **D3 — No cross-class dedupe.** Each setup class emits its own candidate rows;
  one ticker-day may yield multiple setups. Overlap suppression ("one open trade")
  keeps applying only WITHIN a single selected candidate timeline, exactly as today.
  Labels assign 1/0/−1 per row based on what happens next for THAT setup's direction.
- **D4 — Short modeling economics out of scope v1** (no borrow costs/gating), but
  shorts are still built and labeled via mirrored geometry as a data-science exercise.

## Setup criteria table (the declarable specs)

| Class | Direction d | Stretch within last N bars (default N=5) | Trigger bar at t | Bet |
|---|---|---|---|---|
| `mom_long`  | +1 | max(z_20, N) > +0.5  | close_t > prior day's high (continuation up)  | overextension continues |
| `mom_short` | −1 | min(z_20, N) < −0.5  | close_t < prior day's low  (breakdown down)   | downtrend run continues |
| `rev_buy`   | +1 | min(z_20, N) < −1.5  | close_t > prior day's high (reclaim)          | snaps back to trend mean |
| `rev_short` | −1 | max(z_20, N) > +1.5  | close_t < prior day's low  (fails back down)  | stretched-up move reverts |

Every spec reduces to `{name, direction ±1, z_col="z_20", z_side above/below,
threshold, lookback_days=N, trigger_side up/down}` — one parameterized dataclass,
four defaults. The rolling-max/min implements "stretched on its side somewhere in
the last N bars"; the trigger stays strictly at bar t.

## Labeling contract: how 1 / 0 / −1 is assigned

For each signal row t with direction d, entry E = open(t+1), σ = vol_20 known at t:

1. Build barriers in TRADE space. Longs (d=+1): target at `E·(1+p·σ√H)`, stop at
   `E·(1−s·σ√H)`. Shorts (d=−1): mirror around E — target BELOW entry, stop ABOVE.
   Defaults p=1.0, s=1.5 units of holding-period vol; H=40 bars scanned starting
   WITH the entry bar (unchanged).
2. Scan t+1 … t+H exactly as today: gap-through-barrier fills at the OPEN; same-bar
   double touch assumes STOP FIRST (conservative); timeout exits at close of t+H.
3. Outcome is measured in trade space ("did the bet make money"), never raw price
   direction — a short that drops into its lower target scores **+1**.
4. Outputs per row (aligned length, NaN where unlabelable):
   - `y_barrier` ∈ {+1 profit first, −1 stop first, 0 neither} (outcome-relative)
   - `y_ret = d · (exit_fill/E − 1) − cost_roundtrip` (net return OF THE TRADE)
   - `y_meta = 1{y_ret > 0}`
   - `t_exit` — **FIXED**: actual exit bar date (barrier fill bar or timeout bar),
     previously always idx[t+H]; feeds overlap suppression + purging.
   - audit cols (`entry_price/upper/lower/exit_price`) now direction-aware;
     comparators `y_fixed`, `y_vol_scaled` mirror by d too so all comparisons stay honest.

## Unit operations

| # | Block | Input | Output |
|---|---|---|---|
| 2b | **`barrier_labels` t_exit fix** (prerequisite bugfix) | OHLCV | y frame with correct `t_exit` per row; regression test asserts early barrier fill < timeout date |
| 1 | **Setup spec registry** — new `src/signals/setups.py`: frozen dataclass `SetupSpec` + `DEFAULT_SETUPS: dict[str, SetupSpec]` | params (name, d, z_col/side/threshold, trigger_side) | validated specs; no pandas |
| 2 | **Direction-aware labels** — extend `build_labels(ohlcv, directions=pd.Series[int])` (default all +1 → backward compatible): mirrored barriers for d=−1 | OHLCV + per-bar direction series | y frame per contract above |
| 3 | **Vectorized setup selector** — `select_setup_rows(df, spec=None, features=None)` in `setups.py`: rolling-max/min stretch within lookback AND trigger bar evaluated at t (bars ≤ t only); emits one row per qualifying (date, class) pair | normalized OHLCV (+ feature columns incl. z_20) | `SetupSelection` DataFrame[date × {setup_class, direction}] — multi-class allowed per D3 |
| 4 | **Dataset glue** — extend `dataset.build_dataset(..., setups=list[SetupSpec]=DEFAULT four, overlap_scope="per-setup")`; cleaning steps unchanged; overlap busy_until computed inside EACH setup timeline only (D3); X keeps feature columns; y gains `setup_class`, `direction` cols (and optionally promoted into X as categoricals when training a unified model — flag `class_as_feature=False` default) | ticker/ohlcv + specs | cleaned `Dataset(X, y)` over the UNION of candidate rows across selected classes |
| 5 | **Backward-compat shims** — `labels.select_signal_rows` and everything in `src/ml_momentum` stay byte-identical; `ml_momentum.selection.MOMENTUM_Z_THRESHOLD=1.5` gets a docstring note that v2 default is ±0.5 (D1). No import changes either way (isolation contract preserved) | — | existing tests keep passing untouched |

## Flowchart

```
 daily OHLCV ──┬────────────► feature_frame ───► X features (z_20 = trailing dist @ t)
               │                                      │
               │            ┌─────────────────────────▼─────────────────────────┐
               │            │ setups.py :: SetupSpec registry                   │
               │            │   mom_long(+1, z>+0.5, up-trigger)                │
               │            │   mom_short(−1, z<−0.5, dn-trigger)               │
               │            │   rev_buy (+1, z<−1.5, up-trigger)                │
               │            │   rev_short(−1, z>+1.5, dn-trigger)               │
               │            └──────────────┬────────────────────────────────────┘
               │                           │ vectorized criteria eval per spec (no dedupe, D3)
               │                           ▼
               │        SetupSelection: DataFrame[date × {setup_class, direction}]
               │                           │                       │
               │             directions ───┤                       │ class/direction carried to y
               │                           ▼                       │
               ├───────► build_labels(ohlcv, directions=…) ◄───────┤
               │                 │  mirrored barrier geometry for d=−1   (D4: no borrow model)
               │                 │  gap=open fill · stop-first on tie · timeout @ close t+H
               │                 ▼
               │     y frame: y_barrier(+1/0/−1 trade-space outcome),
               │              y_ret = d·(exit/E−1) − cost,
               │              y_meta, t_exit (FIXED exit-bar date), audit cols,
               │              y_fixed / y_vol_scaled (mirrored comparators)
               │                 │
               ▼                 ▼
        setup_dataset cleaning pipeline:
          · labelable rows only         · one-open-trade PER SETUP TIMELINE (busy_until)
          · no-NaN across X/y/windows   · degenerate-column drop (unchanged)
                       │
                       ▼
            Dataset(X, y) — union over classes; y carries setup_class + direction;
            optional class-as-feature promotion for the unified meta-labeler
                       │
          ┌────────────┴─────────────┐
          ▼                          ▼
  train unified labeler       legacy paths untouched:
  (y = y_meta or y_barrier      labels.select_signal_rows,
   across all four classes)     src.ml_momentum.* (D1 note only)
```

## File-level change list

- `src/signals/setups.py` — NEW (spec registry + vectorized selector). No pandas beyond DataFrame plumbing.
- `src/signals/labels.py` — t_exit fix; `directions=` param on `barrier_labels`/`build_labels` (default long-only ⇒ old behavior byte-equal); comparator mirroring by d.
- `src/signals/dataset.py` — `setups=` / per-setup overlap in `build_dataset`; new cols on y. Signature stays backward compatible.
- `tests/test_signals/` — new tests: t_exit regression; mirrored barrier symmetry (short of a mirror-image series ≡ negated long outcome); spec-criteria truth tables incl. recency-window and NaN warmup rows; equivalence of `rev_buy` selection to legacy `select_signal_rows`; multi-class same-day emission; per-timeline overlap.
- `src/ml_momentum/*`, `labels.select_signal_rows` — untouched except one docstring note.

## Out of scope (v1)

Borrow costs / short feasibility gating (D4); threshold sweeps over ±0.5/∓1.5;
intra-bar stop refinement; live daily-wiring of the four classes into screening CLI.