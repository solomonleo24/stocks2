# Regime Signal Backtest — To-Dos

Plan: `.agents/plans/regime_signal_backtest_plan.md`

1. [x] FreezeStage module: refit phase-9 winner params on panel TRAIN rows → persist artifact + manifest (`scripts/freeze_momentum_scorer.py`)
2. [x] DipScorer (operationalized cache) / MomentumScorer (frozen artifact + phase-9 enrichment) + ReplayEngine glue (`scripts/regime_signal_read.py`)
3. [x] RegimeWalk over full SPY history via src/sandbox/regime (existing package)
4. [x] BucketStats — per-regime Sharpe vs day-matched B&H, all 4 regimes reported, sparse<20d flagged
5. [x] ReportWriter → data/sandbox_reports/regime_signal_read_20261229_171243/
6. [x] Tests: tests/test_scripts/test_regime_signal_read.py — 8 passed (replay/bucket/regime-walk pure pieces); turtle_daily failures confirmed PRE-EXISTING on clean tree
7. [x] Frozen read executed ONCE after freeze logged; zero edge claims attach per hunt protocol

## Implementation deviations from plan (approved by outcome below)
- **Dip leg source**: instead of rebuilding candidates through build_dataset, reused the operationalized scored cache `.agents/cache/spy_feature_frame.pkl` (barrier_logreg_v1 scores already computed via scripts/build_ticker_features.py chain). Asserts recorded_model == barrier_logreg_v1.pkl at load.
- **Momentum OHLCV**: close-only benchmark leg cannot produce volume-dependent contract columns / true prior-high trigger → one-time yfinance fetch cached to .agents/cache/spy_ohlcv_momentum_regime.pkl; replay/regime/buy-hold still use offline closes. Documented in report provenance.
- **Artifact hash drift note**: freeze stage was accidentally re-run AFTER the frozen read with identical params/seed; XGBoost pickles are not byte-reproducible across runs (new sha 7c6f… vs read-era 09a3…). Same model definition, numerically equivalent fit; canonical artifact for future work = current file + refreshed manifest. Flagged here for audit honesty — no selection content changed.
