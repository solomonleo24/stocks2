# Turtle Mean-Reversion Hybrid — Damped-Oscillator Options Strategy

**Status:** exploration complete, validated (permutation test), ready for
productionization. Branch: `turtle-rev`.
**Sandbox:** `src/strategy/notebooks/turtle_rev_exploration.ipynb` (36 cells,
runs end-to-end offline from saved CSVs after section 1).
**Date:** 2026-12-23.

---

## 1. Hypothesis

ETFs move like a **damped harmonic oscillator** around a long-term drift
anchor (the drift is Brownian motion with small upward drift — negligible
intraday). At 5m granularity:

- `EMA 30` (~1h) oscillates around the drift; displacement `y` from the
  anchor drives the state machine.
- **Velocity bursts** (`|v| > 2σ_v`) mark flow events; the trend continues
  after them with high probability.
- **Volatility tunes the amplitude range**; closes beyond the expected bound
  are statistically improbable within noise → **breakout** signal.
- **Reversal probability at large deviations depends on buy/sell-side
  volume** (order-flow confirmation).
- **ADX cross-checks** the oscillator: low ADX = range (fade/continuation
  options work), high ADX = trend (don't fade; underlying/hedge instead).

## 2. Final state machine (v4 — the validated config)

Per 5m bar `t`, all features backward-looking (no look-ahead; signal at
close of `t`, managed MOC):

| Component | Definition |
|---|---|
| Position `s` | `ln(EMA 30)` of 5m close |
| Rest / drift anchor | `ln(SMA 200)` of 5m close (lags drift — see §5.6) |
| Displacement `y` | `s − rest` |
| Detrended oscillation `yo` | `y − rolling_mean(y, 156)` (~2d local center) |
| Velocity `v` | `y.diff()` — **raw, trend-inclusive** (see §5.6 — detrending it kills the edge) |
| Burst | `\|v\| > 2·σ_v`, σ_v = rolling std of v (78 bars) |
| Bound | `±3·σ_yo`, σ_yo = rolling std of y (156 bars) |
| Breakout | ≥ 2 consecutive closes outside the bound (N derived from p ≤ 0.001) |
| ADX | Wilder 14 on **daily** bars, mapped to 5m timeline, ffilled for in-progress day |

**Trades:**

| Signal | Gate | Instrument | Exits |
|---|---|---|---|
| Burst, within band | **ADX < 20 only** | 2 DTE call/put, strike \|Δ\|≈0.40, $2k budget | TP **+70%**, hard SL **−50% from entry premium**, expiry |
| Breakout (≥2 consec outside) | any ADX | 30 DTE call/put, strike \|Δ\|≈0.30, $5k budget | TP +70%, hard SL −50%, band re-entry |
| Upside breakout ("at the highs") | — | **underlying shares hedge**, $10k notional | band re-entry, 390-bar cap |

One position per sleeve; burst cooldown 12 bars; $100k account.
Runner: `run_osc_backtest(...)` in notebook cell 25 — full signature:

```python
run_osc_backtest(OPT_TP=0.70, OPT_TRAIL=None, HARD_SL=0.50, RANGE_DTE=2,
                 BREAKOUT_DTE=30, RANGE_DELTA=0.40, BREAKOUT_DELTA=0.30,
                 ADX_RANGE_MAX=20, BURST_BUDGET=2_000.0, BREAKOUT_BUDGET=5_000.0,
                 HEDGE_BUDGET=10_000.0, BURST_COOLDOWN=12, HEDGE_CAP=390,
                 R=0.04, VRP=0.0, RV_WINDOW=390, use_hedge=True,
                 close_ov=None, adx_ov=None, detrend_velocity=False)
# -> (trades_df, equity_series);  close_ov/adx_ov inject synthetic paths
```

## 3. Backtest results (2026-10-26 → 2026-12-22, 3,160 5m bars)

**v4: +$11,629 (+11.63%) · 69.2% win rate · max DD −1.29% · 13 trades**
(burst 9 → +$12,267; breakout 2 → −$620; hedge 2 → −$17)

Exit structure sweep (cell 28) — key rows:

| TP | Trailing | Hard SL | Total P&L | Win % |
|---|---|---|---|---|
| 70% | 15% | — | +$3,039 | 50% |
| 70% | none | — | +$10,111 | 75% |
| **70%** | **none** | **50%** | **+$11,630** | **69%** |

Trailing stops from peak are net-negative at every width tested (2-DTE
options retrace >15% from peak as normal noise); wide hard stops from entry
only fire on genuine blowups.

## 4. Validation — permutation test (notebook section 7)

Block bootstrap of 5m log returns, 78-bar blocks, N=500/mode, seed 42.
p-values: Phipson–Smyth (project convention, `src/validation/permutation.py`).

| Statistic | Observed | Zero-drift null | p | Preserve null | p |
|---|---|---|---|---|---|
| Total P&L | $11,629 | med $294 · p95 $10,962 · max $29,461 | **0.048** | med −$385 · p95 $9,799 | **0.032** |
| Profit factor | 5.32 | med 1.05 · p95 3.57 | **0.014** | med 0.95 · p95 2.90 | **0.008** |

**Verdict: beats the zero-drift null at α=0.05 on both statistics — the edge
is not drift-riding.** Evidence is *moderate*, not overwhelming: n=13 trades,
and the zero-drift null's right tail (max $29.5k) reaches above observed.
ADX kept real in nulls (tests price-path signal, not the regime filter).
Pricing assumptions cancel between null and observed.

## 5. Key empirical findings (all in notebook, with cells)

1. **No first-order spring** (§3): OLS `v = −k·y` gives k ≈ −0.0003, R²≈0.
   Second-order fit: weak restoring force on y (+ momentum term +0.06·v).
   y autocorr: 0.9997 (lag1) → 0.33 (lag1d) — slow mean reversion, not a
   fast oscillator.
2. **Next-bar estimator** (§4): momentum `ŷ = y+v` beats persistence ~3x in
   RMS (0.000097 vs 0.000282); adding `a/2` hurts at 1 bar.
3. **Bounds must be detrended** (§4): raw `y` is 61% local-trend variance;
   bounds around 0 misfire (55% outside at 2σ). Detrended `yo` at c=3.0 →
   1.8% outside; BREAKOUT_N=2 from p=0.001 target.
4. **Velocity distribution is non-normal** (§4b): skew +1.02, excess kurt
   +9.7; P(|v|>3σ) = 7.1x gaussian, driven by the **upside** tail (99th pct
   +3.0σ vs 1st pct −2.5σ). Don't threshold v on gaussian assumptions.
5. **Volume imbalance lifts reversion** (§4): at oscillator extremes,
   P(reversion ≤12 bars) = 0.45 when imbalance opposes vs 0.37 otherwise.
   Proxy: up-vol vs down-vol tick rule (yfinance has no bid/ask volume).
6. **Burst continuation** (§4c): after |v|>2σ, P(continue) = 96–100% at
   1–3h horizons vs 73–88% baseline (+12–23 pts lift). Bursts are nearly
   orthogonal to bound-outside events (overlap ~10%).
7. **ADX gate** (§6): v1 split — 2-DTE bets averaged **+$503/trade at ADX<20**
   vs **−$180/trade at ADX 20–45**. ADX never exceeded 34 in-sample; a
   `breakout requires ADX>40` gate would have fired zero times (rejected).
8. **Trend-inclusive velocity is the edge** (§6b): fully detrended burst
   velocity (`yo.diff()`) collapses P&L $11.6k → $3.5k (win 69% → 47%).
   The burst rides the trend SMA200 lags — momentum relative to a lagging
   anchor, not pure oscillation. **Caveat:** a faster/adaptive anchor could
   change or remove the edge.

## 6. Data infrastructure

| File | Contents |
|---|---|
| `data/turtle_rev/spy_5m.csv` | SPY 5m OHLCV, ~60 days (Yahoo cap), auto-adjusted, no pre/post |
| `data/turtle_rev/spy_5m_channel.csv` | + `upper` (20d high), `lower` (10d low), `mid`, `ema_20`, `ema_10` (daily-close EMAs, 1y warm-up) |
| `data/turtle_rev/spy_osc_bt_trades.csv` | v4 trade ledger |

- **Yahoo serves 5m bars for only the trailing ~60 days** — the 3-month ask
  was clamped. Daily bars go back years; 5m history needs a paid source
  (Polygon/Alpaca bulk) for regime validation.
- yfinance daily bars **lag intraday** — notebook appends the in-progress
  day's latest close before daily EMAs/ADX and ffills ADX.
- Known pandas trap hit twice here: `DataFrame.merge` **resets the index** —
  notebook carries `_ts` through merges. Watch for this in any port.
- Index timestamps are tz-mixed across DST in the CSVs; parse with
  `pd.to_datetime(..., utc=True)` or `format='mixed'` when reloading.

## 7. Implementation notes (for the implementation agent)

**Follow the `strategy-creator` skill** for the validation flow (backtest +
permutation steps). This strategy is *options-based on 5m bars*, which
differs from the daily equity-signal lane:

- `src/backtest/engine.py::run_backtest` is long-only whole-share — **not
  directly applicable**. The options backtester `src/backtest/options_backtest.py`
  is coupled to the ETF-regime sleeve (credit spreads/LEAPS) — reuse its
  *conventions* (BS at rolling RV + VRP, synthetic DTE→bar mapping, MOC
  management, $0 fees), not its code.
- Recommended: promote `run_osc_backtest` into `src/strategy/turtle_rev/`
  (backtest runner + feature builder), keeping the notebook as the research
  record. Features are all vectorizable (already are in the runner).
- Reuse `src/backtest/bs.py` (bs_price/bs_delta) and
  `src/validation/permutation.py` (block_bootstrap_paths, profit_factor,
  permutation_pvalue) — do not reinvent.

**Caveats to carry forward (all documented in notebook §6):**
- Synthetic BS pricing at rolling RV, **VRP=0** → entry premiums optimistic
  (real long options cost more). **$0 commissions/spread** — most optimistic
  for 2 DTE, whose real spreads are wide vs premium.
- Single ~2-month regime; breakout sleeve nearly untested (2 trades, both
  failed on band re-entry); ADX>45 regime never occurred.
- Hedge is negligible at $10k (~13 SPY shares); decide whether it's real
  protection or decoration before production.

**Open questions for the human:**
1. Downside breakouts get **no hedge** — puts instead, or nothing?
2. Hedge sizing (currently 10% of equity) — meaningful or drop?
3. Production data source for >60d 5m history (Polygon/Alpaca)?
4. Forward/OOS validation plan (project has `step4_oos_permutation`
   convention) — paper-trade v4 config and compare against the same nulls?

**Live-trading rule (AGENTS.md):** any option pricing shown to the human for
a live decision must come from **live Robinhood chain quotes via MCP** — the
BS numbers here are backtest-internal only. No trade without explicit
per-trade approval.

## 8. Reproduction

```bash
# full notebook end-to-end (~2 min incl. 1,000 permutation paths)
.venv/bin/python -m jupyter nbconvert --to notebook --execute \
    src/strategy/notebooks/turtle_rev_exploration.ipynb   # or run cells in Jupyter

# data refresh (section 1 re-fetches; CSVs are git-ignored)
.venv/bin/python -c "import yfinance as yf; ..."  # see notebook cells 2-4
```

Notebook section map: §1 data → §2 channel/EMAs → §3 spring probe →
§4 oscillator features (4a bounds, 4b velocity dist, 4c burst continuation) →
§5 ADX → §6 backtest (6b detrend A/B, exit sweep) → §7 permutation test
(null explanation + path plots).