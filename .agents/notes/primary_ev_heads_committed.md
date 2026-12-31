# Primary EV heads committed — momentum s1 + reversion s1.5 (2026-12-30)

## Decision

Two direct-EV regression heads are the **primary indicators** for stretched-entry signals:

| Registry key | Artifact | Setup | Rule |
|---|---|---|---|
| `momentum_long_s1` | `data/models/ev_reg_gbdt_huber_momentum_s1.pkl` | z_20 > +1.0σ, H=40 | predicted net EV > 0 |
| `reversion_buy_s1.5` | `data/models/ev_reg_gbdt_huber_reversion_s1.5.pkl` | z_20 < −1.5σ, H=40 | predicted net EV > 0 |

Code of record: `src/signals/primary_heads.py` (+ `tests/test_signals/test_primary_heads.py`).
Research trail: `notebooks/sigma_cfg_mom1_rev2p5.ipynb`. Manifest flags:
`data/models/ev_reg_manifest.json["primary_indicators"]`.

Margin rules (τ = OOF_bias + k·σ_err, k∈{0.25,…}) were tested and **not promoted**:
they cut fills ~20–30% without adding risk-adjusted edge on the validation era.

## Validation that earned promotion

`scripts/run_ev_walkforward_sandbox.py` — expanding quarterly folds from 2024-01-01
over NVDA/AMD/AMZN/META/AAPL/MSFT/GOOGL via the options sandbox engine
(`EvSignalStrategy`, registered in `src/sandbox/run.py`):

* Real OHLCV fills at next close, 10 bps slippage per side + $1/order; zero-cost default rejected.
* Point-in-time market views sliced at each fold end (no post-fold bars visible); force-liquidation lands on real quotes.
* One fresh strategy instance + window-scoped signal map per ticker × fold (no cross-fold state).
* Signals scored offline from frozen TRAIN-era artifacts only (`_med_/_mu_/_sd_/model`) — no refitting.

### Chained mode (DEFAULT — one continuous $100k account per ticker, full ≥2024 span)

`--mode chained`: heads are frozen TRAIN-era artifacts so a single full-window replay carries no refit leakage.

| Head | Mean ret % (3y) | Sharpe mean/acct | Median ret % | Accounts positive |
|---|---:|---:|---:|---:|
| **CONTROL buy-and-hold** | **+119.5** | **0.82** | — | 7/7 |
| mom_gbdt pred>0 | +105.7 | 0.78 | +94.3 | 7/7 |
| rev_gbdt pred>0 | +105.1 | 0.78 | +96.1 | 7/7 |

Per-ticker (mom_gbdt): NVDA +154%/0.85 · AMD +210%/0.91 · AMZN +77%/0.75 · META +94%/0.76 · AAPL +84%/0.89 · MSFT +20%/0.36 · GOOGL +100%/0.89.
Honest read: in this era the signal sleeves trail plain beta on BOTH return and Sharpe — inverse-vol sizing holds less exposure than buyhold. The heads' value proposition remains *selection within stretched entries* (win rate / EV per trade), not beating a bull-market hold.

### Fold mode (`--mode folds`, legacy; independent $100k accounts per ticker-quarter, 77 valid)

| Config | Mean ret pp/acct/qtr | Sharpe mean/acct | Max DD | vs buyhold control (+6.6pp / 0.70) |
|---|---:|---:|---:|---|
| mom_gbdt pred>0 | +8.04 | 0.90 | −1.6% | +1.4pp excess return |
| rev_gbdt pred>0 | +6.03 | 0.75 | −1.5% | ≈ beta (below control) |

**Honest caveats carried into any sizing decision:** single era (2024–26 AI bull),
7-ticker sample; pooled-dollar Sharpe benefits from cross-account diversification and is not a
single-sleeve number; reversion trails same-window buyhold on raw return in this window — its
promotion rests on OOF IC and bucket spread, not walk-forward alpha. Multi-era replication before capital beyond research stakes.

## Methodology lessons logged during validation

1. **Sharpe must be per-account.** Averaging normalized equity paths across N independent accounts cancels variance (~√N shrinkage) and manufactured a fake 5.3 "strategy" Sharpe; true per-account mean was ~0.9. Both numbers are now reported separately (`sharpe_mean_per_account` vs `portfolio_sharpe_pooled_dollars`).
2. **`MarketData.load_or_download` OVERWRITES cache** when the requested window isn't covered — never call it with fold-scoped end dates or history gets truncated. The driver loads each ticker once at full range (`MARKET_CACHE`) and slices point-in-time views per fold.
3. The engine force-liquidates at `market.trading_days[-1]`; sharing an unbounded MarketData pushes that past available quotes → NaN equity rows. Per-fold slicing fixes it.
4. Buying-power cap: `size_mult_pos > 1` starves later signals unless `base_fraction < 1`; runs stay fully collateralized by default (documented on `EvSignalStrategy`).
5. **yfinance cache contains the in-progress TODAY bar with `Close=NaN`** — any run whose window includes it fills/marks against a phantom quote and the whole equity curve goes NaN at liquidation. Driver now drops Close-NaN bars in `get_full_market` before building the MarketData view.
