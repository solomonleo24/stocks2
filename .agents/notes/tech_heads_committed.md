# Tech sector heads committed + mega_cap_tech dropped (2027-01-01)

New `tech` sector per ticker-intake Workflow B **supersedes** `mega_cap_tech`:
registry keys `tech.momentum` / `tech.reversion`, benchmark **XLK** (in stock DB,
`[bench] XLK thru 2026-12-28` ✓ sanity gate). The six mega_cap_tech names stay in
the wider universe with user sign-off ("drop the previous mega cap tech model") —
cross-sector leakage vs mega_cap_tech is now moot since that sector was removed;
no other sector overlap (checked financials list).

## Universe (15 tickers)

AAPL GOOGL NVDA MSFT AMZN AVGO META TSM MU AMD ASML CSCO PLTR PANW IBM

**SKHY excluded**: Yahoo carries only 122 bars for it (US line starts 2026-07-10,
even via period="max") — below ~2y minimum for z_20 warmup + horizon-40 labels.
Korean parent 000660.KS has full history if a substitute is ever wanted (KRW-denominated
vs XLK-relative features caveat).

AVGO/META/CSCO/PANW/IBM had partial (~135-bar) pulls; `--force-full` backfilled to
full history before build (`skipped=[]`, `pool-dropped=[]` on both tracks).
Fundamentals sparse post-ingest (trees tolerate NaN cols, same as financials intake).

## Head comparison — ev_gbdt_huber kept on BOTH tracks (user directive: train and commit gbdt)

| Track | Head | OOF Spearman | OOF Pearson | Sign acc | TEST corr | WIN% (pred>0) | avg EV |
|---|---|---|---|---|---|---|---|
| momentum s1.0 | **ev_gbdt_huber** ✓ | +0.024 | +0.055 | **61.6%** | +0.068 | 59.7% | +2.93% |
| momentum s1.0 | ev_ridge | **+0.069** | +0.100 | 54.1% | +0.091 | 57.1% | +2.64% |
| reversion s1.5 | **ev_gbdt_huber** ✓ | +0.024 | +0.020 | 58.6% | −0.097 | 65.9% | +3.41% |
| reversion s1.5 | ev_ridge | +0.028 | −0.002 | 51.5% | — | — | — |

Deviation disclosed: protocol says keep better head PER TRACK by OOF Spearman, which
would have promoted ridge on momentum (+0.069 vs +0.024). User directed gbdt for both;
ridge's win is rank-IC with coin-flip sign accuracy (54.1%) while gbdt keeps positive
sign alignment in both correlations and materially higher per-trade discrimination.
Ridge artifact deleted (last-writer-wins respected; final invocation was gbdt both).
Comparison reports preserved under `.agents/scratch/train_report_tech_{gbdt,ridge}_both.json`.

Gates A4/B3: OOF Spearman > 0 both tracks ✓ · no WARN folds (5 each) ✓ · benchmark ends
within days of dataset end ✓ · loader check OK (78 feats) ✓ · dual_conviction tests green ✓.

## TEST-era FCFS capacity-floor read (.agents/scratch/oos_backtest_tech_fcfs.json)

Real slot-farm sim: overflow entries skipped at cap C, idle slots cash. XLK B&H same
window Sharpe 0.87 / CAGR 22.1%. Fire-rule trade stats (capacity-independent):
momentum n=189 win 57.1% t=2.29 avgEV +2.6%; reversion n=135 win 65.9% t=2.96 avgEV +3.4%.

| Track | C=20 Sharpe/CAGR/MDD | C=10 Sharpe/CAGR/MDD |
|---|---|---|
| momentum | 1.98 / 4.7% / 9.1% (util 38%) | 1.45 / 6.1% / 18.0% (util 71%, 177/189 filled) |
| reversion | 3.59 / 5.9% / 8.6% (util 26%) | 3.86 / 12.6% / 14.9% (util 51%, 132/135 filled) |

Reversion is the stronger head (cf. financials per-trade t 3.9); momentum's TEST edge is
thinner than its TRAIN-era OOF IC suggests — walk-forward sandbox validation required
before sizing beyond research stakes. Peak concurrency never exceeds 15 on either track,
so C≥15 rows are pure capital scaling of identical signal quality.

## Housekeeping

* `mega_cap_tech` sector REMOVED from registry + both pkls deleted; legacy aliases
  (`momentum_long_s1` / `reversion_buy_s1.5`) retired in `primary_heads.py` with a loud
  KeyError listing current keys. Docstring worked-reference updated to tech.*.
* Committed artifacts: `tech_{momentum_s1,reversion_s1.5}_ev_gbdt_huber.pkl`, final
  train report `train_report_tech_20270101_130400.json`, capacity JSONs under scratch.
