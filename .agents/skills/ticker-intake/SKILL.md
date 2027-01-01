---
name: ticker-intake
description: Onboard new tickers or whole sectors into the direct-EV signal models. Use when adding a stock to an existing sector's universe (backfill data -> rebuild dataset -> retrain that sector's head), or standing up a brand-new sector model (backfill member stocks AND its sector ETF benchmark -> build pooled dataset -> train + gate). Covers data backfill commands, scripts/train_sector_head.py usage, promotion gates, and src/signals/models registry housekeeping.
---

# Ticker-Intake Skill — Sector Model Onboarding

**Thesis:** each sector gets its own pair of direct-EV regression heads
(`y_ret` = net trade return after costs, target of record) trained ONLY on that
sector's universe against that sector's benchmark ETF for market-relative
features. Committed artifacts live in `src/signals/models/*.pkl`, indexed by
`registry.json`, loaded via `src/signals/primary_heads.load_primary_head("<sector>.<track>")`.

The mega-cap-tech pair is the worked reference implementation:

| Registry key | Artifact | Setup rule | Fire rule |
|---|---|---|---|
| `mega_cap_tech.momentum` | `mega_cap_tech_momentum_s1_ev_gbdt_huber.pkl` | z_20 > **+1.0σ** | pred EV > 0 |
| `mega_cap_tech.reversion` | `mega_cap_tech_reversion_s1p5_ev_gbdt_huber.pkl` | z_20 < **−1.5σ** | pred EV > 0 |

**Never mix universes.** A ticker added to sector S must never enter sector R's
training pool; retrain S and leave every other artifact untouched. Model files
are frozen TRAIN-era fits (`signal_date < 2024-01-01`, exit-purged) — scoring a
ticker with another sector's head is invalid, not merely suboptimal.

## Protocol of record (frozen; do not retune per-sector without evidence)

* Dataset: `build_dataset(horizon=40, lookback_bars=50)` per ticker, pooled
  chronologically; market-relative features built against the sector's
  benchmark ETF close series.
* Thresholds: momentum +1.0σ / reversion −1.5σ (∓1.5 beat ∓2.5 on OOF IC at
  mega-cap scale; revisit only with new multi-era evidence).
* Split: TRAIN = signal dates `< 2024-01-01` minus rows whose trade exits after
  it; TEST ≥ 2024-01-01 for diagnostics ONLY — never trained on.
* Head: `ev_gbdt_huber` (XGB pseudohuber, depth 2, lr .03, 150 trees) or
  `ev_ridge` (α=10). MLP stays notebook-only (pickle-safety).
* Fire rule: predicted net EV > 0. Margin rules (bias + k·σ_err) were tested on
  mega-cap-tech and NOT promoted.

---

## Workflow A — New TICKER in an EXISTING sector

### Step A1 — Backfill history + fundamentals

```bash
python -m src.ingest technical --tickers NEWTK          # OHLCV -> data/stocks.db (technical_data)
python -m src.ingest fundamentals --tickers NEWTK       # 10-K PIT fundamentals -> fundamentals table
```

Verify both landed before training (silent misses poison the dataset build):

```bash
python -m src.ingest metadata                            # row counts per ticker/table
sqlite3 data/stocks.db "SELECT COUNT(*) FROM technical_data WHERE ticker='NEWTK'; \
  SELECT COUNT(*) FROM fundamentals WHERE ticker='NEWTK';"
```

Fundamentals are attached point-in-time at panel level; a missing 10-K leaves
NaN fundamental columns (trees tolerate this), but NO bars = ticker skipped
with a loud `[dataset] ... skipped` line downstream. Minimum viable history:
~2 years so z_20 warmup + horizon-40 labels fit.

Also pull the sandbox bar cache if you'll walk-forward validate it later
(`MarketData.load_or_download` writes `data/sandbox_cache/`; NEVER call it with
a short end-date — it overwrites cache on uncovered windows; see lesson log in
`.agents/notes/primary_ev_heads_committed.md`).

### Step A2 — Rebuild dataset + signals/features for the expanded universe

Dataset builds are cached under `data/models/setup_datasets/sector_builds/`,
keyed `{sector}_{track}_s{theta}.pkl`. Adding a ticker changes the key's
contents, so **delete the stale build** first (or pass `--force-rebuild`):

```bash
rm -f data/models/setup_datasets/sector_builds/mega_cap_tech_{momentum_s1,reversion_s1.5}.pkl
```

(For a brand-new sector there is nothing to delete.)

### Step A3 — Retrain the sector-specific models

Use the CURRENT registry universe PLUS the new ticker — never the old artifact
alone and never another sector's list:

```bash
python scripts/train_sector_head.py --sector mega_cap_tech \
    --universe $(python -c "import json;print(' '.join(json.load(open('src/signals/models/registry.json'))['sectors']['mega_cap_tech']['universe']))") NEWTK \
    --benchmark SPY --tracks momentum reversion
```

The script rebuilds the pooled dataset, runs purged expanding-fold OOF
diagnostics, fits ONE deployed full-TRAIN artifact per track into
`src/signals/models/{sector}_{track}_s{theta}_{head}.pkl`, updates
`registry.json` in place, and writes a timestamped `train_report_*.json`.

### Step A4 — Gates before promoting the refreshed sector

Read `train_report_*.json`; reject (keep old artifacts, restore registry from
git) if ANY of:

1. **OOF Spearman IC ≤ 0** on either track you trained (the reversion-at-2.5σ
   failure mode: negative IC = threshold artifact / noise-dominated stretches).
2. Pearson wildly disagrees with Spearman sign/magnitude (outlier-driven fit —
   seen once at small n; investigate before trusting).
3. `[WARN] no purged OOF folds` — universe too small for an honest estimate;
   do NOT promote without manual era-split review.
4. New-ticker skip lines in `[build]` output you didn't expect (bad symbol,
   thin history).

Then walk-forward validate like the record run (`scripts/run_ev_walkforward_sandbox.py`)
before any sizing beyond research stakes, and commit artifacts + registry +
report together so git history maps model versions to evidence.

---

## Workflow B — NEW SECTOR (or tickers in a new sector)

Same data discipline as A1, plus the sector's ETF is mandatory: market-relative
feature columns are computed against it.

### Step B1 — Backfill members AND the benchmark ETF

```bash
python -m src.ingest technical --tickers XLK,JPM,BAC,WFC,GS      # ETF included
python -m src.ingest fundamentals --tickers JPM,BAC,WFC,GS       # ETF has no 10-Ks; members only
```

Benchmark availability: `.agents/cache/benchmarks.pkl` caches SPY/^VIX/SOXX/XLK
only. For any other ETF (XLF, XLE, …) `train_sector_head.py` falls back to
`fetch_daily(etf, period="max")` automatically and prints `[bench ] <etf> thru
<date>` — check that date covers your earliest signal rows.

### Step B2 — Pick thresholds & head, then train both tracks

Start from the protocol of record (+1.0 / −1.5σ, ev_gbdt_huber). Hyperparameter
"optimization" means comparing `ev_gbdt_huber` vs `ev_ridge` on OOF IC per track
and keeping the better one PER TRACK — not grid-searching tree params per era:

```bash
python scripts/train_sector_head.py --sector financials \
    --universe JPM BAC WFC GS MS C KEY --benchmark XLF \
    --tracks momentum reversion                 # first pass: default theta/head
# compare with:
python scripts/train_sector_head.py --sector financials ... --head ev_ridge
```

The registry entry is OVERWRITTEN per run (`update_registry`), so run the head
comparison FIRST, then finish with the winner as the last invocation for each
track (or edit the report + registry deliberately afterward and commit both).

Sector minimum-viable universe: ≥ 5 members with ≥ 2y history each, else folds
won't clear the `len(tr) >= 200 / len(va) >= 40` minimums and you get the WARN
path in Step A4.3. Small sectors should expect noisy IC — say so in the commit.

### Step B3 — Validate & promote

Identical gates to A4, plus:

* Benchmark sanity: `[bench ]` line shows the ETF series ending within days of
  dataset end; if it ends years early, market-relative features silently
  forward-fill nothing and recent rows lose cross-sectional signal.
* Cross-sector leakage check: `grep` the new sector's tickers against every
  OTHER sector's `universe` list in `registry.json` before committing.
* Commit together: artifacts + updated `registry.json` + train reports +
  validation notes under `.agents/notes/`.

---

## Scoring an onboarded ticker at inference time

```python
from src.signals.primary_heads import load_primary_head, score_frame
head = load_primary_head("financials.momentum")        # sector must match the ticker's registry entry
pred_ev = score_frame(head, feature_df)                # raises KeyError listing any missing contract cols
fire = pred_ev > head.fire_threshold                   # default rule: net EV > 0
```

The loader resolves via `registry.json`; unknown keys raise with the full list.
Legacy mega-cap aliases (`momentum_long_s1`, `reversion_buy_s1.5`) still resolve.

## Failure modes seen so far (read before debugging)

* **yfinance cache carries today's intraday bar with Close=NaN** — strips to NaN
  equity in sandbox runs; driver-level fix exists in
  `scripts/run_ev_walkforward_sandbox.py::get_full_market`. Same trap applies to
  any future replay harness.
* **`load_or_download` overwrites cache on uncovered windows** — always request
  full history ranges when seeding `data/sandbox_cache/`.
* **Pearson≈0 with Spearman≈±1** means one or two extreme y_ret rows dominate
  squared error; check realized-return outliers per fold before believing either.
* **Registry overwrite is last-writer-wins** — no versioning inside the file;
  git IS the model version store. Commit artifacts and registry atomically.
