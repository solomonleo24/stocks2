# ETF-Regime: Replace CSPs with Put Credit Spreads — Implementation Plan

Date: 2026-12-22 · Status: approved in chat (drift out of scope; assignment
removal confirmed; capped-loss survivability is a hard requirement)

## Problem statement

The etf-regime income program sells cash-secured puts at sigma-band strikes.
On SPY at a $100k account, one CSP needs ~$67k of collateral per contract
(−2.0σ band ≈ $668 × 100) — the structure does not scale, and ITM expiry
converts into full-notional share accumulation during dislocations. The
notebook sandbox (`src/strategy/notebooks/spy_exploration.ipynb`, section 5)
tested the same program with a **put credit spread** (short −2.0σ / long
−2.5σ, identical gate/DTE/TP rules): +$41.2k vs +$1.9k premium-sleeve P&L on
SPY $100k over 2021→2026-12, with the ITM tail capped at width − credit.
This plan ports that structure into the production program (planner, sleeve
backtester, CLI, docs, tests). `src/strategy/drift/` is explicitly out of
scope (separate SPYM strategy line).

## Approved decisions

| # | Decision | Rationale |
|---|----------|-----------|
| 1 | Structure = **put credit spread**: short put at the regime band, long put `pcs_width_sigma` (default 0.5) below | Matches tested notebook grid (−2.0σ/−2.5σ); portable across ETFs |
| 2 | All other program rules unchanged: band anchoring per regime, DTE windows, 50% TP, 21-DTE roll, sequential sizing vs reserve | Isolates the structure change |
| 3 | **No assignment.** ITM expiry settles in cash, capped at width − credit. "Take assignment" removed from the regime table; dip-cash staging (30/70) is the only dip share-accumulation mechanism | Confirmed by human 2026-12-22. SPY contract size makes assignment ~2/3 of a $100k account; spread caps the tail |
| 4 | **Survivability requirement (human, hard):** in the real backtester an ITM expiry must never be able to hurt beyond the capped loss — max-loss margin is reserved at entry, so settlement outflow is fully pre-funded; equity stays positive, cash never goes negative | Verified by dedicated deep-crash tests |
| 5 | Config vocabulary renamed `csp_*` → `pcs_*`; structure tag `"put_credit_spread"` | Clean single vocabulary; no persisted configs exist (all construction in code); approved name |
| 6 | Pricing stays flat-vol BS(RV+VRP) for both legs; document the skew caveat (deeper-OTM long leg is dearer in reality → synthetic credits mildly optimistic) | Consistent with plan decision #5A; corpus maturation is the real-data path |

## Unit operations

| Block | File | Input | Output | Transform |
|-------|------|-------|--------|-----------|
| `RegimeConfig` (rename + new knob) | `src/strategy/etf_regime/planner.py` | — | config | `csp_dte_*`→`pcs_dte_*`, `csp_delta_*`→`pcs_delta_*`, `csp_allocation_pct`→`pcs_allocation_pct`; NEW `pcs_width_sigma=0.5`; `tp_fraction`/`roll_dte` unchanged (now vs net credit) |
| `SleeveProposal` fields | `src/strategy/etf_regime/planner.py` | — | proposal schema | ADD `long_strike`, `width`, `max_loss`, `pop_profit`; `est_premium` = net credit; `pop` = P(expire OTM, keep full credit); `to_dict()` extended |
| `_put_credit_spread()` (replaces `_csp()`) | `src/strategy/etf_regime/planner.py` | `RegimeState`, `OptionsSnapshot`, σ, dte window, short band k, delta guide | `SleeveProposal("put_credit_spread")` | short K = band(k) (rounded to listed grid when chain present); long K = `line·exp((k−width_sigma)·sigma)` (listed grid when present, else rounded band); credit = put(Ks)−put(Kl); max_loss = width−credit; pop = 1−P(S_T<Ks); pop_profit = 1−P(S_T<Ks−credit) (reuse `prob_itm_short_put`); synthetic flag when chain leg missing |
| `plan()` regime mapping | `src/strategy/etf_regime/planner.py` | `RegimeState` | proposals | Same 4 branches / bands / DTE windows as today; extreme-regime over-allocation note reworded to max-loss notional vs reserve; CC/LEAPS/dip-staging untouched |
| `_OptionLeg` / `_OptionTrade` schema | `src/backtest/options_backtest.py` | — | ledger rows | Leg: `structure="put_credit_spread"`, NEW `long_strike`; `collateral` = reserved max-loss margin. Trade: NEW `long_strike`, `width` (for capped-loss assertions) |
| `_maybe_sell_pcs()` (replaces `_maybe_sell_csp`) | `src/backtest/options_backtest.py` | bar, price, regime, σ | open leg | short K = `strategy.band_level(k)`, long K = `band_level(k−width_sigma)`; credit/width/max_loss via BS; MIN_PREMIUM filter on net credit; `contracts = floor(min(cash·pcs_allocation_pct, cash) / (max_loss·100))`; cash: −margin +credit |
| `_manage_options()` spread branch | `src/backtest/options_backtest.py` | open legs, price | TP/roll/close | value = put(Ks)−put(Kl) mark; TP at value ≤ (1−tp_fraction)·credit; roll at ≤ `roll_dte` DTE → buy back + re-sell via `_maybe_sell_pcs` (existing hook) |
| `_settle_short()` spread branch | `src/backtest/options_backtest.py` | leg at expiry, price | closed trade | settle = max(Ks−S,0)−max(Kl−S,0); release margin; pl = (credit−settle)·100·N; outcomes `expired_otm` (settle=0) / `expired_itm` (0<settle<width) / `expired_itm_capped` (settle≥width); **no shares, no extra cash outflow** (margin pre-funded) |
| `_bs_value()` spread branch | `src/backtest/options_backtest.py` | leg, price | per-share value | `bs_put(Ks) − bs_put(Kl)`; `_equity()` marks it negative (existing non-leaps branch) |
| Stats / summary | `src/backtest/options_backtest.py` | run state | stats dict | `n_assignments` → `n_itm_expiries` (itm + itm_capped); premiums = credits/buy-backs; summary line updated |
| CLI report | `src/strategy/etf_regime/__main__.py` | proposals | printed report + state.json | render `Ks/Kl, net credit, max loss (width), POP(credit), POP(profit)`; chain-fetch DTE targets from `pcs_dte_*`; help text CSP→spread |
| Docstrings | `src/strategy/etf_regime/__init__.py`, module headers | — | docs | CSP → put credit spread vocabulary |
| Tests | `tests/test_strategy/test_planner.py`, `tests/test_backtest/test_options_backtest.py` | synthetic frames | pytest | see Test plan below |
| Docs | `.agents/skills/etf-regime/SKILL.md`, this dir's `etf_regime_plan.md` | — | docs | regime table (short sleeve → spreads; "take assignment" removed), backtest outcome tags, tunables, skew caveat + "state.json history contains csp structures" note; decision addendum in `etf_regime_plan.md` |

## Flowchart

```
                ┌──────────────────────────────────────┐
                │  RegimeEngine  (UNCHANGED)           │
                │  z + bands {+1.5, −1.5, −2.0, −2.5}  │
                └───────────────────┬──────────────────┘
                                    │ RegimeState (line, sigma, bands)
         ┌──────────────────────────┴────────────────────────────┐
         │  LIVE (advisory)                        BACKTEST (synthetic)
┌─────────▼──────────────────┐              ┌─────────────────────▼────────────────┐
│ SleevePlanner              │              │ _OptionsBacktester                   │
│ _put_credit_spread():      │              │ _maybe_sell_pcs():                   │
│  short K = band(k)         │              │  short K = band(k)                   │
│   k: −1.5 ext/normal       │              │  long  K = band(k−0.5σ)              │
│      −2.0 tier1/extreme    │              │  credit = put(Ks) − put(Kl)          │
│  long  K = band(k−0.5σ)    │              │  margin = (width−credit)·100·N       │
│  chain: BOTH strikes from  │              │   ≤ min(cash·alloc, cash)            │
│   listed grid else synth   │              │  cash: −margin +credit               │
│  credit / width / max_loss │              │ _manage: TP 50% of CREDIT            │
│  pop = P(OTM),             │              │   roll @21DTE → re-sell              │
│  pop_profit = P(S>BE)      │              │   settle: otm / itm / itm_capped     │
└─────────┬──────────────────┘              │  → NO shares, NO assignment          │
          │ list[SleeveProposal]            │  → margin pre-funded ⇒ capped by     │
          │ (+long_strike,width,            │    construction (survivability)      │
          │  max_loss,pop_profit)           └─────────────────────┬────────────────┘
┌─────────▼──────────────────┐              │ _OptionTrade(+long_strike,+width)    │
│ CLI __main__               │              ┌─────────────────────▼────────────────┐
│  Ks/Kl · credit · max loss │              │ OptionsBacktestResult                │
│  · width · POP(credit)     │              │  stats: n_itm_expiries (replaces     │
│  · POP(profit) → state.json│              │   n_assignments); premiums=credits   │
└────────────────────────────┘              └──────────────────────────────────────┘

UNCHANGED: RegimeEngine · EtfRegimeStrategy (core sleeve) · CC sleeve · LEAPS
sleeve · dip-cash staging (30/70) · T-bill carry · chain-corpus fetch
REMOVED:   CSP assignment → core-share conversion ("take assignment")
```

## Survivability argument (decision #4)

At entry, `collateral = max_loss × 100 × contracts` is deducted from cash and
held for the life of the position (`max_loss = width − credit` is exact at
entry; intraday marks can exceed it slightly on vol spikes, but settlement
outflow at expiry is `settle × 100 × N ≤ width × 100 × N`, and the reserved
margin plus the credit already received covers `settle ≤ width − credit +
credit = width` — i.e. the full worst case is pre-funded with the credit
buffer on top). TP/roll buy-backs pay the current mark, funded from cash +
released margin. Therefore: cash ≥ 0 always, equity > 0 always, and any single
ITM expiry loses at most (width − credit) per share vs the credit kept. The
tests below enforce this empirically on deep-crash frames.

## Test plan

`tests/test_strategy/test_planner.py`
- Update the four regime tests: `structure == "put_credit_spread"`;
  `long_strike ≈ short band − 0.5σ` (via `line·exp((k−0.5)σ)`);
  `0 < est_premium < width`; `max_loss = width − est_premium > 0`;
  `pop_profit ≥ pop`; extreme regime still = 1 spread + 1 LEAPS + 2 deploys.
- Config defaults: `pcs_width_sigma == 0.5`, renamed fields, pickle round-trip.

`tests/test_backtest/test_options_backtest.py`
- Valid outcome tags: `{tp, roll, expired_otm, expired_itm, expired_itm_capped,
  called_away, stop, time_stop, diagonalize, eod}`; **no `assigned` ever**.
- **Survivability (deep crash, e.g. −2%/day × 60 bars, small cash):** run
  completes; `equity_curve > 0` everywhere; every `expired_itm*` row has
  `pl ≥ −width·100·N − ε` and `expired_itm_capped` rows have
  `pl ≈ (credit − width)·100·N`; no `csp_assignment` core rows exist.
- TP rows bank credit (`pl > 0`); MIN_PREMIUM applies to net credit.
- Determinism + existing config-knob tests kept (vrp/allow_leaps wiring).

## Validation (recorded, not a pytest gate)

1. **Baseline first:** run the CURRENT CSP backtester on (a) synthetic crash
   frame and (b) real SPY frame (`to_ohlcv_frame` from `data/stocks.db`),
   save equity/outcome-mix numbers BEFORE editing.
2. After implementation: same two frames with PCS → compare equity, Sharpe,
   max DD, outcome mix, worst single-trade loss (CSP assignment vs spread
   capped loss). Expectation from the notebook: PCS premium sleeve earns more
   per unit capital with a bounded tail; core sleeve identical by construction.
3. Full `pytest tests/test_strategy tests/test_backtest` green.

## Work order

1. Baseline runs (CSP, both frames) → numbers recorded in chat
2. `planner.py` — config rename + `pcs_width_sigma`, proposal fields,
   `_put_credit_spread()`, regime-mapping notes
3. `options_backtest.py` — leg/trade schema, `_maybe_sell_pcs`, manage/settle/
   value branches, stats/summary
4. `__main__.py` + `__init__.py` — report rendering, fetch targets, docstrings
5. Tests (update + survivability) → pytest green
6. PCS validation runs vs baseline → report
7. Docs: SKILL.md regime table + backtest section + tunables + gaps;
   `etf_regime_plan.md` decision addendum

## Caveats (carry into docs)

- Synthetic pricing: flat-vol BS for both legs; real put skew makes the long
  leg dearer → credits mildly optimistic. No bid-ask (two legs in reality).
- `state.json` history keeps `"csp"` structures from pre-change runs —
  historical record, not migrated.
- Same-day TP marks assume a close-side buy-to-close (unchanged convention).

---

## Implementation addendum (2026-12-22)

Implemented as planned, plus three findings the deep-crash testing forced:

1. **Deep-ITM sizing divergence (design flaw found).** When the short strike
   is ITM at entry (credit → width), max-loss margin per contract → 0 and
   contract sizing diverges (1e54-contract positions on synthetic pricing —
   a free-leverage artifact). **Fix: OTM-only rule** — `_maybe_sell_pcs`
   pauses when `price <= short_strike`. Matches the regime table's
   dislocation "pause" spirit; pre-crash OTM entries still settle ITM-capped
   through a crash. The old CSP program had the same pathology masked by
   strike-notional sizing + roll churn.
2. **Settlement cash-flow bug (introduced, fixed).** The first spread
   `_settle_short` released the margin without paying the settlement
   outflow (pl right, cash wrong). Fixed: `cash += collateral; cash -=
   settle × 100 × contracts`. Invariant now exact: margin + credit ≥
   settlement, cash never negative.
3. **Pre-existing accounting quirk (fixed).** `_equity` deducted reserved
   collateral from cash but never counted it back as an asset — book equity
   was understated by the full collateral while any short was open (the old
   CSP runs had ~$40–70k/contract dips). Fixed: collateral is added back
   while the securing leg is open. **Equity-curve semantics differ from the
   pre-change baseline** (higher while shorts are open) — the premium-sleeve
   trade P&Ls remain directly comparable.
4. **Roll/expiry interaction (finding, no change).** `roll_dte=21` > every
   DTE midpoint (38/25/10), so spreads never reach expiry under default
   config — ITM situations are absorbed by rolls (bounded by margin); the
   baseline's `expired_otm` rows were covered calls. Capped settlement is
   tested with `roll_dte=0`. No rule change made (roll discipline is the
   program's design); documented in the skill.

**Ledger extension:** `_OptionTrade` gained `margin` (reserved max-loss
collateral) so the bounded-loss invariant `pl >= -margin` is auditable per
trade — the survivability requirement made checkable.

**Tests:** 29 planner+options tests green (153 across test_strategy +
test_backtest), including `test_deep_crash_keeps_equity_positive_and_losses_
bounded` (default config) and `test_deep_crash_expiry_settlement_is_capped`
(`roll_dte=0`: exact capped arithmetic, pre-funding identity, equity floor).

**Validation (vs pre-change CSP baseline, same frames):**
- Real SPY 1993→2026, $100k: equity $2.68M (+2578%) vs $2.04M (+1940%);
  Sharpe 0.51 vs 0.26; premium sleeve +$69.1k (248 spreads, worst −$45.2k
  within $100.3k margin) vs +$3.7k (141 CSPs); max DD −57.8% vs −55.1%
  (path-dependent core sleeve). Equity levels carry the addendum-3
  accounting difference.
- Synthetic crash frame, $1M: equity −6.0% vs −3.4%; premium sleeve −$71.7k
  vs −$2.1k — the spread's ~100x contract count (max-loss vs strike sizing)
  scales crash losses up (bounded: worst −$69.3k vs $152.5k margin) while
  max DD improved (−35.6% vs −44.8%). Honest two-sided read: on crash-heavy
  driftless frames the leverage costs; the strategy's home turf is the
  bear-gated SPY program (notebook §5) and trending regimes.
- ITM expiries under default config: 0 on both frames (rolls absorb) —
  expected per finding 4.
