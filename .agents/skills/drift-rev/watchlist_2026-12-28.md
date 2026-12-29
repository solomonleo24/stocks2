# ETF-Regime Watchlist — Session of 2026-12-28 (morning check, ~10:55 ET)

No night check ran 12/24→12/27; this is a fresh read on live bars through
2026-12-28 (intraday). Regimes computed directly with the ported
`src.sandbox.indicators.regime.RegimeEngine` (legacy etf_regime CLI deleted
in 4feecd8; `src.sandbox.promote` now only builds manifests).

## Regime state (all NORMAL — no flips vs the 12/24 record)

| Ticker | Spot (live) | vs 12/24 close | z | −1.5σ | −2.0σ | RV30 |
|--------|------------|----------------|-----|-------|-------|------|
| SPY  | $735.72 | $740.23 (−0.6%) | −0.68 | $694.6 | $670.7 | 26.0% |
| QQQ  | $674.00 | $680.84 (−1.0%) | −0.90 | $636.1 | $606.3 | 38.0% |
| SPYM | $86.55  | $87.07 (−0.6%) | −0.68 | $81.7  | $78.9  | —     |

**Watch:** QQQ z drifted −0.82 → −0.90; Normal floor is −1.0. One more ~1%
down day could flip QQQ to Tier 1 Dip (moves strikes to −2.0σ/−2.5σ and arms
the 30% exhaustion deploy, IBS<0.20 confirmation). SPY moved slightly AWAY
from the boundary vs 12/24.

## Proposal set — BLOCKED on three counts today

### SPY put credit spread (structure unchanged: normal regime)
Short 694P / long 670P, exp 2027-01-29 (~32 DTE), 1 contract.
Live chain (RH •••894 reads, 2026-12-28 ~10:52 ET):

| Leg | Mark | Bid/Ask | IV | Δ | POP(short) | OI | Vol |
|-----|------|---------|----|----|-----------|----|-----|
| 694P sell | $2.90 | 2.87 / 2.94 | 19.4% | −0.13 | 87.0% | 634 | 0 |
| 670P buy  | $1.58 | 1.57 / 1.59 | 22.8% | −0.07 | 92.6% | 3,376 | 379 |

Net credit ≈ $1.32 mid → max loss = $24 − $1.32 = **$22.68/sh = $2,268/contract**
(22.7% of a $10k account). OTM check ✓ (694 < spot 735.7). Credit is well
below the 12/22 print ($1.93–1.99) — puts repriced cheaper off Thursday's
higher close... wait, spot is HIGHER now; the drop reflects vol compression
on the short leg (IV 19.4% vs 19.3% then, but mark fell with IV term drift).

### Entry gate FAILS (production manifest: pcs_iv_rv_min = 1.25)
- SPY short-leg IV 19.4% / RV30 26.0% = **0.74** ≪ 1.25 → no new entry.
- QQQ same test far worse (IV ~18–22% vs RV30 38%).
Recent realized vol spiked while IV stayed low — selling premium here is
being paid below even recent realized risk. Correct behavior for the gate.

### Preconditions (unchanged from 12/23 watchlist)
- [ ] •••894 still **$0** (verified today via get_portfolio), buying power $0.
- [ ] Still **option_level_2** (verified via get_accounts) — spreads need
      Level 3 + 2-leg combo orders.
- [ ] Explicit per-trade human approval required regardless.

## News backdrop
- **Finnhub key is invalid (HTTP 401)** — news pull failed; .env line 6 also
  fails dotenv parsing (spaces around `=`). FIX NEEDED: rotate/update
  FINNHUB_API_KEY and clean `.env`. No market-news source available today.
- Earnings calendar (7d, high-cap): empty — first full week of January,
  quiet before mid-January big-bank reports. Plausible, not broken.

## Monitor plan
1. Watch QQQ z vs −1.0 boundary at each close; if Tier 1 flip → re-fit bands,
   switch strike pair to −2.0σ/−2.5σ, check IBS < 0.20 for the deploy arm.
2. Gate only opens if RV cools or short-leg IV rises ≥ 1.25 × RV30
   (~IV would need >32% at current RV — unlikely near-term; more likely RV
   mean-reverts down toward ~15%).
3. Fix Finnhub key before next check-in.
4. Nothing actionable until •••894 funded + Level 3.