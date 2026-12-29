# WSM — Step-8 dip-staging collar proposal (2026-12-28)

**Track:** value-invest Step 8 (married-put starter lot). Sourced from the
brick-and-mortar consumer screen (`drawdown_3m`, cons_discr/cons_staples,
`data/screens/2026-12-28_dd3m_cons_*.csv`) filtered to established physical-shop
chains; WSM was the only top-5 passer with true dislocation vs its own 5y trend.
Advisory only — Pi proposes, human approves (AGENTS.md). No orders placed.

## Thesis

Williams-Sonoma: $20B mid-cap home-furnishings chain (WSM, Pottery Barn,
West Elm, Howard Miller brands), quality compounder de-rated ~36% from its
Nov-2026 high after one earnings miss ("a missed earnings estimate wiped out a
huge chunk of its value in weeks" — news, 2026-12-24). The de-rating took it
through the bottom band of an *uptrending* 5y regression channel
(z = −2.12, EXTREME_DISLOCATION; trend slope +38%/yr) while fundamentals stayed
intact: FY25 filing revenue $7.81B, operating margin 18.1%, FCF $1.06B
(97% conversion), net debt just $0.55B. This is dip-staging inside a live
trend, not a rescue — hence starter lot + insurance, full position deferred
until the Q4 print resolves.

**Survival risk: nil.** Positive FCF every year under review; zero-growth
runway gate trivially cleared. No going-concern language, no debt wall
(cash $1.02B vs near-term needs; current ratio 1.39). Source: EDGAR extract
in `data/stocks.db` (filing_date 2026-03-26), verdict report
`src/agents/verdict/reports/2026-12-28_BBWI_WSM_FIVE_SHOO_VSXY.md`.

## Bear case (why this could be a value trap)

EPS quality question: TTM EPS $10.17 sits at 119% of 5y avg ($8.56), and news
flags "Can WSM Grow EPS Without a Repeat Tariff Windfall?" — some of recent
earnings may be one-time/windfall-driven. If normalized earnings are ~$8.5–9
and the market holds a de-rated multiple (12–15x), bear fair value is
**~$103–135 — well below our hard stop**. Revenue growth is modest (+5.8%),
tariffs/supply costs compress margins, housing-linked big-ticket demand is
cyclical. If Q4 shows margin erosion rather than stabilization, the trend
dislocation becomes the start of a downtrend (slope flips negative) and we
honor the exit rule instead of averaging down on hope. The verdict agent's
"EV/Sales 1.6x undervalued" claim does not reproduce (computed **2.6x**) —
discount that section; WSM is *decently* priced post-drop, not statistically cheap.

## Dislocation math (RegimeEngine, 5y log-regression, fit through 2026-12-28)

| Level | Price | Note |
|---|---|---|
| −1σ band | $218.55 | trend mid-upper support |
| −1.5σ band | $198.16 | tranche-2 upside re-entry reference |
| regression line | ~$199 implied | slope +38%/yr |
| **−2σ band** | **$179.68** | already below — trigger condition met (z = −2.12 ≤ −2.0) |
| current price | $175.37 | yfinance close 2026-12-28 |
| −2.5σ band | $162.92 | proposed add-on / strike anchor zone |

## Proposed structure (all marks LIVE Robinhood quotes, 2026-12-28T19:47Z)

**Lot 1 (this proposal): starter married put, ~$2.4k all-in.**

| Leg | Detail | Live quote |
|---|---|---|
| Stock | 10 sh WSM, limit **$176.00 GTC** | last $175.37 |
| Put | 1x **WSM Mar-19-'27 $160P**, limit **≤ $6.80 (mid)** | B/A $6.00/$7.60, mark $6.80, IV 43.4%, Δ −0.28, OI 43 |

- DTE 81 — inside the skill's 60–120 window; expiry lands **+2 sessions after
  expected Q4 earnings (~Mar-17)**, so the insurance covers the event and
  forces a roll/decision point right after the print rather than paying for
  post-event IV crush.
- Strike $160 sits at the add-on zone (−2.5σ band = $162.9); the floor doubles
  as the tranche-2 trigger level per Step 8 convention.
- **Effective floor / hard stop = $160 − $6.80 = $153.20.** Rule: close below
  $153 → exit stock + put entirely, re-evaluate from scratch (bear FV zone
  lives below this; we take the rules-based loss instead of riding into it).
- Max modeled loss to expiration ≈ $(176 + 6.80 − 160) × 10 = **$228 (−9.4%
  on all-in)** before the earlier hard-stop rule fires; typical stop-out loss
  smaller since exits happen pre-expiry with residual option value.

**Alternative (if human prefers coverage *past* a volatile print):**
May-21-'27 $160P — mark $10.65 (B/A $9.30/$12.00), OI 9, Δ −0.30.
All-in ~$2.8k, effective floor $149.35. Paying +$385 for 2 extra months and
earnings-gap coverage beyond expiry date; only worth it if entry slips toward
the add-on zone anyway.

## Scenario math (hard stop vs bear fair-value zone — stated BEFORE entry)

| Scenario | Path | Outcome under plan |
|---|---|---|
| Bull (trend resumes) | Stabilize > $180 → retrace to $198–219 bands (+13–25%) | Put decays (~$6.80 cost ≈ 3.9%/qtr of stock); tranche 2 approved separately after Q4 confirms margins |
| Base (chop at floor) | $160–185 range through earnings | Hold; decide roll-vs-release at Mar-19 expiry with post-print information in hand |
| Bear (margin erosion / trend flip) | Close < $153 | **Full exit by rule** — realize ≈ −8 to −12% on lot, preserve book for a lower-band re-entry if fundamentals re-anchor below $130 |

The collar does **not** protect against the full bear case ($103–135 FV zone);
it converts "falling knife through an intact-looking balance sheet" into a
bounded ~$230 tuition payment while we learn whether the tariff-windfall EPS
question resolves favorably. That is the honest trade being proposed.

## IV reality check & liquidity (scorecard-grade honesty)

- IV 43–46% across quotes vs RV20 = 30%, RV60 = 49% → protection is priced
  *roughly at realized chaos*, not off misplaced fear. Not a free hedge; the
  premium cost is real and logged here.
- Chain is thin: OI 9–43 per contract, bid/ask widths $1.10–$2.70. Liquidity
  rules apply: **limit at/near mid only, one contract per lot, re-quote
  immediately before placement** (marks moved materially between Dec-24 close
  and now). If width > ~$1 at entry time, wait or work the order — do not pay
  the ask.

## Gates status / what remains

- Gate 1 (setup): 🟢 dislocation trigger confirmed, liquid ($1.3M+ ADV),
  $175 price, no toxic structure noted.
- Gate 2 (fundamentals): survival 🟢 (FCF-positive); valuation anchor is the
  open question (normalized-EPS bear zone above). Verdict agent bucket INVEST.
- Gate 3 (news/insiders): news tone mild-negative, no red flags found in 30d
  pull (no investigations/guidance withdrawals); insider check **not yet run**.
- Gate 4 (technicals): below −2σ band but **no base formed yet** (fresh-low
  risk until stabilization) → this proposal deliberately sizes as a *starter*
  with a hard rule rather than an accumulation. Full checklist re-run required
  after Q4 earnings and at any tranche-2 decision.
- Earnings hold: next print ≈ 2027-03-17 (yfinance estimate — confirm on RH
  calendar before acting); no new entries within ±3 sessions of it. Lot 1 can
  be placed now; tranche 2 cannot.

## Approval asks (human)

1. Approve/reject Lot 1 as specified (stock limit + put limit) — or request the May-expiry alternative.
2. Confirm starter size fits the current book (~$2.4k all-in vs ~$3k reference book).
3. Confirm hard-stop discipline: close < $153 = full exit, no renegotiation.