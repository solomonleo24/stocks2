# Value-Invest Risk Checklist (v3 — Unconstrained Edition)

**Thesis:** deep value and asymmetric turnarounds on US-listed small/mid-cap names that are beaten down or misunderstood but still have "life left." Long-term positions. Rather than using rigid filters to narrow the universe, gates now serve two jobs: **block existential/uninvestable risks (🔴)** and **price remaining uncertainty (🟡) directly into the Confidence Score and position size**.

```
Continuous Tracking (Multi-Track Screeners)
  └─► Gate 1: Tradability & Setup → Gate 2: Fundamentals & Credit → Gate 3: Sentiment, Ownership & Catalysts → Gate 4: Technicals, Confidence & Sizing
```

Every item: `PASS / FAIL / UNKNOWN`. **UNKNOWN scores 🟡** (uncertainty that lowers confidence or triggers monitoring), never 🟢—only confirmed existential failures trigger 🔴.

---

## Pre-Gate — Continuous Tracking *(Ongoing Workflow)*
*Formal screening fires hardest during market sell-offs or to fill a specific portfolio slot; otherwise maintain ongoing tracking:*
- [ ] **0.1 Active watchlist / event tracking.** Ticker is tracked for news, fundamental events, sentiment shifts, and price action before an entry trigger occurs.
- [ ] **0.2 Analyst/commentator log.** Curated list of insightful value shops, activists, and individual analysts (e.g., Seeking Alpha/X articles *and comment sections*) whose theses or critiques are tracked on this name.

---

## Gate 1 — Tradability & Setup (keep the universe broad)

### Listing & size
- [ ] **1.1 US-listed (NYSE + NASDAQ + AMEX).** Universe pulled across major US exchanges (exchange is recorded as metadata, not a hard filter).
- [ ] **1.2 Market-cap bucket = small or mid (flexible).** Primarily screen `--marketcap small` and `--marketcap mid` via `src/screening/universe.py` (large-cap distressed names can be tracked manually).
- [ ] **1.3 Not a penny stock.** Price ≥ $1.00 (delisting-rule risk below that).

### The drawdown *(context, not a veto)*
- [ ] **1.4 Drawdown from 5-year high recorded.** Compute from 5y daily history (`yfinance` via `src/ingest`). Record the actual % and the date of the high; ~40–50% is the classic sweet spot, but **drawdowns outside that band are never penalized** if the setup is compelling.
- [ ] **1.5 Drawdown context understood.** Note whether the decline spanned months (broad) or occurred in a single gap/crash. Single-day crashes require understanding the specific event before proceeding.
- [ ] **1.6 Still trading.** Not halted, not in Chapter 11, no pending delisting notice.

### Liquidity & tradeability
- [ ] **1.7 Tradeable market.** Stock has active daily trading (no dead/frozen tape).
- [ ] **1.8 Position size fits liquidity.** Planned position ≤ 20% of ADV(30d) per day's exit, i.e., we could exit cleanly within a week of normal volume.

### Short interest *(informational / upside fuel)*
- [ ] **1.9 Short interest recorded.** Record SI% of float and last-updated date (`python -m src.finnhub_news.cli_metrics` / yfinance). **~5%–15% is a bonus fuel signal** (skeptical Wall St sentiment), but low short interest is never penalized.

### Cap-class hygiene
- [ ] **1.10 No toxic capital structure.** Recent death-spiral convertibles, massive warrant overhang, or serial dilution programs disqualify at this gate (dilution rate: `calc_dilution_rate`).

---

## Gate 2 — Fundamentals & Credit Risk (price bankruptcy risk, don't auto-reject leverage)

**Reuse the verdict agent's fundamentals chain** — run `python -m src.agents.verdict --tickers <batch>` to produce EDGAR multiples / DCF / earnings-power / `CashRunway` output, then apply the items below.

### Survival & Credit Risk
- [ ] **2.1 Cash runway assessed (8-quarter zero-growth gate).** `CashRunway` (`src/fundamentals/runway.py`): check whether liquid assets (cash + ST investments) last **≥ 8 quarters at current burn, assuming zero growth**.
  - **🔴 only if paired with 2.2 (going concern) OR 2.3 (near-term debt wall < 1.0x covered).**
  - **🟡 (risk-priced) otherwise** — especially if burn is capex-cycle/one-off driven, OCF is positive, or undrawn committed credit facilities cover the gap.
- [ ] **2.2 No going-concern qualification** in the latest 10-K/10-Q auditor opinion.
- [ ] **2.3 No unrefinanceable near-term debt wall.** Short-term debt + current maturities covered ≥ 1.0x by liquid assets (`st_debt_coverage`), OR clear demonstrated refinancing/credit access.
- [ ] **2.4 Burn trend noted.** FCF burn stable/improving (`burn_trend`) is 🟢; accelerating burn is 🟡 and reduces confidence.

### Deep-Dive Credit Checks *(required for leveraged names)*
- [ ] **2.11 Publicly traded debt yields & bond prices checked.** Record yields and prices—especially bonds maturing in **~1–3 years**. Depressed bond prices / distressed yields = major warning flag (🟡/🔴 depending on severity).
- [ ] **2.12 Covenant breach risk reviewed.** Check 10-K/10-Q debt footnotes for financial covenants, headroom, and any waivers/amendments.
- [ ] **2.13 Rating agency research reviewed (if available).** Read publicly available Moody's/S&P/Fitch notes for credit-risk context.
- [ ] **2.14 Debt ownership identified.** Note who holds the debt (banks, distressed funds, institutional holders, insiders) — critical if restructuring risk rises.

### Quality of the business
- [ ] **2.5 Gross & net margins intact (up to 20y history).** Review revenues, earnings, cash flow, gross & net margins, and share count across up to 20 years of history where available. GAAP figures are generally acceptable; manage manipulation risk via 2.9 and credit checks.
- [ ] **2.6 Revenue trajectory understood.** Distinguish cyclical/one-time declines from secular obsolescence.
- [ ] **2.7 Operating expenses trending toward gross profit** or offset by identified cost actions.
- [ ] **2.8 Working capital monitored.** Current ratio and inventory/receivables turns (`calc_inventory_turnover`, `calc_receivables_turnover`, cash conversion cycle).
- [ ] **2.9 No unusual accounting flags.** Big restatements, auditor changes, material weaknesses in internal controls, late filings → 🔴/🟡 pending explanation.

### Valuation *(with hard-to-value bypass)*
- [ ] **2.10 Margin of safety OR hard-to-value bypass.** Ideally show margin of safety on **2+ valuation anchors** (e.g., EV/Sales, EV/EBITDA, P/B, liquidation value) vs. sector/own historical median.
  - **Bypass rule:** If the company is genuinely hard to value *but* carries strong secondary signals (e.g., heavy cluster insider buying in 3.8), do **not** discard—pass it to Gate 4 with **heavier chart/sentiment weighting and smaller sizing**.

---

## Gate 3 — Sentiment, Ownership & News (conviction signals boost; absence is neutral)

### Hard disqualifiers
- [ ] **3.1 No active fraud/regulatory overhang.** No SEC/DOJ investigation, accounting scandal, or existential litigation.
- [ ] **3.2 No unpriced thesis-breaking catalyst** in the last 30 days (guidance withdrawal, major customer loss, unexplained CEO/CFO departure, distress downgrade) unless the market overreaction *is* the thesis.
- [ ] **3.3 Dilution is not the plan.** Recent S-3/ATM shelf + repeated offerings signal survival by equity issuance.

### The growth / turnaround plan
- [ ] **3.4–3.6 Turnaround plan & execution.** Document whether a concrete, funded turnaround plan exists and whether early execution is visible.
  - *Note:* Early-stage turnarounds without full public documentation are **not penalized** if insider buying (3.8) and credit stability (2.11–2.12) support the thesis—simply price the uncertainty into **4.11 Confidence %**.

### Market sentiment & Insider Buying *(upside modifiers)*
- [ ] **3.7 News tone context** over trailing 30–90 days (`python -m src.finnhub_news.cli_news`).
- [ ] **3.8 Insider buying signal (tiered conviction).** Extract via `python -m src.openinsider.cli <TICKER> --days 90 --json`. Open-market **purchases** only. **Sells are never penalized; absence of buys is neutral (not a 🟡 penalty).**
  - **🟢 High Conviction:** Prominent execs (**CEO, Chairman, CFO**); **3–4+ insiders** (5+ stronger, 10+ = urgent deep-dive); **≥ $200k–$300k** aggregate ($500k+ stronger); buying **after a sell-off** near a potential inflection point.
  - **🟢 Moderate:** Smaller or single-insider open-market purchase.
  - **⚪ Neutral:** No purchases in window.
- [ ] **3.9 Analyst revisions context.** Note whether estimate revisions are stabilizing or coverage has gone dark.
- [ ] **3.10 The bear case is written.** One-paragraph bear thesis so we know what we are betting against.

### Ownership & Smart-Money Alignment
- [ ] **3.11 Insider ownership & governance.** Prefer **≥ 20% insider ownership** (upside modifier, not a veto). Check for **dual-class shares or family entrenchment** (🟢 if historically well-run; 🟡 if unaccountable/value-destructive).
- [ ] **3.12 Value-shop / activist overlap (bonus).** Check 13F/13D filings for respected value investors or activists actively buying.
- [ ] **3.13 External analyst cross-check (bonus).** Note insightful bull/bear points from curated analysts (articles *and comment sections*).

---

## Gate 4 — Technicals, Confidence & Sizing (where uncertainty gets priced)

*Technicals gate entry timing and risk structure. For **hard-to-value stocks** with strong secondary signals, charts carry heavier weight.*

### Entry & levels
- [ ] **4.1 Not a blind falling knife.** Ideally price has stopped making fresh lows for ≥ ~3–4 weeks, or has a defined capitulation/reversal structure.
- [ ] **4.2 Capitulation signature (optional plus).** Volume climax near lows followed by lower-volume stabilization.
- [ ] **4.3 Volume pattern supportive.** Rising volume on up-days vs. down-days over the base.
- [ ] **4.4 Key levels defined.** 52-week low, base support, and nearest resistance defined *before* entry.
- [ ] **4.5 Momentum turning, not overextended.** RSI divergence or mean reclaim; avoid chasing vertical +20% two-day spikes.
- [ ] **4.6 Long-term trend acknowledged.** Note 200-day MA relationship (reclaiming is a plus, not required).

### Risk structure & Confidence-Weighted Sizing
- [ ] **4.7 Volatility known.** ATR(14/30d) measured; stop outside structural support, sized so stop ≈ acceptable portfolio loss.
- [ ] **4.8 Exit plan written before entry.** Stop level + thesis-invalidating fundamental triggers + earnings review cadence.
- [ ] **4.9 Short interest trend understood.** Rising SI into strength = squeeze fuel; falling SI on a bounce = short covering.
- [ ] **4.10 Tradeable derivatives (optional).** Listed options available with liquidity for defined-risk structures.
- [ ] **4.11 Confidence Score assigned (0–100%).** Synthesize discount depth, credit risk, insider buying, ownership, and chart structure into a single explicit confidence %. **Yellow items lower this score—they do not block the trade.**

---

## Scoring — Red / Yellow / Green

| Color | Meaning |
|-------|---------|
| 🔴 **RED** | Existential/uninvestable failure — stop and record reason. |
| 🟡 **YELLOW** | Risk item — lowers **4.11 Confidence %** and requires a monitoring trigger, **never a hard block**. |
| 🟢 **GREEN** | Clean pass / conviction booster. |
| ⚪ **NEUTRAL** | Informational / bonus item absent (no penalty). |

### Item Color Classification

| Gate | 🔴 Red-capable (existential only) | 🟡 Yellow-capable (prices into Confidence %) | 🟢 / ⚪ Default / Modifiers |
|------|----------------------------------|---------------------------------------------|---------------------------|
| 1 — Tradability & Setup | 1.3 (penny), 1.6 (halted/Ch. 11/delisting), 1.10 (toxic structure) | 1.5 (unexplained one-day crash), 1.8 (position > 20% ADV → resize) | 1.1, 1.2, 1.4, 1.7, 1.9 (context/fuel only) |
| 2 — Fundamentals & Credit | 2.1 **only if** paired w/ 2.2 or 2.3; 2.2 (going concern); 2.3 (unrefinanceable debt wall); 2.9 (severe accounting fraud); 2.11 (imminent distress default w/o plan) | 2.1 (standalone burn), 2.4 (worsening burn), 2.5–2.8 (margin/rev/opex/WC erosion), 2.10 (single anchor), 2.11–2.14 (credit pressure/tight covenants/neg watch) | 2.10 hard-to-value bypass allowed w/ strong Gate 3.8/Gate 4 |
| 3 — Sentiment, Ownership & News | 3.1 (active fraud/regulatory), 3.2 (unpriced thesis-break), 3.3 (dilution-as-plan) | 3.7 (heavy fresh neg news), 3.10 (bear case unwritten), 3.11 (entrenched/bad governance) | 3.4–3.6 (plan), 3.8 (insider buys), 3.9 (revisions), 3.12–3.13 (bonus) |
| 4 — Technicals & Sizing | 4.4 (no levels), 4.7 (no risk plan), 4.8 (no exit plan) — *red for entry until written* | 4.1 (falling knife), 4.2–4.3, 4.5 (chasing spike), 4.6 (below 200d), 4.9 | 4.10 (options), 4.11 (Confidence %) |

### Decision Rule *(no `3+ 🟡 = WATCH` hard cap)*
- **Any 🔴 → no position.** Record reason and stop.
- **High Confidence (e.g., 70–100%, 0–1 🟡):** Standard full position size per `src/backtest/engine.py` / portfolio cap.
- **Medium Confidence (e.g., 40–69%, 2–3 🟡):** Reduced position size + explicit monitoring trigger per yellow item.
- **Low Confidence / Asymmetric (e.g., 20–39%, 4+ 🟡):** Allowed **only** if payoff is highly asymmetric; **small "tracker/starter" size** (e.g., 0.25×–0.5× normal size) balanced inside the broader portfolio.

**Advisory only — Pi proposes, human approves.**

---

## Pre-Filtering Screener Architecture (Multi-Track)

Rather than a single rigid screener, run **4 parallel lightweight screeners** feeding a single deduplicated **Tracking Watchlist** (`Pre-Gate 0.1`):

| Track | Signal Premise | Suggested Filter Criteria | Best Source / Tool |
|---|---|---|---|
| **1. Insider-Led Inflection** | Execs stepping in after a sell-off before fundamentals/news turn | US-listed; Open-market buys in last 30–60d; **≥ 2–3 insiders OR ≥ $200k aggregate** (highlight CEO/CFO/Chairman buys & 5+ cluster buys); Price down ≥ 15% from 52w high | OpenInsider (`src/openinsider/cli`) |
| **2. Classic Beaten-Down Value** | Deep discount vs. history/assets, market overly pessimistic | US-listed; Market cap $100M–$10B; **Down ≥ 35–40% from 5y high**; EV/EBITDA < 8× or P/B < 1.2× or P/S < 1.0×; Dollar vol ≥ $500k/day | `src/screening/universe.py` + `yfinance` / EDGAR |
| **3. Skepticism / Squeeze Fuel** | Heavily shorted names showing early stabilization | US-listed; Market cap $100M–$10B; **Short interest ≥ 8–10% of float**; Price ≥ 10% off 52w low OR positive 30d return | `finnhub_news.cli_metrics` / `yfinance` |
| **4. Credit / Stress-Recovery** | Leveraged companies priced for bankruptcy that can still survive | US-listed; Net Debt/EBITDA ≥ 3×; **Down ≥ 40% from 5y high**; Positive operating cash flow (OCF > 0) or stable gross margins | EDGAR (`src/agents/verdict`) |

**Operating cadence:** Run Tracks **1 & 3** weekly; Tracks **2 & 4** monthly (and after any >5–10% broad market drawdown). Tickers hitting **2+ tracks simultaneously** jump straight to the top of the full checklist queue.