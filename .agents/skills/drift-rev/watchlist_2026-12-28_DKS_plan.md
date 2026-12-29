# DKS Two-Phase Plan — approved structure 2026-12-28

Book target ~$3,000. Philosophy: small single-risk trades now; long-dated
LEAPS entry deferred until AFTER the March-2027 earnings catalyst plus
learnings from the near-dated position. All prices = live RH chain quotes
of 2026-12-28 (~12:35 ET), spot $125.93. Re-quote before any order.

Gates (unchanged): •••894 unfunded ($0) + Level 2 → nothing places until
funded; both legs are Level-2-compatible singles; one explicit per-trade
approval each (chat + app); limits at/near mid only.

## Phase 1 — now → Mar 2027 print

### Stock staging
| Tranche | Trigger | Size | Limit | Cost est |
|---|---|---|---|---|
| T1 | discretionary, post-funding | 5 sh | GTC $126.00 | ~$630 |
| T2 | alert: price ≤ $120 (armed ✓ id 371ec42e) | 5 sh | limit $120.50 | ~$600 |

Abort/review: close < $115 OR any 8-K with guidance cut / goodwill
impairment / FL charge revision → stop adding, reassess whole book.

### Options leg — Jun 17 '27 calls (primary pick: smaller single risk)
Preferred: **Jun 17 '27 $145C × 1** — mark $9.50, bid/ask 8.90/10.10, IV
44.7%, Δ 0.41, OI 498. BE $154.50 (+23% from spot in 171d). Max loss
$950 = 32% of book. Rationale: thesis-timed to FY26-Q4/FY27 re-rate window;
cheaper absolute tail than Jan-28; profit can be taken BEFORE the Mar'27
print rather than through it.
Alt (same expiry ladder): 140C @ 11.25 (BE 151.25), 150C @ 8.20 (OI 566).
Entry discipline: limit ≤ mid ($9.40–9.50); if ask runs > $10.10 skip &
reassess. No averaging into a losing option leg.

### Management rules (option leg)
- TP primary: +60% on premium (mark ≥ ~$15.20) → sell half or all; hard TP
  zone: any print ≥ $18 regardless of date.
- Time stop: roll/exit decision by **Feb 19 '27** (~4 months out, pre-print) —
  do NOT carry a near-worthless OTM short-dated call into earnings hoping.
- Stop: underlying closes < $115 OR option mark −50% from entry, whichever
  first → exit the contract. No re-entry without new thesis evidence.
- Earnings rule: position may ride INTO Mar '27 only if ≥ ITM with profit
  cushion; otherwise flat before the print. (The whole point of Phase 1 is
  learning for the LEAPS decision.)

## Phase 2 — post-Mar'27-earnings LEAP (gated, not yet sized/priced)
Trigger window: after DKS reports FY26 Q4 / guides FY27 (~Mar 2027), within
2 weeks of the print. Decide THEN using:
- What actually happened to FL comps / charges / impairment risk;
- Whether FY27 guide implies EPS path ≥ $13;
- Fresh IV/RV read (LEAPS entry wants IV not event-inflated — target ATM IV
  back ≤ ~40%; RV percentile normalizing);
- Regime re-read at that date (z vs bands).
Budget: remaining book after T1+T2 stock (~$1,800 ceiling incl. dividends
earned). Candidate shape to validate live: Jan-2029 tenor, Δ 0.50–0.60,
premium ≤ 60% of allocated budget. If March confirms the bear case instead →
no LEAPS; hold stock per its own rules or exit.

## Cash & later deployment
- Unspent buying power stays idle/cash until Phase-2 gate evaluates (no
  forced deployment).
- Dividends collected along the way ($1.25/qtr ≈ 4% yield on cost basis)
  roll into the Phase-2 budget.
- Drift-rev dip-staging logic still governs sizing if z deepens further;
  conversely a reclaim of SMA200 (~$180 area) ends Extreme-regime status and
  argues against adding, favoring profit-taking per TP rules.

## Monitor checklist (each check-in)
1. Alerts status: $120 price alert + dynamic 20d-SMA cross armed.
2. EDGAR watch CIK 1089063 for new 8-K/10-Q (watch requested — set up pending).
3. Re-quote Jun chain; mark-to-market option leg vs entry; apply TP/time-stop.
4. Regime re-fit DKS weekly at minimum; immediately after any ±5% day.