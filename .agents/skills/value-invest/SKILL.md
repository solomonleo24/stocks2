---
name: value-invest
description: Deep-value screening and evaluation of beaten-down small/mid-cap NASDAQ stocks (GME/AMC-pandemic-style setups) for long-term positions, plus drift-trigger collars on mega/large-cap dip candidates (Step 8). Use when looking for heavily discounted names with life left, running the 4-gate risk checklist (screen → fundamentals → sentiment/news → technicals), scoring a candidate red/yellow/green before considering entry, or sizing starter collar positions on Extreme-regime large caps.
---

# Value-Invest Skill — 4-Gate Deep-Value Flow

**Thesis:** small/mid-cap NASDAQ names down heavily from their 5-year high
(guide: ~40–50%) but still with "life left" — sound-enough fundamentals to
survive, a growth plan, insider conviction, and a tradeable setup. Long-term
positions. Advisory only — Pi proposes, human approves; never execute.

**The checklist is the contract.** Every candidate runs through
[`CHECKLIST.md`](CHECKLIST.md) — 4 sequential gates, each item scored
🔴 red (hard failure) / 🟡 yellow (risk, waiver required) / 🟢 green.
Any red stops the stock; yellows accumulate against it. Read the checklist
before starting and keep it open while scoring.

## Prerequisites

Gate 2 reuses the verdict agent, so the local 7B server must be running:

```bash
scripts/start_servers.sh
curl -s http://127.0.0.1:8081/v1/models | python -m json.tool   # verify
```

If a llama-server already serves this Pi session, do NOT kill it — check
`lsof -i :8081` first.

---

## Step 1 — Universe + setup screen (Gate 1)

Run once per cap bucket (`small`, then `mid`). The Nasdaq universe pull
handles the cap-band filter (`--marketcap`):

```bash
python -m src.screening --screener drawdown_3m --marketcap small \
    --min-price 1 --min-volume 1000000 --lookback 126 --top-n 50
python -m src.screening --screener drawdown_3m --marketcap mid \
    --min-price 1 --min-volume 1000000 --lookback 126 --top-n 50
```

This is the **coarse net**: in-band cap bucket, liquid (≥ $1M ADV), ≥ $1,
currently in drawdown. It writes to `screened_universe`.

**The 5-year drawdown filter (item 1.4) is a post-pass** — the screening
CLI only caches ~6 months of prices, so compute the 5y drawdown from the
technical cache (which syncs full history):

```python
import numpy as np
from src.screening.universe import fetch_universe
from src.ingest.technical_storage import get_technical_or_fetch

entries = fetch_universe(marketcap="small")  # then "mid"
rows = []
for e in entries:
    tech = get_technical_or_fetch(e.ticker, "data/stocks.db")  # period="max"
    highs = np.array([float(r["high"]) for r in tech])
    closes = np.array([float(r["close"]) for r in tech])
    window, last = highs[-1260:], closes[-1]          # ~5y of trading days
    hi = window.max()
    dd = (hi - last) / hi * 100
    if dd >= 30:                                       # guide band ~40–50
        rows.append((e.ticker, round(dd, 1), tech[-1]["date"]))
rows.sort(key=lambda r: -r[1])
print(rows)
```

Score Gate 1 items from the output: drawdown % and high date (1.4),
volume/liquidity (1.7/1.8), price floor (1.3). Guide items outside the
band score 🟡, never 🔴.

## Step 2 — Short-interest guide (item 1.9)

For the survivors, pull short interest — a guide for skeptical/bearish
Wall St sentiment (~5% of float, up to ~15%), never a veto:

```bash
python -m src.finnhub_news.cli_metrics TICK1 TICK2 TICK3 \
    --fields shortInterest,shortInterestRatio,marketCapitalization
```

Record actual SI% and the data date in the scorecard. 🟢 inside ~5–15%,
🟡 far outside, no red path.

## Step 3 — Fundamentals via the verdict agent (Gate 2)

Reuse the verdict agent's fundamentals chain — don't reimplement:

```bash
python -m src.agents.verdict --tickers TICK1 TICK2 TICK3   # batches of 3–5
```

Read `src/agents/verdict/reports/<date>_<tickers>.md`. Score:

- **2.1** — the report's zero-growth cash-runway gate (from
  `src/fundamentals/runway.py`, ≥ 8 quarters / 2y at current burn).
  Gate fail → 🔴, deterministic DISTRESSED, stop.
- **2.2–2.4** — going-concern language, `st_debt_coverage`, `burn_trend`
  (in the report / `CashRunway.to_dict()`).
- **2.5–2.9** — margins, revenue trajectory, opex, working capital,
  accounting flags (fundamentals section + latest 10-K/10-Q via
  `python -m src.ingest fundamentals --tickers TICK` if you need the raw
  filing extract).
- **2.10–2.11** — valuation anchors and the downside scenario from the
  report's valuation/DCF section.

Verdict DISTRESSED *via the runway gate* → 🔴 automatically. Verdict
DISTRESSED for other reasons → check the bucket table from Step 3b first:
if the distress rests only on trailing multiples or technicals against a
CYCLICAL_TROUGH profile, score it UNKNOWN (🟡) pending the Pi deep-dive;
otherwise 🔴 on the specific failed checklist item. WATCH from the agent
→ treat the underlying data gaps as 🟡/UNKNOWN.

## Step 3b — Bucket the run, then deep-dive with Pi (required)

The 7B verdict is a **triage signal, not the analysis**. It reliably
flags survival risk (runway gate) but historically misreads cyclical
troughs as distressed — inflated trailing P/E at depressed earnings is
the deep-value signature, not a disqualifier. The workflow now carries a
deterministic `Cycle profile` per ticker and assigns every name a
**bucket**:

| Bucket | Meaning | Action |
|--------|---------|--------|
| DISTRESSED | Survival risk (runway gate, negative EPS **and** FCF, debt wall) | Rejected — unless the deep-dive shows the distress story is actually cyclical |
| INVEST | Verdict agent: survivable and cheap enough to study | **Pi deep-dive** |
| CYCLICAL_TROUGH | Depressed earnings, cash generation intact (WATCH verdict + trough profile) | **Pi deep-dive** |
| WATCH | Mixed signals / missing data | Re-run later; deep-dive only if a specific gap resolves |

1. Read `src/agents/verdict/reports/<date>_<tickers>.md` and report the
   full bucket table (ticker → verdict → bucket → cycle profile) to the
   human **before** any further scoring or sizing. The bucket table is
   triage — it is NOT the comprehensive report.

   **Ordering rule (learned the hard way):** the deep-dive colors below
   are *provisional* until Gates 3 and 4 are scored. Do NOT write the
   comprehensive per-ticker scorecards (Step 6) before every gate has
   run — a Gate-2-clean name can still die on insiders (3.8), a
   regulatory overhang (3.1), or a falling knife (4.1), and writing the
   report first wastes the analysis and misleads the human. Surface
   interim findings in chat; write files only at Step 6.
2. For **every INVEST and CYCLICAL_TROUGH name** (and any DISTRESSED
   whose distress rests on multiples rather than cash), run Pi's own
   deep fundamental analysis — this is where the real checklist colors
   come from; the verdict report is one input, not the verdict:
   - **Filings**: `python -m src.ingest fundamentals --tickers TICK` —
     read the 10-K/10-Q extracts: revenue by segment/end-market, margin
     lines, debt maturities, going-concern language.
   - **Survival (2.1–2.4)**: recompute `CashRunway` inputs yourself;
     verify burn trend across fiscal years, not just the latest.
   - **Earnings quality (2.5–2.9)**: gross/operating margin trend vs 5y;
     revenue trajectory — cyclical (cite end-markets, backlog, channel
     inventory) vs secular decline; working-capital turns.
   - **Value (2.10–2.11)**: value on NORMALIZED earnings, never the
     trough — 5y avg EPS × sector-appropriate P/E, EV/Sales vs own
     history, FCF yield. Require two margin-of-safety anchors with
     numbers cited.
   - **Both sides written**: the bear case (why the drawdown is a value
     trap) and the bull case, each with the specific numbers that decide
     between them. No bear case → the name is not understood → 🟡.
   - Record every color in the scorecard (Step 6) with the citation —
     filing section, CLI output, or computed ratio.
3. Only after the deep-dive: proceed to Step 4 (sentiment/insiders) and
   Step 5 (technicals) for names that survive it — for EVERY gate-
   surviving name, not just the top pick, so the Step 6 scorecards are
   complete when written.

## Step 4 — Sentiment, news & insiders (Gate 3)

```bash
python -m src.finnhub_news.cli_news TICK1 TICK2 --days 30        # news tone (3.7)
python -m src.finnhub_news.cli_metrics TICK1 --recommendations --earnings  # 3.9
python -m src.openinsider.cli TICK1 TICK2 --days 90 --json       # 3.8 insider buying
```

- **3.1–3.3** hard disqualifiers: read the news output for investigations,
  guidance withdrawals, S-3/ATM shelves + repeated offerings. Any hit → 🔴.
- **3.8:** open-market purchases by officers/directors in the last ~90
  days, ideally a cluster. Cluster buys → 🟢; no buys (sells-only or
  zero activity) → 🟡 inconclusive — waivable, not a forced WATCH.
  **Sells are informational only, never 🔴** — insiders sell for
  diversification, taxes, 10b5-1 plans; not every sale is a thesis
  signal.
- **3.4–3.6 growth plan:** find the documented plan (earnings call, 8-K,
  investor deck — cite sources), check it's funded inside the Gate-2
  runway, and look for one quarter of execution evidence. Vague plan → 🟡.
- **3.10:** write the one-paragraph bear thesis yourself. Can't → 🟡.

## Step 5 — Technicals (Gate 4)

Sync and inspect price structure (never overrides Gates 1–3):

```bash
python -m src.ingest technical --tickers TICK1 TICK2
```

Use the verdict report's technical/projection section plus
`src/technical/calculations` for indicators. Score:

- **4.1/4.4/4.7/4.8 (required for entry):** no fresh lows ≥ ~3–4 weeks;
  52w low / base support / resistance defined; ATR-based position size and
  stop; exit plan written (stop + thesis-invalidating fundamentals
  triggers + re-run this checklist at each earnings date). Missing any →
  🔴 *for entry*.
- **4.2/4.3/4.5/4.6/4.9/4.10** are 🟢/🟡 plus-factors: capitulation
  signature, volume pattern, RSI divergence, 200d MA, short-interest trend
  (rising SI into strength = squeeze fuel; falling SI = mere covering),
  options liquidity.

## Step 6 — Scorecard & decision

**Run this only after Gates 1–4 are all scored for the ticker.** The
scorecard is the comprehensive report — every gate's colors, waivers, and
the decision in one place. Writing it gate-by-gate produces stale
reports that have to be rewritten.

Write the report to `.agents/skills/value-invest/reports/<date>_<ticker>.md`.
**Score by section, not altogether** — each gate gets its own block with
its own tally and section verdict, so waivers and re-runs target the
section that actually failed:

```markdown
# TICKER — value-invest scorecard (YYYY-MM-DD)
Thesis: one paragraph. Bear case: one paragraph.

## Gate 1 — Screen/Setup
| Item | Color | Evidence |
|------|-------|----------|
| 1.4 drawdown | 🟡 | -43% from 5y high 2024-03-12 |
...
Gate 1: N 🟢 / N 🟡 / N 🔴 → CLEAN | CAUTION (waivers: ...) | RED

## Gate 2 — Fundamentals
...(same shape)...

## Gate 3 — Sentiment/News
...

## Gate 4 — Technicals
...(🔴 here reads "RED (entry)" — blocks entry, not thesis)...

## Summary
| Section | 🟢 | 🟡 | 🔴 | Verdict |
|---------|----|----|----|---------|
| 1 Screen | 4 | 1 | 0 | CAUTION |
| 2 Fundamentals | 6 | 2 | 0 | CAUTION |
| 3 Sentiment | 5 | 2 | 0 | CAUTION |
| 4 Technicals | 3 | 2 | 1 | RED (entry) |

Totals: N 🟢 / N 🟡 / N 🔴
Decision: CANDIDATE | CONDITIONAL (waivers listed) | WATCH | REJECTED
Sizing/exit proposal (only if CANDIDATE/CONDITIONAL): ...
```

Section verdicts: 0 🟡 & 0 🔴 → CLEAN; any 🔴 → RED (Gate 4 reds say
"RED (entry)"); otherwise CAUTION with the 🟡 count listed as required
waivers. The overall Decision still follows the decision rule below —
section scores inform it, they don't replace it.

Decision rule (from CHECKLIST.md): any 🔴 → REJECTED, stop. 0 🟡 →
CANDIDATE. 1–2 🟡 → CONDITIONAL with per-item waivers + monitoring plan.
3+ 🟡 or required UNKNOWN → WATCH. For CANDIDATE/CONDITIONAL names, plan
entry/exit via a sandbox strategy in `src/sandbox/strategies/`
(see the `stock-screen` and `strategy-creator` skills), then present to
the human.

## Step 7 — Options analysis & daily watchlist (standing practice)

For **every name that reaches the options stage** (i.e. survives the deep
dive and has a defined direction), define the options strategy *and* the
exact parameters to monitor, then append it to the watchlist. This turns the
deep dive into a lightweight daily check — no need to re-run gates 1–4 each
morning.

**Options tooling** (advisory only — no auto-trading, AGENTS.md):

```bash
# Fetch + store option chains (yfinance) into SQLite
python -m src.ingest options --tickers TICK1 TICK2 --max-expirations 4

# Analyze a defined-risk bear call spread from stored data
python -m src.ingest options-spread --ticker TICK --expiration YYYY-MM-DD \
    --short-strike S --long-strike L
```

The analyzer reports net credit, max profit/loss, breakeven, a normal-
approx probability of profit (from IV + DTE), and a liquidity check (OI +
bid/ask width). **Always sanity-check risk/reward and liquidity before
recommending** — a 1:5 risk/reward at ~70% POP is a "pick up pennies"
structure that is thin-to-negative after the spread; say so honestly rather
than presenting it as attractive.

**Strategy-definition guidelines:**
- **Long candidate in an uptrend** → no short spread; consider a bull put
  spread or covered call *after* entry to finance. Never short call strength
  into a confirmed trend (beat-and-raise + buyback + RSI>70 = momentum, not
  a blow-off top).
- **Extended / chasing name** → a bear call spread is a *hedge/overlay* on a
  long, or a post-reversal-trigger trade — not a standalone short. Flag the
  poor payoff explicitly.
- **Falling knife** → no options play (don't short the knife, don't long the
  base-less name). Wait for stabilization.
- Prefer the nearer monthly expiry with the most liquid short leg (highest
  OI, tightest spread); keep the long leg defined-risk.

**Watchlist** (`.agents/skills/value-invest/watchlist.json`, **schema v2**)
— one entry per name, structured so a daily check runs *without
interpretation*. Every entry carries:

- `priority` (1 = most actionable today) and `distance_to_entry_pct`
- `thesis`, `decision`, `direction`, `sector` (sector feeds the cap in
  `_meta.risk_policy.sector_caps_pct`)
- `indicators` — as-of **reference values only** (last, sma20, sma200,
  rsi14, above_200d). SMA20/SMA200 drift within days: **always compute at
  check time** (`--refresh`), never treat file values as trigger inputs.
- `entry_plan` + `risk` block — proposed size %, stop/thesis-exit level,
  target, min reward:risk (2.0), earnings-hold rule. Risk values are
  **proposed, human-approval required**. No entry without a stop.
- `events` — `next_earnings` date plus quarterly items (subscribers,
  margins, 13F filings, leverage) each with a `next_check` date. Quarterly
  fundamentals are NEVER daily triggers; they live on the event calendar.
- `triggers` — typed and machine-checkable, never prose:
  `{id, type: entry|invalidate|info, metric, op, value, confirm_days,
  action}`. `op` may compare against a computed level (`lt_value`/`gt_value`
  with `"sma200"` etc.). **Only `entry`/`invalidate` escalate**; `info`
  triggers count or log (e.g. "RSI > 70, don't chase" never re-runs the
  checklist). Vague terms use the numeric definitions in
  `_meta.definitions` (volume_ratio ≥ 1.5, higher low ≥ 2%, base = 15
  sessions + close > sma20 + higher low).
- `fundamentals_provenance` — source, `as_of`, `stale_after_days` per
  value (short interest, FCF yield, leverage, 13F stakes). Refresh stale
  values from source before they can support an entry decision.
- `state` — `last_price`, `last_triggered`, `low_watermark`,
  `sessions_since_low`. Counters are **counted, not re-judged** (e.g.
  "no fresh low ≥ 15 sessions" is `sessions_since_low >= 15`), and a
  fired alert is recorded so it doesn't refire daily.

**No example option structures in the file** — strikes/credits go stale and
negative-EV spreads invite misuse. Define structures on demand at Step 7
with the options tools below, and only when a position or trigger exists.

Render the daily-check view with:

```bash
python -m src.agents.watchlist --refresh  # daily scan + LIVE indicators
python -m src.agents.watchlist --refresh --json  # raw + _live_indicators
```

**Daily cadence:** run `--refresh`, scan in priority order. For each
`ESCALATE`-tagged trigger that confirms, **escalate** — re-run the full
checklist (gates 1–4) for that ticker before acting; for `info` triggers,
update `state` in the JSON only (watermark, counters, `last_triggered`).
Honor the earnings rule: no new entries within ±3 sessions of
`next_earnings`. The watchlist is the fast path; the deep dive is the
escalation path.

## Step 8 — Drift-trigger collars on beaten-down mega/large caps

A second entry track alongside the deep-dive flow: when the daily screen
surfaces heavily-drawn-down **mega/large-cap** names (`megacap_regime`,
see `stock-screen` skill), fit each passer against the drift-rev regime
engine (`src.sandbox.indicators.regime.RegimeEngine`, 5y log-regression,
z in residual σ). Names through Gates 1–4 whose z trips an **Extreme /
dislocation threshold (z ≤ −2.0, ideally ≤ −2.5)** AND hold verified
fundamentals (raised or stable guide, positive FCF, dividend/buyback floor)
are *dip-staging* candidates rather than deep-value survivors.

**First play = testing the waters with a collar** — stock + one protective
OTM put controlling the same share count (a married put; a true collar with
a financing short call is NOT used — keep full upside participation while
the thesis is still being learned):

- **Size:** starter lot only (~$1.2–1.9k all-in on a ~$3k book); never the
  full intended position before an earnings catalyst resolves.
- **Put selection:** 60–120 DTE monthly expiry; strike at or slightly below
  the next planned add-on level so the floor doubles as the re-entry trigger;
  effective floor = strike − premium paid → that number IS the hard stop
  (exit fully if close trades through it, then re-evaluate).
- **IV reality check before buying protection:** single-name IV/RV < 1 means
  insurance is priced off realized chaos, not fear — fine, but note it in
  the scorecard; elevated event IV inside the put's life argues for the
  shorter tenor or waiting out the print.
- **Liquidity rule:** these books are thin (OI often <50, $0.50+ spreads).
  Limit at/near mid only, one contract per lot, re-quote immediately before
  placement (marks move 50% between sessions).
- **Second lot / LEAPS leg are gated, never simultaneous:** after the next
  report, re-run the gates and learn from the first lot before deploying
  capital again — either repeat the same collar on a dip test toward the
  lower band, or graduate to a longer-dated LEAP once IV has deflated and
  the guide confirms an EPS path. Phase-2 entries require their own explicit
  approval; no batch approvals across lots (AGENTS.md).
- Scenario math (flat-core vs FL-style drag cases) belongs in the plan doc:
  each scenario must show where the hard stop sits relative to the bear-case
  fair-value zone BEFORE entry, so exits follow rules instead of feelings.

**Reference case study — DKS, 2026-12-28:** screened via `megacap_regime`,
z −2.86 Extreme with exhaustion close (IBS 0.07), verified raised FY26 guide
(~10.7x fwd), 4% dividend + buyback floor, de-rating traced to Foot Locker
integration rather than core decay. Executed: 10 sh @ limit $126.50 GTC +
long Jan-29 '27 $120P @ limit $3.15 (floor ≈ $116.87); hard-stop rule = full
exit below $116 then re-evaluate; $120 alert armed as the tranche-2 re-entry
trigger; LEAPS phase gated on the Mar-27 print learnings. Plan doc:
`.agents/skills/drift-rev/watchlist_2026-12-28_DKS_plan.md`; machine record
appended to drift-rev `state.json` (`manual_plan_entry`). Note the split:
single-name position math lives in value-invest scorecards, while the regime
trigger itself is owned by the drift-rev skill — cross-reference both files.

## Known gaps / TODO

- **No dedicated 5y-drawdown screener yet** — Step 1's post-pass snippet
  fills the gap; consider a `drawdown_5y` module in
  `src/screening/screeners/` (see `strategy-creator` skill for the
  pattern) if this flow runs often.
- **Short interest isn't in the screening pipeline** — Step 2 is a manual
  CLI pass; a `shortInterestRatio` field on `UniverseEntry` would let the
  screen rank by it directly.

## Rules

- Gates run **in order** — never score Gate 4 to rescue a Gate 2 red.
- Advisory only — no auto-trading (AGENTS.md). Pi proposes, human approves.
- Cite evidence (report sections, CLI output, filing extracts) for every
  color; surface confidence and the bear case in every recommendation.
- Re-run the full checklist at each earnings date for held positions.
- **Options are advisory only** — never place orders; present structure +
  payoff + monitor parameters for human approval (AGENTS.md).
- **Every deep-dived name gets a watchlist entry** (Step 7, schema v2)
  with typed triggers, a risk block, an event calendar and state, so daily
  checks don't require re-running the deep dive. Escalate to a full
  checklist re-run only when an `entry`/`invalidate` trigger confirms;
  `info` triggers update state only.
- **Moving averages are computed at check time** (`--refresh`), never read
  from the watchlist file. Quarterly fundamentals are checked on their
  `next_check` dates, not daily.
- **Watchlist risk values are proposals** — position size, stop, target and
  sector caps require human approval before any position (AGENTS.md).