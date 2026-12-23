---
name: etf-regime
description: Regime-based ETF income strategy (SPY-first) — 5y log-regression z-score classifies the market into four regimes driving a core-hold + put-credit-spread / covered-call / LEAPS / dip-cash program. Use for the daily ETF regime read, sleeve proposals (strikes, DTE, credits), or to backtest the options sleeve.
---

# ETF-Regime Skill — Regime-Based ETF Income Program

**Thesis:** hold a long-term-upward-drift ETF through every regime and
monetize the expected reversion-to-the-mean drift around it — put credit
spreads for premium (capped-risk, no assignment), covered calls when
extended, deep-ITM LEAPS at extreme dislocation, T-bill yield on the reserve;
dip entry is the dip-cash staging's job. The regime is a
z-score of log-price vs a **5-year log-regression line in units of the
regression residual σ** — IV and RV never touch the regime classification
(they price the sleeve).

**Plan / design decisions:** `.agents/plans/etf_regime_plan.md`.

## Regime table (source of truth)

| Regime | z | Core shares | Short sleeve | Long sleeve | Dip cash |
|--------|---|-------------|--------------|-------------|----------|
| Extended | z ≥ +1.5 | Hold 100% | Put credit spread 15–20Δ short @ −1.5σ, long −2.0σ; CC optional 10–15Δ on 25% | None | T-bill yield |
| Normal | −1.0 < z < +1.5 | Hold 100% | Put credit spread 30–45 DTE, short −1.5σ / long −2.0σ (50% TP on credit / 21-DTE roll) | None | T-bill yield |
| Tier 1 Dip | −2.0 < z ≤ −1.5 | Hold | Put credit spread 20–30 DTE, short −2.0σ / long −2.5σ | None | Deploy 30% on fast exhaustion (IBS < 0.20) |
| Extreme Dislocation | z ≤ −2.0 | Hold | Compress DTE 7–14; OTM-only (pause when the band is at/below spot); pause if over-allocated | 2+yr ITM LEAPS 0.80Δ ≤ 15–20%; diagonalize @ 0σ; −40/−50% stop, 180-DTE time stop | Remaining 70% staged @ −2.0σ / −2.5σ |

**Spreads replaced CSPs (2026-12-22):** the short put is wrapped with a long
put `pcs_width_sigma` (default 0.5) below — assignment risk is capped at
`width − credit`, max-loss margin replaces strike collateral, and the
"take assignment" share accumulation is gone: **dip-cash staging is the only
share-accumulation mechanism**. Evidence: `src/strategy/notebooks/spy_exploration.ipynb`
§5 (SPY $100k, 2021→2026: premium sleeve +$41k vs +$1.9k, ITM tail capped).

**Tracked universe:** run all three together — `--tickers SPY,QQQ,SPYM`
(state.json is replaced per run, so one run holds the whole book).
**SPY is the trading vehicle at $100k** (as of 2026-12-22, SPY ≈ $728):
a −1.5σ/−2.0σ put credit spread margins at ~$2.1k per contract (max loss =
width − credit) — the structure that fits the account, where a CSP's ~$69k
strike collateral did not. SPYM options are thin (OI ~16, wide spreads):
limit orders at the mid, expect partial fills, one contract at a time.
Spreads never assign — no band-strike share accumulation.

## Daily workflow

### 1. Run the regime CLI

```bash
.venv/bin/python -m src.strategy.etf_regime --tickers SPY
```

The command:
1. Fetches option chains for **DTE-targeted expirations** (the regime CSP
   windows' midpoints — ~10/25/37 DTE, not "nearest first"; ETFs list
   dailies/weeklies ahead of the monthlies) and stores them in SQLite —
   every run grows the forward chain corpus.
2. Fits the 5y log-regression on cached price history (fetches from Yahoo
   if the cache is empty) and classifies the regime.
3. Prints the regime, bands, vol stats (RV20/RV60/ATM IV/IV30/IBS), and
   concrete sleeve proposals (short+long strikes from the σ-band, listed
   when the chain has them, BS net credit + max loss + POP(credit)/
   POP(profit), TP/roll plan).
4. Writes the run report to `.agents/skills/etf-regime/state.json`
   (`last_run` + `runs[]`) — the daily watch record.

Useful flags: `--no-fetch` (stored chains only, no network), `--json`
(machine-readable), `--window-years`, `--vrp` (override the per-ETF
variance-risk premium), `--state-path`.

### 2. Read the output, propose, log

- Report the regime, z, band levels, and each proposal to the human with
  the rationale line. **Advisory only — Pi proposes, human approves; no
  trade executes without the human's explicit per-trade approval**
  (AGENTS.md).
- **Always present real chain numbers, never synthetic ones** (human
  directive, 2026-12-23): before reporting any sleeve proposal, validate
  every leg against the live Robinhood chain (`get_option_chains` →
  `get_option_instruments` → `get_option_quotes`) and quote the real
  mark/bid-ask/IV/delta/POP/OI. The CLI's BS credit/POP (DTE-window
  midpoint + RV+VRP) is an internal floor estimate — never quote it to
  the human. If a leg is not listed, say so explicitly and propose the
  nearest listed strike instead of pricing it synthetically.
- Regime transitions matter more than levels: an **Extended → Normal** flip
  ends CC eligibility; a **Normal → Tier 1** flip moves spread strikes to
  the −2.0σ/−2.5σ pair and arms the 30% exhaustion deploy (needs IBS < 0.20
  confirmation on the day — the CLI prints IBS); **Extreme** arms LEAPS +
  the staged 70% deploy at fresh −2.0σ/−2.5σ touches.
- Log the day's read in the chat; `state.json` holds the machine record.
  Compare consecutive runs to detect flips (`jq '.runs[0].regime'`).

### 3. Position tracking (Robinhood MCP)

Open sleeves are tracked from the broker, not by hand — see the Robinhood
MCP section below. `get_option_positions` + `get_equity_positions` +
`get_option_orders` give the live book; a CSP's TP/roll status is
re-derivable from the live mark vs entry premium (50% TP, roll at 21 DTE)
via `get_option_quotes`. `state.json` still holds the regime/chain record;
keep manual notes in the chat log or extend `state.json` by hand.

### 4. News pull (every check-in — night AND morning)

Finnhub is the news source — the Robinhood MCP has **no news feed**; use
its context tools alongside:

```bash
.venv/bin/python -m src.finnhub_news.cli_news SPY QQQ SPYM --days 1 --market
```

- `get_earnings_calendar` (7d, `filter=high_market_cap`) — the week's
  report risk (a quiet holiday week reads as empty, not broken).
- `get_equity_analyst_ratings` — single-name context; ETF coverage is
  sparse (SPY/QQQ/SPYM return none — expected).
- Finnhub company news for broad ETFs skews generic (market/retirement
  articles) — treat it as market backdrop, not a ticker-specific signal.

**Cadence:** *night check* — regime CLI (all three), news pull, compare
`state.json` runs for flips, validate sleeve proposals against live
chains, present the read. *Morning check* — re-run the CLI (fresh
chains), re-validate proposals against live chains, re-pull news, check
funding/positions, present the day's plan.

**Session watchlist:** the night check writes the next session's entry
candidates, preconditions, and monitor plan to
`.agents/skills/etf-regime/watchlist_YYYY-MM-DD.md` (manual note; one file
per session, never edit a past one). Read it at the start of the morning
check. `state.json` holds the machine record; the watchlist holds the
human-approved proposal set.

## Robinhood MCP integration (broker layer)

The `mcp__robinhood_trading` server is the **live** data + execution layer;
the CLI (yfinance → local `option_chains` corpus) stays the regime engine
and forward-corpus builder. Load tool schemas via codemode `api(...)`
before calling — never from memory.

**Accounts (verified 2026-12-22):**

- **MCP (•••894)** — the only account tradable by the agent. Limited
  margin, **option_level_2**: long options, covered calls, cash-secured
  puts — every single-leg sleeve in this skill. **Currently $0, no
  positions** — dry-run/advisory only until funded.
- Default margin (•••813) — read-only for the agent (use for reads only if
  sleeves are held there; confirm with the human which account the program
  runs on before passing an `account_number`).
- `human_must_approve_trades` is **true** on •••894 (verified 2026-12-22):
  every agent-placed order waits for in-app approval — a second gate on
  top of the AGENTS.md rule. No trade executes without explicit human
  approval, chat-side and app-side.

**Tool map (daily workflow):**

| Step | Tools | Notes |
|------|-------|-------|
| Validate a proposal vs the real chain | `get_option_chains` → `get_option_instruments` (chain_symbol, expiration_dates, type, strike_price) → `get_option_quotes` | Real IV/delta/greeks/bid-ask/OI for **both** spread legs; `chance_of_profit_short` ≈ the CLI's POP(credit). Flag synthetic numbers whenever no listed contract backs a leg. |
| Live spot / prior close | `get_equity_quotes` | Cross-check the CLI spot. |
| Position / order tracking | `get_option_positions`, `get_equity_positions`, `get_option_orders` | `account_number` required — confirm with the human, don't default. |
| Sizing checks | `get_portfolio` | CSP cash-secures strike × 100; buying_power is authoritative. |
| Option price history | `get_option_historicals` | Per-contract OHLC bars — can seed VRP calibration without waiting months for the corpus. |
| Execution — **only with explicit human go-ahead** | `review_option_order` → `place_option_order` → `get_trade_approvals` | Level 2 = single-leg only; diagonalize-at-0σ is built as single-leg orders (below). Placed orders wait for in-app approval. |

**Validation example (2026-12-22 run):** CLI proposed SPY 693P 2027-01-29
(synthetic: prem $3.33, Δ ≈ −0.16, POP 83%). Real chain: strike listed &
tradable, mark $4.55 (4.51/4.58), IV 19.2%, Δ −0.18, POP 83.1%, OI 264 —
real IV prices the put ~37% above the RV+VRP synthetic. **Quote the real
mark when presenting; the synthetic premium is a floor estimate.**

## Backtesting

### Options sleeve (synthetic pricing — plan decision #5A)

yfinance stores no historical chains, so the sleeve backtester prices
options via Black-Scholes off the rolling RV(20) path + the per-ETF VRP
(`RegimeConfig.vrp`), with strikes on the σ-band grid. It backtests the
*mechanics and economics* (premium income, 50% TP, 21-DTE rolls, expiry
assignment into core shares, CC call-aways, LEAPS stops/time stops/
diagonalize-at-0σ, T-bill carry), **not** real IV dynamics.

```python
from src.backtest.options_backtest import run_options_backtest
from src.backtest.data import to_ohlcv_frame  # or build the frame directly
from src.strategy.etf_regime.planner import RegimeConfig

result = run_options_backtest(frame, config=RegimeConfig(vrp=0.03),
                              ticker="SPY", cash=1_000_000)
print(result.summary())
# result.option_trades — ledger: structure, outcome
#   (tp/roll/expired_otm/expired_itm/expired_itm_capped/called_away/
#    stop/time_stop/diagonalize/eod) + long_strike/width/margin columns
# result.equity_curve — cash + reserved collateral + shares + long options
#   − short options
```

Read `outcome` mixes, not just totals: a run whose spread P&L is all `roll`
losses is bleeding through rolls; LEAPS `stop` clusters mean the dislocation
was deeper than the −45% stop assumed. Spread mechanics worth knowing:

- **Entries are OTM-only** — the backtester pauses when the short strike is
  at/below spot (a deep-ITM spread is a financing position whose max-loss
  sizing diverges).
- **Default `roll_dte=21` exceeds every DTE window** — spreads are rolled
  before they can expire, so `expired_itm*` rows only appear when `roll_dte`
  sits below the DTE windows (e.g. 0). The capped settlement path is covered
  by the deep-crash tests with `roll_dte=0`.
- **Survivability invariant:** every spread row satisfies `pl >= -margin`
  (margin = reserved max-loss collateral, logged per trade); margin + credit
  fully pre-fund the worst-case settlement.

### Core sleeve (real price data, validated)

`EtfRegimeStrategy` is a `BaseStrategy` — it runs through the standard
equity engine and the step1–step4 validation flow (see the
`strategy-creator` skill):

```python
from src.backtest.engine import run_backtest
from src.strategy.etf_regime.strategy import EtfRegimeStrategy

result = run_backtest(EtfRegimeStrategy(window_years=5), frame,
                      ticker="SPY", cash=100_000)
```

The core-sleeve signal is BUY at ≤ −1.5σ (engine add-on merge produces the
staged deployment) and SELL only on the trend gate. **Any parameter change
must pass the permutation gate before OOS spending** — tuning after seeing
permutation results is a separate cycle (`strategy_validation_plan.md`).

## Tunables

All knobs live in `RegimeConfig` (`src/strategy/etf_regime/planner.py`) as
picklable defaults — window/regime z's, spread delta+DTE windows per regime,
`pcs_width_sigma` (long leg = short band − width, default 0.5), TP fraction
(on net credit), roll DTE, CC delta band + share fraction, LEAPS delta/tenor/
cap/stops, dip staging (30/70, −2.0/−2.5σ, IBS 0.20), and the per-ETF
`vrp` + `tbill_rate`. **VRP is per-ETF** (SPY default 0.03): calibrate as
`mean(ATM IV30 − RV20)` over stored chain snapshots as the corpus grows.

## Forward corpus (real-data path)

Every CLI run stores a chain snapshot (`option_chains` table). Over months
this enables: real-IV backtest calibration, VRP estimation, and eventually
replaying real chains through the sleeve. Query with
`OptionsStorage.load_latest_snapshot(ticker)` or raw SQL.

## Known gaps

- **MCP account unfunded** (•••894: $0, no positions) — the program is a
  dry run until the human funds it or points the sleeves at another account.
- **Diagonalize-at-0σ via single legs** — •••894 is level 2; build the
  diagonal as sequential single-leg orders instead of a multi-leg combo:
  hold/buy the deep-ITM LEAPS (one long-call order), then sell the
  shorter-dated call against it (one short-call order). Trade-off vs a
  true combo: no net-price guarantee — leg risk between the two orders,
  so re-quote (`get_option_quotes`) before each leg and review each order
  separately. A genuine multi-leg combo would need option_level_3
  (`get_option_level_upgrade_info`) — not required for this program.
- **No historical chains** — sleeve backtest is synthetic until the corpus
  matures (or a vendor source is added; `get_option_historicals` can
  backfill per-contract bars).
- **LEAPS diagonal rolls** are modeled as flat closes at 0σ, not spread
  construction.
- **Live planner has no OTM check**: the backtester pauses spread sales when
  the short strike is at/below spot, but the CLI still proposes band strikes
  at dislocation — verify spot vs short strike before acting on a proposal.
- **Flat-vol pricing is optimistic on credits**: real put skew makes the
  deeper-OTM long leg dearer, and a real spread pays two legs' bid-ask.
- **state.json history** contains pre-change runs with `"csp"` structures —
  historical record, not migrated.
- **step1–step4 wiring** for `EtfRegimeStrategy` (FROZEN_SPEC) is a
  directed follow-up — point `scripts/step_common.py` at it when ready.

## Rules

- No trade executes without the human's **explicit per-trade approval**
  (AGENTS.md). Pi proposes (structure + payoff + monitor parameters); the
  human approves in chat; only then may `review_option_order` →
  `place_option_order` run — and •••894's in-app approval
  (`human_must_approve_trades=true`) is the second gate. Never place an
  order on the agent's own judgment, and never batch-approve: one explicit
  approval per order.
- The regime z uses **residual σ only**. Never let IV/RV bleed into
  regime classification (plan decision #1).
- Cite the CLI report (bands, z, IBS, IV) for regime context, but **all
  option pricing presented to the human must come from the live Robinhood
  chain** (mark, bid/ask, IV, delta, POP, OI) — never the CLI's synthetic
  BS numbers (human directive, 2026-12-23). Synthetic pricing is an
  internal floor estimate only; if a leg has no listed contract, flag it
  and present no number for it.
- Re-read the regime after every material gap (a −2% day can flip a
  regime); regime flips, not price levels, drive sleeve changes.