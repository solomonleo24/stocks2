---
name: etf-regime-unified
description: Unified ETF-regime strategy workflow — mega-cap screening, regime classification (5y log-regression z-score), multi-ticker analysis, news pull, valuation comparison, and sleeve proposals (put credit spreads, LEAPS, dip-buying) using RH MCP as primary data source. Integrates production-ready LEAPS logic (IV/RV filters, ATR sizing, re-entry confirmation) and supports SPY + individual stocks.
---

# ETF-Regime Unified Workflow

**Thesis:** Hold long-term-upward-drift assets (SPY, mega-cap stocks) through every regime and monetize the expected reversion-to-the-mean drift around it — put credit spreads for premium (capped-risk, no assignment), deep-ITM LEAPS with enhanced filters at dislocations, dip-cash staging for share accumulation; all backed by 5y log-regression regime classification.

**Base Components:**
- **Regime Engine:** 5y log-regression z-score (residual σ only — never IV/RV)
- **Sleeves:** PCS (all regimes), Enhanced LEAPS (z ≤ -1.0σ + IV filters), Core dip-buying (z ≤ -1.0σ)
- **Production Features:** ATR-based sizing (2% risk), cooldown periods, ticker-specific configs

**Plan / Design:** `.agents/plans/etf_regime_plan.md` + `ETF_REGIME_PRODUCTION_README.md`

---

## Regime Table (Source of Truth)

| Regime | z | Core Shares | PCS Sleeve | LEAPS | Dip Cash |
|--------|---|-------------|-----------|-------|----------|
| **Extended** | z ≥ +1.5 | Hold 100% | PCS 30-45 DTE, -1.5σ/-2.0σ | None | T-bill yield |
| **Normal** | -1.0 < z < +1.5 | Hold 100% | PCS 30-45 DTE, -1.5σ/-2.0σ | None | T-bill yield |
| **Tier 1 Dip** | -2.0 < z ≤ -1.5 | Hold | PCS 30-45 DTE, -2.0σ/-2.5σ | None | Deploy 30% on IBS < 0.20 |
| **Extreme Dislocation** | z ≤ -2.0 | Hold | PCS paused (OTM-only) | **Enhanced LEAPS** (see below) | Stage 70% at -2.0σ/-2.5σ |

### Enhanced LEAPS Logic (Production v1.1)

LEAPS are **only** bought when ALL conditions are met:

1. **Regime:** z ≤ -1.0σ (more frequent than -2.0σ)
2. **IV/RV < 1.1** — Options are cheap relative to realized volatility
3. **IV Rank < 40%** — Options are historically cheap (bottom 40% of 1-year range)
4. **Mover Rank** — Start analysis with the biggest movers (Day, 3M, 52W) — most dislocated names first (ranking, not a gate)
5. **Re-entry confirmed** — Price has closed back above -1σ (avoid falling knife)
6. **ATR sizing** — 2% risk per trade, volatility-adaptive

**Why these filters matter:**
- IV/RV < 1.1 ensures you're buying cheap options (not overpaying for vol)
- IV Rank < 40% ensures options are historically cheap
- Re-entry avoids catching falling knives (wait for stabilization)
- ATR sizing adapts position size to current volatility

**Ticker-specific configs:**
- SPY, AAPL, MSFT, GOOGL: Standard LEAPS (IV/RV < 1.1, IV Rank < 40%)
- NVDA: More permissive (IV/RV < 1.2, IV Rank < 50%) — high-vol tech
- TSLA: **LEAPS disabled** — extreme volatility, LEAPS don't work

---

## Workflow Overview

```
1. Screen universe → mega-cap stocks (local CLI or RH)
2. Fetch price data (RH primary → yfinance fallback)
3. Run regime classification (5y log-regression z-score)
4. Pull recent news (Finnhub)
5. Compare valuations vs peers (RH fundamentals → yfinance fallback)
6. Generate sleeve proposals (RH option chains → yfinance fallback)
7. Present risk-reward summary with actionable recommendations
```

---

## Step 1: Screen for Mega-Cap Candidates

### Local CLI (Nasdaq Universe)

```bash
python -m src.screening --screener megacap_regime --marketcap mega --top-n 20
```

**Screening criteria (defaults as of 2026-12-26):**
- Market cap ≥ $10B
- Average daily volume ≥ 500,000
- Latest close ≥ $20
- At least 400 trading days (~1.6 years) of price history

Output: Ranked candidates by dollar volume → feeds into regime analysis.

### Robinhood MCP (Live Universe)

```python
from mcp__robinhood_trading import get_equity_quotes

# Fetch quotes for mega-cap universe
tickers = ["SPY", "QQQ", "AAPL", "MSFT", "GOOGL", "NVDA", "AMZN", "META", "TSLA", "BRK-B"]
quotes = get_equity_quotes(symbols=tickers)

# Filter by market cap (requires fundamentals lookup)
# RH doesn't have a direct market-cap filter, so use yfinance as fallback
```

**Note:** RH MCP lacks a native mega-cap screener. Use the local `megacap_regime` screener or manually curate the list based on market cap from yfinance/finviz.

---

## Step 2: Fetch Price Data

**Primary source:** Robinhood MCP (`get_equity_historicals`)  
**Fallback:** yfinance (`yf.download`)

### Robinhood Path (Preferred)

```python
from mcp__robinhood_trading import get_equity_historicals

# 5 years of daily bars for regime regression
bars = get_equity_historicals(
    symbol="NVDA",
    span="year",
    interval="1day",
    boundary="extended_hours"
)
# RH returns max 5 years — perfect for 5y regression window
```

### yfinance Fallback

```python
import yfinance as yf

# 6 years to ensure 5y window is full even with holidays
raw = yf.download("NVDA", start="2019-01-01", interval="1d", auto_adjust=True, progress=False)
```

**Decision logic:**
1. Try RH `get_equity_historicals` first (5 years available)
2. If RH returns error/empty, fall back to yfinance
3. Log which source was used

---

## Step 3: Run Regime Classification

Use the production `RegimeEngine`:

```python
from src.strategy.etf_regime.regime import RegimeEngine
import numpy as np

engine = RegimeEngine(window_years=5.0)

# Fit on trailing 5y window
dates = np.array([bar["begins_at"][:10] for bar in bars])
closes = np.array([bar["close"] for bar in bars])

engine.fit(dates, closes)

# Current regime
current_price = closes[-1]
state = engine.state(current_price)

print(f"Ticker: {ticker}")
print(f"Price: ${state.price:.2f}")
print(f"Z-score: {state.z:.2f}σ")
print(f"Regime: {state.regime.value}")
print(f"Bands:")
print(f"  -1.5σ: ${state.bands['-1.5']:.2f}")
print(f"  -2.0σ: ${state.bands['-2.0']:.2f}")
print(f"  -2.5σ: ${state.bands['-2.5']:.2f}")
```

**Output per ticker:**
- Current regime (extended / normal / tier1_dip / extreme_dislocation)
- Z-score (residual σ units)
- Band levels (+1.5σ, -1.5σ, -2.0σ, -2.5σ)
- Bear gate status (EMA30 < EMA200 OR z ≤ -1.5)

---

## Step 4: Pull Recent News

**Source:** Finnhub (RH has no news feed)

```bash
python -m src.finnhub_news.cli_news NVDA MSFT GOOGL AAPL --days 7 --market
```

**Filter for relevant keywords:**
- Ticker name / company name
- CEO/founder names (e.g., "Jensen Huang" for NVDA)
- Regulatory terms ("China", "export", "investigation", "ban")
- Competitive developments ("AMD", "competitor", "market share")
- Earnings guidance, product launches

**Output:** Categorized news summary (positive / neutral / negative) with dates.

---

## Step 5: Compare Valuations vs Peers

**Primary source:** Robinhood MCP (`get_equity_fundamentals`, `get_equity_analyst_ratings`)  
**Fallback:** yfinance (`yf.Ticker(ticker).info`)

### Peer Universe

Define peers by sector/theme:
- **Semiconductors:** NVDA, AMD, INTC, AVGO, QCOM, MU, TSM
- **Mega-cap tech:** AAPL, MSFT, GOOGL, AMZN, META
- **Custom:** User-defined peer list

### Robinhood Path (Preferred)

```python
from mcp__robinhood_trading import get_equity_fundamentals, get_equity_analyst_ratings

# Fundamentals
fundamentals = get_equity_fundamentals(symbol="NVDA")
# Extract: forward_pe, trailing_pe, revenue_growth, earnings_growth, market_cap

# Analyst ratings
ratings = get_equity_analyst_ratings(symbol="NVDA")
# Extract: target_mean, target_high, target_low
```

### yfinance Fallback

```python
stock = yf.Ticker("NVDA")
info = stock.info

forward_pe = info.get('forwardPE')
trailing_pe = info.get('trailingPE')
revenue_growth = info.get('revenueGrowth')
earnings_growth = info.get('earningsGrowth')
target_mean = info.get('targetMeanPrice')
```

**Output table:**

| Ticker | Forward P/E | Trailing P/E | Revenue Growth | Earnings Growth | Market Cap | Target Mean | Target Low |
|--------|-------------|--------------|----------------|-----------------|------------|-------------|------------|
| NVDA   | 8.52        | 15.23        | 103.2%         | 107.7%          | $3,404B    | $233        | $135       |
| AMD    | 27.33       | 102.80       | 44.7%          | 93.8%           | $796B      | $643        | $500       |

**Key metrics to highlight:**
1. **Forward P/E rank** — is the ticker cheap vs peers?
2. **P/E-to-Growth ratio** — growth-adjusted valuation
3. **Analyst target spread** — upside/downside vs current price

---

## Step 6: Generate Sleeve Proposals

**Primary source:** Robinhood MCP option chains  
**Fallback:** yfinance option chains (live only, no historical)

### ⚠️ CRITICAL: Present Trigger Table FIRST

**Always present the options trigger table and decision tree BEFORE detailed proposals.**

#### Options Trigger Table

| Strategy | Trigger Condition | Current Status | When It Fires |
|----------|-------------------|----------------|---------------|
| **Buy Shares** | Price ≤ -2.5σ band | ✅/⏸️/⏳ | [status] |
| **Buy LEAPS** | z ≤ -1.0σ + IV/RV < 1.1 + IV Rank < 40% + Re-entry | ✅/⏸️/⏳ | [status] |
| **Sell Put Credit Spread** | Price > -2.0σ band (OTM-only) | ✅/⏸️/⏳ | [status] |
| **Diagonalize LEAPS** | Price = 0σ (regression line) | ✅/⏸️/⏳ | [status] |

**Status legend:**
- ✅ **READY NOW** — conditions met, can deploy immediately
- ⏸️ **PAUSED** — rule prevents deployment (e.g., OTM-only rule)
- ⏳ **WAITING** — conditions not yet met, wait for trigger

#### Decision Tree

```
Current State: [Price], Regime = [Regime] (z = [z-score])
│
├─ Can I buy shares now?
│  └─ [YES/NO] ([reason])
│
├─ Can I buy LEAPS now?
│  └─ [YES/NO] ([reason])
│     └─ IV/RV = [value] (need < 1.1)
│     └─ IV Rank = [value] (need < 40%)
│     └─ Re-entry confirmed? [YES/NO]
│
│  (Work the universe in Mover-Rank order — biggest combined movers first)
│
├─ Can I sell put credit spread now?
│  └─ [YES/NO] ([reason])
│     └─ Wait for: [condition]
│
└─ Can I diagonalize now?
   └─ [YES/NO] ([reason])
      └─ Wait for: [condition]
```

### Robinhood Path (Preferred)

```python
from mcp__robinhood_trading import (
    get_option_chains,
    get_option_instruments,
    get_option_quotes
)

# Get option chain
chain = get_option_chains(symbol="NVDA")

# Find instruments matching regime band strikes
instruments = get_option_instruments(
    chain_symbol="NVDA",
    expiration_dates=["2027-01-15"],  # DTE-targeted (30-45 DTE for PCS)
    type="put",
    strike_price=143.50  # -2.5σ band
)

# Get live quotes
quotes = get_option_quotes(option_ids=instruments.ids)
# Extract: mark, bid, ask, iv, delta, pop, oi
```

### yfinance Fallback

```python
tkr = yf.Ticker("NVDA")
opt = tkr.option_chain("2027-01-15")
puts = opt.puts

# Filter by strike proximity to band
target_strike = 143.50
nearby = puts[abs(puts['strike'] - target_strike) < 5]
```

### Sleeve Types by Regime

| Regime | Sleeve | Strike Selection | DTE | Trigger Condition | Notes |
|--------|--------|------------------|-----|-------------------|-------|
| Normal | Put credit spread | -1.5σ / -2.0σ | 30-45 | Price > -1.5σ (OTM) | 50% TP, 21-DTE roll |
| Tier 1 Dip | Put credit spread | -2.0σ / -2.5σ | 30-45 | Price > -2.0σ (OTM) | Deploy 30% on IBS < 0.20 |
| Extreme Dislocation | Put credit spread | -2.0σ / -2.5σ | 30-45 | **PAUSED** (OTM-only) | Wait for price > -2.0σ |
| Extreme Dislocation | **Enhanced LEAPS** | 0.80Δ | 2+ years | z ≤ -1.0σ + IV filters + re-entry | ATR sizing (2% risk) |
| Any | Dip-cash staging | -2.0σ, -2.5σ | N/A | Price touches band | Stage 30/70 deployment |

**Key Rules:**
- **OTM-only rule:** Put credit spreads pause when the short strike band is at/below spot
- **LEAPS trigger:** z ≤ -1.0σ AND IV/RV < 1.1 AND IV Rank < 40% AND re-entry confirmed (work the universe in Mover-Rank order — biggest movers first)
- **Diagonalize trigger:** Only when price reaches 0σ (regression line) AND you own LEAPS
- **ATR sizing:** 2% risk per trade, stop = 2×ATR, cap at 20% of portfolio

### Output Per Proposal (After Trigger Table)

Once the trigger table and decision tree are presented, then provide detailed proposals:

- **Structure:** (e.g., "NVDA Jan 2027 143P/138P put credit spread")
- **Trigger status:** ✅/⏸️/⏳ with reason
- **Net credit:** (from RH quotes, never synthetic)
- **Max loss:** (width - credit)
- **POP:** (chance of profit)
- **Breakeven:**
- **Real IV / Delta / OI:** from RH
- **ATR and position size:** (for LEAPS)

---

## Step 7: Present Risk-Reward Summary

### ⚠️ CRITICAL: Presentation Order

**Always present in this order:**

1. **Options Trigger Table** — what can/cannot be deployed NOW
2. **Decision Tree** — logic traceability for each decision
3. **Current Regime States** — regime classification across universe
4. **Valuation Comparison** — peer context
5. **Recent News Summary** — catalysts and risks
6. **Detailed Sleeve Proposals** — only for ✅ READY strategies
7. **Risk-Reward Assessment** — recommendations
8. **Action Items** — next steps

### Template Output

```markdown
# ETF-Regime Multi-Ticker Analysis — [Date]

## 🎯 Options Trigger Table

| Strategy | Trigger Condition | Current Status | When It Fires |
|----------|-------------------|----------------|---------------|
| **Buy Shares** | Price ≤ -2.5σ | ✅ READY NOW | Immediately |
| **Buy LEAPS** | z ≤ -1.0σ + IV filters | ✅ READY NOW | Immediately |
| **Sell Put Spread** | Price > -2.0σ (OTM) | ⏸️ PAUSED | Wait for price > $169 |
| **Diagonalize** | Price = 0σ | ⏳ WAITING | Wait for price = $326 |

**Status:** ✅ = deploy now | ⏸️ = paused (rule) | ⏳ = waiting (condition)

## 🌳 Decision Tree

```
Current State: NVDA $141.83, Regime = Extreme Dislocation (z = -2.54)
│
├─ Can I buy shares now?
│  └─ YES ✅ (price < -2.5σ band at $143.50)
│
├─ Can I buy LEAPS now?
│  └─ YES ✅ (mover-rank #11 of 33 — mid-pack dislocation)
│     └─ IV/RV = 0.95 (need < 1.1) ✅
│     └─ IV Rank = 32% (need < 40%) ✅
│     └─ Re-entry confirmed? YES ✅ (closed above -1σ on 2026-12-20)
│
├─ Can I sell put credit spread now?
│  └─ NO ⏸️ (price < -2.0σ band at $169.16, need OTM)
│     └─ Wait for: Price > $169.16
│
└─ Can I diagonalize now?
   └─ NO ⏳ (need price = $326.67 at 0σ)
      └─ Wait for: Price = $326.67
```

## 📊 Current Regime States

| Ticker | Regime | Z-Score | Price | -1.5σ | -2.0σ | -2.5σ | Bear? |
|--------|--------|---------|-------|-------|-------|-------|-------|
| NVDA   | Extreme Dislocation | -2.54 | $141.83 | $199 | $169 | $143 | YES |
| MSFT   | Normal | -0.96 | $466.63 | $435 | $408 | $383 | YES |
| AAPL   | Tier 1 Dip | -1.72 | $228.40 | $245 | $218 | $201 | YES |
| SPY    | Normal | -0.45 | $718.20 | $705 | $688 | $671 | NO |

## 💰 Valuation Comparison

| Ticker | Forward P/E | Rank | P/E-to-Growth | vs Peer Median |
|--------|-------------|------|---------------|----------------|
| NVDA   | 8.52        | 2/7  | 0.08          | -68%           |
| AMD    | 27.33       | 5/7  | 0.61          | +14%           |
| ...    | ...         | ...  | ...           | ...            |

## 📰 Recent News Summary

**NVDA (Last 7 Days):**
- ✅ Positive: "Futures rise as Nvidia and Alphabet fuel Tech rally" (2026-12-21)
- ⚠️ Neutral: "Robotics Stocks' Narrow Rebound Faces NVDA Earnings Test" (2026-12-21)
- ❌ Negative: [None found]

**Key Risks:**
- China export controls (priced in?)
- Jensen Huang investigation (no breaking news)
- AI capex deceleration (watch hyperscaler guidance)

## 📋 Detailed Sleeve Proposals (✅ READY Strategies Only)

### NVDA — Extreme Dislocation

**✅ Proposal 1: Buy Shares (Stage 2b)**
- Size: $5,250 (37 shares @ $141.83)
- Trigger: Price < -2.5σ band ✅
- Exit: Recovery to $326.67 (0σ) or stop-loss

**✅ Proposal 2: Deep-ITM LEAPS (Jan 2029 120C, 0.80Δ)**
- Cost: $45.20 (from RH live chain)
- Delta: 0.81
- IV: 42%, IV/RV = 0.95 ✅
- IV Rank: 32% ✅
- Re-entry: Confirmed 2026-12-20 ✅
- ATR sizing: 2% risk = $2,000, stop = 2×ATR ($12.50)
- Contracts: 4 (capped at 20% of portfolio)
- OI: 1,234

**⏸️ Proposal 3: Put Credit Spread (PAUSED)**
- Status: Paused — OTM-only rule
- Reason: Price ($141.83) < -2.0σ band ($169.16)
- Wait for: Price > $169.16
- Then: Sell Jan 2027 169P/143P for premium

### MSFT — Approaching Bear

**⏳ Proposal: Set Alert**
- Monitor -1.5σ band at $435.41
- Current price: $466.63 (only $31 above)
- Trigger: Price ≤ $435.41
- Action: Prepare dip-cash deployment plan

## 🎯 Risk-Reward Assessment

**NVDA:** HIGH-CONVICTION DIP-BUYING OPPORTUNITY
- ✅ Extreme dislocation (z = -2.54)
- ✅ Cheap valuation (8.5x forward P/E)
- ✅ Analyst low target only 5% below current
- ✅ IV/RV = 0.95 (options cheap)
- ✅ IV Rank = 32% (historically cheap)
- ❌ China risks (priced in?)
- **Recommendation:** Deploy shares + LEAPS now, wait for spread trigger

**MSFT:** MONITOR CLOSELY
- ⚠️ Approaching bear territory (z = -0.96)
- ⚠️ Bear gate active (EMA cross)
- **Recommendation:** Set alert at $435, prepare deployment plan

## ✅ Action Items

1. [ ] **Deploy NOW:** Buy NVDA shares (Stage 2b) — $5,250
2. [ ] **Deploy NOW:** Buy NVDA LEAPS (Jan 2029 120C) — 4 contracts @ $45.20
3. [ ] **Set alert:** NVDA price > $169.16 (put spread trigger)
4. [ ] **Set alert:** MSFT price ≤ $435.41 (bear territory)
5. [ ] **Monitor:** China/export control news daily
6. [ ] **Monitor:** NVDA earnings, hyperscaler capex guidance
```

---

## Data Source Decision Tree

```
Need price data?
├─ Try RH get_equity_historicals
│  ├─ Success → Use RH data (5 years available)
│  └─ Error/Empty → Fall back to yfinance
│
Need fundamentals?
├─ Try RH get_equity_fundamentals / get_equity_analyst_ratings
│  ├─ Success → Use RH data
│  └─ Error/Empty → Fall back to yfinance
│
Need option chains?
├─ Try RH get_option_chains / get_option_instruments / get_option_quotes
│  ├─ Success → Use RH live quotes (NEVER synthetic)
│  └─ Error/Empty → Fall back to yfinance (live only)
│
Need news?
└─ Use Finnhub (RH has no news feed)
```

---

## Position Sizing (ATR Method)

```python
# Risk 2% of equity per trade
risk_amount = equity * 0.02

# 2N ATR stop distance
stop_distance = atr * 2.0

# Calculate contracts
contracts = int(risk_amount / (stop_distance * contract_multiplier))

# Cap at 20% of equity
max_contracts = int((equity * 0.20) / (premium * contract_multiplier))
contracts = min(contracts, max_contracts)
```

**Why ATR sizing:**
- Volatility-adaptive (smaller positions in high vol)
- Consistent 2% risk per trade
- 20% cap prevents over-concentration

---

## Risk Management

### Stop Losses

- **LEAPS:** -45% hard stop (`leaps_stop_pct = 0.45`)
- **PCS:** Capped at width - credit (max loss)
- **Core:** No stop loss (hold through all regimes)

### Time Stops

- **LEAPS:** 180 DTE time stop (`leaps_time_stop_dte = 180`)
- **PCS:** 21 DTE roll (`roll_dte = 21`)

### Cooldown

- **10 bars** between entries (prevents overtrading)
- Applies to core dip-buying and LEAPS entries

---

## Integration with Existing Tools

### stock-screen skill
- Use `megacap_regime` screener to identify candidates
- Feed screened universe into this workflow

### value-invest skill
- Cross-reference regime state with value-invest 4-gate checklist
- Use this workflow for regime timing on value-invest candidates

### osc-breakout skill
- Oscillator signals can inform re-entry timing for LEAPS
- Displacement oscillator breaks often precede regime shifts

---

## Robinhood MCP Integration

### Accounts

- **MCP (•••894)** — the only account tradable by the agent
  - Option level 2: long options, covered calls, cash-secured puts
  - Currently $0, no positions — dry-run/advisory only until funded
  - `human_must_approve_trades=true` — every order waits for in-app approval

- **Default margin (•••813)** — read-only for the agent

### Tool Map (Daily Workflow)

| Step | Tools | Notes |
|------|-------|-------|
| Validate a proposal vs the real chain | `get_option_chains` → `get_option_instruments` → `get_option_quotes` | Real IV/delta/greeks/bid-ask/OI for **both** spread legs |
| Live spot / prior close | `get_equity_quotes` | Cross-check the CLI spot |
| Position / order tracking | `get_option_positions`, `get_equity_positions`, `get_option_orders` | `account_number` required |
| Sizing checks | `get_portfolio` | buying_power is authoritative |
| Execution — **only with explicit human go-ahead** | `review_option_order` → `place_option_order` → `get_trade_approvals` | Level 2 = single-leg only |

---

## Output Files

Save all outputs to `data/multi_ticker_exploration/`:

```
data/multi_ticker_exploration/
├── {ticker}_daily_indicators.csv       # OHLC + EMA + IBS per ticker
├── {ticker}_regime_state.json          # Regime classification per ticker
├── peer_valuation_{ticker}.csv         # Valuation comparison
├── news_summary_{ticker}.md            # News digest
├── sleeve_proposals_{ticker}.md        # Trade proposals
├── multi_ticker_summary.csv            # Cross-ticker summary table
└── regime_report_{date}.md             # Full analysis report
```

---

## Production Configs

Pre-configured ticker settings (see `ETF_REGIME_PRODUCTION_README.md`):

| Ticker | VRP | LEAPS | IV/RV Max | IV Rank Max | Notes |
|--------|-----|-------|-----------|-------------|-------|
| SPY    | 3%  | ✅    | 1.1       | 40%         | Low volatility, conservative |
| AAPL   | 3%  | ✅    | 1.1       | 40%         | Medium volatility, proven |
| MSFT   | 3%  | ✅    | 1.1       | 40%         | Consistent performer |
| GOOGL  | 3%  | ✅    | 1.1       | 40%         | Good risk-adjusted |
| NVDA   | 3%  | ✅    | 1.2       | 50%         | High volatility, more permissive |
| TSLA   | 3%  | ❌    | N/A       | N/A         | **Disabled** — extreme vol |

---

## Rules (Inherited + Production)

1. **No trade executes without explicit human approval** (AGENTS.md)
2. **Always present real chain numbers** from RH, never synthetic BS pricing
3. **Regime z uses residual σ only** — IV/RV never touch classification
4. **Advisory only** — Pi proposes, human approves
5. **Log decisions** — save run reports to `state.json` and watchlist files
6. **LEAPS filters are mandatory** — IV/RV, IV Rank, re-entry must all pass; work the universe in **Mover-Rank order** (biggest movers first)
7. **ATR sizing is mandatory** — 2% risk, 20% cap
8. **Cooldown enforced** — 10 bars between entries

---

## Version History

### v1.3 (2026-12-26)
- ✅ **Replaced Spike Filter gate with Mover-Rank ordering** — instead of excluding biggest movers, the universe is now sorted by combined move size (Day / 3M / 52W) and analysis starts with the biggest movers (most dislocated names first)
- ✅ `src/filters/spike_filter/spike_filter.py` now exposes `rank_movers()` → `MoverRank` list sorted by `start_rank`

### v1.2 (2026-12-26)
- ✅ **Lowered megacap_regime screening thresholds** — market cap ≥ $10B (was $200B), volume ≥ 500K (was 2M), history ≥ 400 days (was 500)
- ✅ Widened the candidate universe for regime analysis

### v1.1 (2026-12-26)
- ✅ **Added Spike Filter** — cuts universe by excluding biggest movers (Day, 3M, 52W) *(superseded by Mover-Rank in v1.3)*

### v1.0 (2026-12-25)
- ✅ Unified single + multi-ticker workflow into one skill
- ✅ Integrated production LEAPS logic (IV/RV, IV Rank, re-entry, ATR sizing)
- ✅ Added `megacap_regime` screener for candidate selection
- ✅ Ticker-specific configs (SPY, AAPL, MSFT, GOOGL, NVDA, TSLA)
- ✅ RH MCP as primary data source with yfinance fallback
- ✅ Presentation order: trigger table → decision tree → details

### v0.9 (2026-12-24)
- Added multi-ticker workflow
- RH primary, yfinance fallback
- Peer valuation comparison

### v0.8 (2026-12-23)
- Initial single-ticker regime program

---

## Troubleshooting

### RH Returns Empty Data
- Check if ticker is supported on RH
- Verify market hours (some data unavailable after-hours)
- Fall back to yfinance and log the source used

### Option Chain Not Found
- Check if ticker has listed options
- Verify expiration dates are valid
- For illiquid names, propose nearest listed strike instead of exact band

### LEAPS Filters Too Restrictive
- Check IV/RV ratio and IV Rank for the ticker
- Adjust `leaps_iv_rv_max` or `leaps_iv_rank_max` if needed
- NVDA already has more permissive settings (1.2 / 50%)

### No LEAPS Trades
- Verify re-entry confirmation (price closed above -1σ)
- Check **Mover-Rank** — is the ticker a huge mover? If so, extra scrutiny on re-entry (falling knife risk)
- Check if cooldown period has passed (10 bars)
- Review ATR calculation (ensure ATR > 0)

---

**End of Skill**