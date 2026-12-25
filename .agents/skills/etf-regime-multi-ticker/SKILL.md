---
name: etf-regime-multi-ticker
description: Multi-ticker regime analysis workflow — classify regimes, pull news, compare valuations, and propose sleeves for multiple stocks (AAPL, NVDA, MSFT, GOOGL, etc.) using RH as primary data source with yfinance fallback. Use for batch regime reads across the universe, peer valuation comparisons, or risk-adjusted trade proposals.
---

# ETF-Regime Multi-Ticker Workflow

**Thesis:** Extend the single-ticker etf-regime program to a multi-ticker universe, running the full analysis pipeline (regime classification → news pull → valuation comparison → sleeve proposals) across all tracked names. Use RH MCP as the primary data source; fall back to yfinance only when RH is unavailable.

**Base skill:** `.agents/skills/etf-regime/SKILL.md` — this workflow extends that foundation.

**When to use:**
- Daily regime check across AAPL, NVDA, MSFT, GOOGL (or any custom universe)
- Pre-trade valuation comparison before deploying dip-cash
- Risk assessment for high-conviction opportunities (e.g., NVDA extreme dislocation)
- Weekly portfolio review across all tracked names

---

## Workflow Overview

```
1. Fetch price data (RH → yfinance fallback)
2. Run regime classification (5y log-regression z-score)
3. Pull recent news (Finnhub)
4. Compare valuations vs peers (RH fundamentals → yfinance fallback)
5. Generate sleeve proposals (RH option chains → yfinance fallback)
6. Present risk-reward summary with actionable recommendations
```

---

## Step 1: Fetch Price Data

**Primary source:** Robinhood MCP (`get_equity_quotes`, `get_equity_historicals`)  
**Fallback:** yfinance (`yf.download`)

### Robinhood Path (Preferred)

```python
from mcp__robinhood_trading import get_equity_quotes, get_equity_historicals

# Live quote
quotes = get_equity_quotes(symbols=["AAPL", "NVDA", "MSFT", "GOOGL"])

# Historical bars (5 years for regime regression)
bars = get_equity_historicals(
    symbol="NVDA",
    span="year",
    interval="1day",
    boundary="extended_hours"
)
```

### yfinance Fallback (If RH Unavailable)

```python
import yfinance as yf

raw = yf.download("NVDA", start="2016-01-01", interval="1d", auto_adjust=True, progress=False)
```

**Decision logic:**
1. Try RH `get_equity_quotes` first
2. If RH returns error or empty data, fall back to yfinance
3. Log which source was used in the output

---

## Step 2: Run Regime Classification

Use the production `RegimeEngine` (same as single-ticker workflow):

```python
from src.strategy.etf_regime.regime import RegimeEngine

engine = RegimeEngine(window_years=5.0)  # +1.5 / -1.0 / -2.0 thresholds

# Fit on trailing 5y window (no look-ahead)
for i in range(29, len(data)):
    engine.fit(dates[:i+1], closes[:i+1])
    z = engine.z(closes[i])
    regime = engine.classify(z)
    band_m2 = engine.band_level(-2.0)
```

**Output per ticker:**
- Current regime (extended / normal / tier1_dip / extreme_dislocation)
- Z-score (residual σ units)
- Band levels (+1.5σ, -1.5σ, -2.0σ, -2.5σ)
- Bear gate status (EMA30 < EMA200 OR z ≤ -1.5)

---

## Step 3: Pull Recent News

**Source:** Finnhub (RH has no news feed)

```bash
python -m src.finnhub_news.cli_news NVDA --days 7
python -m src.finnhub_news.cli_news NVDA --days 60  # For deeper context
```

**Filter for relevant keywords:**
- Ticker name
- CEO/founder names (e.g., "Jensen Huang" for NVDA)
- Regulatory terms ("China", "export", "investigation", "ban")
- Competitive developments ("AMD", "competitor", "market share")

**Output:** Categorized news summary (positive / neutral / negative) with dates.

---

## Step 4: Compare Valuations vs Peers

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
| ...    | ...         | ...          | ...            | ...             | ...        | ...         | ...        |

**Key metrics to highlight:**
1. **Forward P/E rank** — is the ticker cheap vs peers?
2. **P/E-to-Growth ratio** — growth-adjusted valuation
3. **Analyst target spread** — upside/downside vs current price

---

## Step 5: Generate Sleeve Proposals

**Primary source:** Robinhood MCP option chains  
**Fallback:** yfinance option chains (live only, no historical)

### ⚠️ CRITICAL: Present Trigger Table FIRST

**Always present the options trigger table and decision tree BEFORE detailed proposals.** This ensures clarity and traceability on what can/cannot be deployed right now.

#### Options Trigger Table (Present First)

| Strategy | Trigger Condition | Current Status | When It Fires |
|----------|-------------------|----------------|---------------|
| **Buy Shares** | Price ≤ -2.5σ band | ✅/⏸️/⏳ | [status] |
| **Buy LEAPS** | Regime = Extreme Dislocation | ✅/⏸️/⏳ | [status] |
| **Sell Put Credit Spread** | Price > -2.0σ band (OTM-only) | ✅/⏸️/⏳ | [status] |
| **Diagonalize LEAPS** | Price = 0σ (regression line) | ✅/⏸️/⏳ | [status] |

**Status legend:**
- ✅ **READY NOW** — conditions met, can deploy immediately
- ⏸️ **PAUSED** — rule prevents deployment (e.g., OTM-only rule)
- ⏳ **WAITING** — conditions not yet met, wait for trigger

#### Decision Tree (Present Second)

```
Current State: [Price], Regime = [Regime] (z = [z-score])
│
├─ Can I buy shares now?
│  └─ [YES/NO] ([reason])
│
├─ Can I buy LEAPS now?
│  └─ [YES/NO] ([reason])
│
├─ Can I sell put credit spread now?
│  └─ [YES/NO] ([reason])
│     └─ Wait for: [condition]
│
└─ Can I diagonalize now?
   └─ [YES/NO] ([reason])
      └─ Wait for: [condition]
```

**Example (NVDA 2026-12-24):**
```
Current State: Price = $141.83, Regime = Extreme Dislocation (z = -2.54)
│
├─ Can I buy shares now?
│  └─ YES ✅ (price < -2.5σ band at $143.50)
│
├─ Can I buy LEAPS now?
│  └─ YES ✅ (regime = extreme dislocation)
│
├─ Can I sell put credit spread now?
│  └─ NO ⏸️ (price < -2.0σ band at $169.16, need OTM)
│     └─ Wait for: Price > $169.16
│
└─ Can I diagonalize now?
   └─ NO ⏳ (need price = $326.67 at 0σ)
      └─ Wait for: Price = $326.67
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
    expiration_dates=["2027-01-15"],  # DTE-targeted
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
| Tier 1 Dip | Put credit spread | -2.0σ / -2.5σ | 20-30 | Price > -2.0σ (OTM) | Deploy 30% on IBS < 0.20 |
| Extreme Dislocation | Put credit spread | -2.0σ / -2.5σ | 7-14 | Price > -2.0σ (OTM-only) | **PAUSE if band ≤ spot** |
| Extreme Dislocation | Deep-ITM LEAPS | 0.80Δ | 2+ years | Regime = Extreme | Diagonalize @ 0σ |

**Key Rules:**
- **OTM-only rule:** Put credit spreads pause when the short strike band is at/below spot
- **Diagonalize trigger:** Only when price reaches 0σ (regression line) AND you own LEAPS
- **LEAPS trigger:** Available whenever regime = extreme dislocation (no OTM requirement)

### Output Per Proposal (After Trigger Table)

Once the trigger table and decision tree are presented, then provide detailed proposals:

- **Structure:** (e.g., "NVDA Jan 2027 143P/138P put credit spread")
- **Trigger status:** ✅/⏸️/⏳ with reason
- **Net credit:** (from RH quotes, never synthetic)
- **Max loss:** (width - credit)
- **POP:** (chance of profit)
- **Breakeven:**
- **Real IV / Delta / OI:** from RH

---

## Step 6: Present Risk-Reward Summary

### ⚠️ CRITICAL: Presentation Order

**Always present in this order:**

1. **Options Trigger Table** (from Step 5) — what can/cannot be deployed NOW
2. **Decision Tree** (from Step 5) — logic traceability for each decision
3. **Current Regime States** — regime classification across universe
4. **Valuation Comparison** — peer context
5. **Recent News Summary** — catalysts and risks
6. **Detailed Sleeve Proposals** — only for ✅ READY strategies
7. **Risk-Reward Assessment** — recommendations
8. **Action Items** — next steps

**Rationale:** The trigger table and decision tree come FIRST so the human immediately sees:
- What they can deploy right now (✅)
- What is paused and why (⏸️)
- What to wait for (⏳)
- The logic behind each decision (traceability)

This prevents confusion and ensures clarity before diving into detailed proposals.

### Template Output

```markdown
# Multi-Ticker Regime Analysis — [Date]

## 🎯 Options Trigger Table

| Strategy | Trigger Condition | Current Status | When It Fires |
|----------|-------------------|----------------|---------------|
| **Buy Shares** | Price ≤ -2.5σ | ✅ READY NOW | Immediately |
| **Buy LEAPS** | Regime = Extreme | ✅ READY NOW | Immediately |
| **Sell Put Spread** | Price > -2.0σ (OTM) | ⏸️ PAUSED | Wait for price > $169 |
| **Diagonalize** | Price = 0σ | ⏳ WAITING | Wait for price = $326 |

**Status:** ✅ = deploy now | ⏸️ = paused (rule) | ⏳ = waiting (condition)

## 🌳 Decision Tree

```
Current State: [Price], Regime = [Regime] (z = [z-score])
│
├─ Can I buy shares now?
│  └─ [YES/NO] ([reason])
│
├─ Can I buy LEAPS now?
│  └─ [YES/NO] ([reason])
│
├─ Can I sell put credit spread now?
│  └─ [YES/NO] ([reason])
│     └─ Wait for: [condition]
│
└─ Can I diagonalize now?
   └─ [YES/NO] ([reason])
      └─ Wait for: [condition]
```

## 📊 Current Regime States

| Ticker | Regime | Z-Score | Price | -1.5σ | -2.0σ | -2.5σ | Bear? |
|--------|--------|---------|-------|-------|-------|-------|-------|
| NVDA   | Extreme Dislocation | -2.54 | $141.83 | $199 | $169 | $143 | YES |
| MSFT   | Normal | -0.96 | $466.63 | $435 | $408 | $383 | YES |
| ...    | ...    | ...     | ...   | ...   | ...   | ...   | ...   |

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
- IV: 42%
- OI: 1,234
- Trigger: Regime = Extreme Dislocation ✅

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
- ❌ China risks (priced in?)
- **Recommendation:** Deploy shares + LEAPS now, wait for spread trigger

**MSFT:** MONITOR CLOSELY
- ⚠️ Approaching bear territory (z = -0.96)
- ⚠️ Bear gate active (EMA cross)
- **Recommendation:** Set alert at $435, prepare deployment plan

## ✅ Action Items

1. [ ] **Deploy NOW:** Buy NVDA shares (Stage 2b) — $5,250
2. [ ] **Deploy NOW:** Buy NVDA LEAPS (Jan 2029 120C) — ~$4,520
3. [ ] **Set alert:** NVDA price > $169.16 (put spread trigger)
4. [ ] **Set alert:** MSFT price ≤ $435.41 (bear territory)
5. [ ] **Monitor:** China/export control news daily
6. [ ] **Monitor:** NVDA earnings, hyperscaler capex guidance
```

**Key Presentation Rules:**

1. **Trigger table FIRST** — immediate clarity on what's deployable
2. **Decision tree SECOND** — logic traceability
3. **Only show ✅ proposals in detail** — don't clutter with paused/waiting
4. **Clearly mark ⏸️/⏳ strategies** — with reason and trigger condition
5. **Action items at the end** — clear next steps

---

## Data Source Decision Tree

```
Need price data?
├─ Try RH get_equity_quotes / get_equity_historicals
│  ├─ Success → Use RH data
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

## Example: Full Multi-Ticker Run

```python
#!/usr/bin/env python3
"""Multi-ticker regime analysis with RH primary data source."""

from src.strategy.etf_regime.regime import RegimeEngine
import pandas as pd
import numpy as np

TICKERS = ["AAPL", "NVDA", "MSFT", "GOOGL"]
PEERS = {
    "NVDA": ["AMD", "INTC", "AVGO", "QCOM", "MU", "TSM"],
    "AAPL": ["MSFT", "GOOGL", "META", "AMZN"],
    "MSFT": ["AAPL", "GOOGL", "CRM", "ORCL"],
    "GOOGL": ["MSFT", "META", "AAPL", "AMZN"]
}

results = []

for ticker in TICKERS:
    # Step 1: Fetch data (RH → yfinance fallback)
    data = fetch_price_data(ticker, source_priority=["rh", "yfinance"])
    
    # Step 2: Regime classification
    engine = RegimeEngine(window_years=5.0)
    regime_state = run_regime_engine(data, engine)
    
    # Step 3: News pull
    news = pull_news(ticker, days=7)
    
    # Step 4: Valuation comparison
    peers = PEERS.get(ticker, [])
    valuations = compare_valuations(ticker, peers)
    
    # Step 5: Sleeve proposals
    proposals = generate_sleeve_proposals(ticker, regime_state)
    
    # Step 6: Risk-reward summary
    summary = assess_risk_reward(regime_state, valuations, news)
    
    results.append({
        "ticker": ticker,
        "regime": regime_state,
        "valuations": valuations,
        "news": news,
        "proposals": proposals,
        "summary": summary
    })

# Present results
print(format_multi_ticker_report(results))
```

---

## Integration with Existing Skills

### etf-regime (Base Skill)
- This workflow extends the single-ticker regime program
- Uses the same `RegimeEngine`, regime table, and sleeve rules
- Adds multi-ticker orchestration and peer comparison

### stock-screen
- Use stock-screen to identify candidate tickers
- Feed screened universe into this workflow for regime classification

### value-invest
- Use this workflow for regime timing on value-invest candidates
- Cross-reference regime state with value-invest 4-gate checklist

---

## Rules (Inherited from etf-regime)

1. **No trade executes without explicit human approval** (AGENTS.md)
2. **Always present real chain numbers** from RH, never synthetic BS pricing
3. **Regime z uses residual σ only** — IV/RV never touch classification
4. **Advisory only** — Pi proposes, human approves
5. **Log decisions** — save run reports to `state.json` and watchlist files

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

## Troubleshooting

### RH Returns Empty Data
- Check if ticker is supported on RH
- Verify market hours (some data unavailable after-hours)
- Fall back to yfinance and log the source used

### Option Chain Not Found
- Check if ticker has listed options
- Verify expiration dates are valid
- For illiquid names, propose nearest listed strike instead of exact band

### News Feed Returns Nothing
- Finnhub free tier has rate limits
- Try broader date range (--days 30 instead of --days 7)
- Check API key is set in `.env`

---

## Version History

- **v1.0 (2026-12-24):** Initial multi-ticker workflow
  - Based on successful AAPL/NVDA/MSFT/GOOGL backtest
  - RH as primary data source with yfinance fallback
  - Peer valuation comparison integrated
  - News pull via Finnhub

---

**End of Skill**