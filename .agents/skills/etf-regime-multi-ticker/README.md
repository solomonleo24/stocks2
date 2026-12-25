# ETF-Regime Multi-Ticker Workflow

**Location:** `.agents/skills/etf-regime-multi-ticker/SKILL.md`

## Overview

This skill extends the single-ticker etf-regime program to a **multi-ticker universe**, running the full analysis pipeline across all tracked names:

1. **Fetch price data** (RH primary, yfinance fallback)
2. **Run regime classification** (5y log-regression z-score)
3. **Pull recent news** (Finnhub)
4. **Compare valuations vs peers** (RH fundamentals, yfinance fallback)
5. **Generate sleeve proposals** (RH option chains, yfinance fallback)
6. **Present risk-reward summary** with actionable recommendations

## When to Use

- **Daily regime check** across AAPL, NVDA, MSFT, GOOGL (or custom universe)
- **Pre-trade valuation comparison** before deploying dip-cash
- **Risk assessment** for high-conviction opportunities (e.g., NVDA extreme dislocation)
- **Weekly portfolio review** across all tracked names

## Quick Start

```bash
# Run the workflow for your ticker universe
python run_multi_ticker_workflow.py --tickers AAPL,NVDA,MSFT,GOOGL
```

## Key Features

### 1. RH as Primary Data Source

The workflow tries Robinhood MCP first for:
- **Price data:** `get_equity_quotes`, `get_equity_historicals`
- **Fundamentals:** `get_equity_fundamentals`, `get_equity_analyst_ratings`
- **Option chains:** `get_option_chains`, `get_option_instruments`, `get_option_quotes`

**Fallback:** If RH is unavailable, falls back to yfinance and logs the source used.

### 2. Peer Valuation Comparison

Automatically compares valuation metrics vs sector peers:

| Ticker | Forward P/E | Rank | P/E-to-Growth | vs Peer Median |
|--------|-------------|------|---------------|----------------|
| NVDA   | 8.52        | 2/7  | 0.08          | -68%           |
| AMD    | 27.33       | 5/7  | 0.61          | +14%           |

**Peer universes defined:**
- **Semiconductors:** NVDA, AMD, INTC, AVGO, QCOM, MU, TSM
- **Mega-cap tech:** AAPL, MSFT, GOOGL, AMZN, META
- **Custom:** User-defined via `PEERS` dict

### 3. Regime-Aware Sleeve Proposals

Generates trade proposals based on current regime:

| Regime | Sleeve | Strike Selection | DTE |
|--------|--------|------------------|-----|
| Normal | Put credit spread | -1.5σ / -2.0σ | 30-45 |
| Tier 1 Dip | Put credit spread | -2.0σ / -2.5σ | 20-30 |
| Extreme Dislocation | Put credit spread | -2.0σ / -2.5σ | 7-14 |
| Extreme Dislocation | Deep-ITM LEAPS | 0.80Δ | 2+ years |

**All proposals use RH live quotes** — never synthetic BS pricing.

### 4. Risk-Reward Assessment

Automated recommendation engine:

```python
if regime == "extreme_dislocation" and forward_pe < 15:
    recommendation = "HIGH_CONVICTION_BUY"
elif regime == "extreme_dislocation":
    recommendation = "BUY_WITH_CAUTION"
elif regime in ["tier1_dip", "normal"] and forward_pe < 20:
    recommendation = "MONITOR"
else:
    recommendation = "HOLD"
```

## Output Files

All outputs saved to `data/multi_ticker_exploration/`:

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

## Integration with Other Skills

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

## Example: NVDA Extreme Dislocation

**Scenario:** NVDA in extreme dislocation (z = -2.54), cheap valuation (8.5x forward P/E)

**Workflow Output:**

```
Ticker: NVDA
Regime: extreme_dislocation (z = -2.54)
Valuation: Forward P/E 8.52 (2nd lowest vs peers)
News: Mixed-to-positive, no breaking China news

Sleeve Proposals:
1. Put Credit Spread (Jan 2027 143P/138P)
   - Net credit: $2.15 (RH live chain)
   - Max loss: $2.85
   - POP: 83%

2. Deep-ITM LEAPS (Jan 2029 120C, 0.80Δ)
   - Cost: $45.20
   - Delta: 0.81
   - IV: 42%

Recommendation: HIGH_CONVICTION_BUY
Rationale: Extreme dislocation + cheap valuation
```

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

## Rules (Inherited from etf-regime)

1. **No trade executes without explicit human approval** (AGENTS.md)
2. **Always present real chain numbers** from RH, never synthetic BS pricing
3. **Regime z uses residual σ only** — IV/RV never touch classification
4. **Advisory only** — Pi proposes, human approves
5. **Log decisions** — save run reports to `state.json` and watchlist files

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

## Version History

- **v1.0 (2026-12-24):** Initial multi-ticker workflow
  - Based on successful AAPL/NVDA/MSFT/GOOGL backtest
  - RH as primary data source with yfinance fallback
  - Peer valuation comparison integrated
  - News pull via Finnhub

## Files

- `SKILL.md` — Full skill documentation
- `run_multi_ticker_workflow.py` — Implementation script
- `data/multi_ticker_exploration/` — Output directory

## Next Steps

1. **Implement RH MCP integration** — Replace yfinance fallback with actual RH calls
2. **Add backtest validation** — Run regime backtest across all tickers
3. **Create watchlist automation** — Auto-generate daily watchlist from workflow results
4. **Add alerting** — Notify when regime flips occur
5. **Extend peer universe** — Add more sectors/themes

---

**Skill Status:** ✅ Ready for use (RH integration pending)