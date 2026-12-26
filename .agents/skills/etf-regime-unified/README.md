# ETF-Regime Unified Workflow

**Status:** ✅ Production Ready (v1.0, 2026-12-25)  
**Consolidates:** `etf-regime` + `etf-regime-multi-ticker` skills

## What Changed

The original `etf-regime` and `etf-regime-multi-ticker` skills have been **merged into one unified workflow** that:

1. **Screens for mega-cap candidates** using the new `megacap_regime` screener
2. **Classifies regimes** using 5y log-regression z-score (residual σ only)
3. **Pulls news** from Finnhub (RH has no news feed)
4. **Compares valuations** vs peers (RH → yfinance fallback)
5. **Generates sleeve proposals** with production-ready LEAPS logic:
   - IV/RV < 1.1 (options cheap)
   - IV Rank < 40% (historically cheap)
   - Re-entry confirmation (avoid falling knife)
   - ATR-based sizing (2% risk per trade)
6. **Presents trigger table first** for immediate clarity on what's deployable

## New Files

### Screener

- `src/screening/screeners/megacap_regime.py` — Mega-cap regime screener
- `docs/megacap_regime_screener.md` — Screener documentation

### Skill

- `.agents/skills/etf-regime-unified/SKILL.md` — Unified workflow skill
- `.agents/skills/etf-regime-unified/README.md` — This file

## Usage

### 1. Screen for Mega-Cap Candidates

```bash
# Using Nasdaq universe API
python -m src.screening --screener megacap_regime --marketcap mega --top-n 20

# Or with specific tickers
python -m src.screening --screener megacap_regime --tickers SPY,AAPL,MSFT,GOOGL,NVDA
```

### 2. Run Unified Workflow

Follow the steps in `.agents/skills/etf-regime-unified/SKILL.md`:

1. Fetch price data (RH → yfinance)
2. Run regime classification
3. Pull news (Finnhub)
4. Compare valuations
5. Generate sleeve proposals
6. Present risk-reward summary

## Key Features

### Production LEAPS Logic

LEAPS are only bought when **ALL** conditions are met:

- **Regime:** z ≤ -1.0σ
- **IV/RV < 1.1** — Options are cheap relative to realized volatility
- **IV Rank < 40%** — Options are historically cheap
- **Re-entry confirmed** — Price closed back above -1σ
- **ATR sizing** — 2% risk per trade, volatility-adaptive

**Ticker-specific configs:**
- SPY, AAPL, MSFT, GOOGL: Standard (IV/RV < 1.1, IV Rank < 40%)
- NVDA: More permissive (IV/RV < 1.2, IV Rank < 50%)
- TSLA: **LEAPS disabled** — extreme volatility

### Presentation Order

Always present in this order:

1. **Options Trigger Table** — what can/cannot be deployed NOW
2. **Decision Tree** — logic traceability
3. **Current Regime States** — across universe
4. **Valuation Comparison** — peer context
5. **Recent News Summary** — catalysts and risks
6. **Detailed Sleeve Proposals** — only for ✅ READY strategies
7. **Risk-Reward Assessment** — recommendations
8. **Action Items** — next steps

### Data Sources

- **Primary:** Robinhood MCP (live quotes, chains, fundamentals)
- **Fallback:** yfinance (historical data, fundamentals)
- **News:** Finnhub (RH has no news feed)

## Migration from Old Skills

The old skills (`etf-regime`, `etf-regime-multi-ticker`) are **deprecated** but still available for reference:

- `.agents/skills/etf-regime/SKILL.md` — Original single-ticker skill
- `.agents/skills/etf-regime-multi-ticker/SKILL.md` — Original multi-ticker skill

**Use the new unified skill:** `.agents/skills/etf-regime-unified/SKILL.md`

## Integration

### With Existing Tools

- **stock-screen skill:** Use `megacap_regime` screener to identify candidates
- **value-invest skill:** Cross-reference regime state with 4-gate checklist
- **osc-breakout skill:** Oscillator signals can inform re-entry timing

### Robinhood MCP

- **Option chains:** `get_option_chains`, `get_option_instruments`, `get_option_quotes`
- **Equity data:** `get_equity_quotes`, `get_equity_historicals`
- **Fundamentals:** `get_equity_fundamentals`, `get_equity_analyst_ratings`
- **Execution:** `review_option_order` → `place_option_order` (requires human approval)

## Production Readiness

✅ **Production-ready features:**
- Enhanced LEAPS logic (IV/RV, IV Rank, re-entry, ATR sizing)
- Ticker-specific configs
- Cooldown periods (10 bars between entries)
- Position sizing (2% risk, 20% cap)
- Risk management (stops, time stops)

⚠️ **Known limitations:**
- MCP account (•••894) is unfunded — dry-run/advisory only
- No historical option chains — sleeve backtest is synthetic until corpus matures
- Live planner has no OTM check — verify spot vs short strike before acting

## Next Steps

1. **Fund the MCP account** (•••894) to enable live trading
2. **Build forward corpus** — run CLI daily to accumulate real chain data
3. **Calibrate VRP** — estimate variance-risk premium from stored snapshots
4. **Monitor performance** — track actual vs backtest results

## Support

- **Strategy plan:** `.agents/plans/etf_regime_plan.md`
- **Production guide:** `ETF_REGIME_PRODUCTION_README.md`
- **Screener docs:** `docs/megacap_regime_screener.md`
- **Regime engine:** `src/strategy/etf_regime/regime.py`
- **Production code:** `src/strategy/etf_regime/production.py`

---

**Version:** 1.0 (2026-12-25)  
**Status:** ✅ Production Ready
