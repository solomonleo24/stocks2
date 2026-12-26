# ETF-Regime Unified Workflow — Quick Start

## New in v1.0 (2026-12-25)

The `etf-regime` and `etf-regime-multi-ticker` skills have been **merged into one unified workflow**.

## What to Do Now

### 1. Screen for Mega-Cap Candidates

```bash
# Screen all mega-cap stocks from Nasdaq
python -m src.screening --screener megacap_regime --marketcap mega --top-n 20

# Or test with specific tickers
python -m src.screening --screener megacap_regime --tickers SPY,AAPL,MSFT,GOOGL,NVDA
```

### 2. Read the Unified Skill

Open: `.agents/skills/etf-regime-unified/SKILL.md`

Follow the 7-step workflow:
1. Screen → mega-cap candidates
2. Fetch price data (RH → yfinance)
3. Run regime classification
4. Pull news (Finnhub)
5. Compare valuations
6. Generate sleeve proposals
7. Present risk-reward summary

### 3. Key Features

**Production LEAPS Logic:**
- IV/RV < 1.1 (options cheap)
- IV Rank < 40% (historically cheap)
- Re-entry confirmed (avoid falling knife)
- ATR sizing (2% risk per trade)

**Presentation Order:**
Always present trigger table FIRST, then decision tree, then details.

## Files Created

- `src/screening/screeners/megacap_regime.py` — New screener
- `.agents/skills/etf-regime-unified/SKILL.md` — Unified workflow
- `docs/megacap_regime_screener.md` — Screener docs
- `ETF_REGIME_IMPLEMENTATION_SUMMARY.md` — Implementation details

## Old Skills (Deprecated)

The old skills are still available for reference:
- `.agents/skills/etf-regime/` — Original single-ticker skill
- `.agents/skills/etf-regime-multi-ticker/` — Original multi-ticker skill

**Use the new unified skill going forward.**

## Next Steps

1. Run the screener to identify candidates
2. Follow the unified workflow for regime analysis
3. Generate sleeve proposals with production LEAPS logic
4. Present trigger table first for clarity

---

**Status:** ✅ Production Ready  
**Version:** 1.0 (2026-12-25)
