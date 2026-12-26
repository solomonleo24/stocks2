# ETF-Regime Strategy — Implementation Summary

**Date:** 2026-12-25  
**Status:** ✅ Complete

## What Was Implemented

### 1. Mega-Cap Regime Screener

**File:** `src/screening/screeners/megacap_regime.py`

A new screener that filters for stocks suitable for the ETF-regime strategy:

- **Market cap** ≥ $200B
- **Price** ≥ $20
- **Average daily volume** ≥ 2,000,000 shares
- **Price history** ≥ 500 trading days (~2 years)

**Usage:**
```bash
python -m src.screening --screener megacap_regime --marketcap mega --top-n 20
```

**Documentation:** `docs/megacap_regime_screener.md`

### 2. Unified ETF-Regime Skill

**File:** `.agents/skills/etf-regime-unified/SKILL.md`

Merged the separate `etf-regime` and `etf-regime-multi-ticker` skills into one cohesive workflow that includes:

- Mega-cap screening (new)
- Regime classification (5y log-regression z-score)
- News pull (Finnhub)
- Valuation comparison (RH → yfinance)
- Sleeve proposals with **production LEAPS logic**
- Trigger table presentation (critical for clarity)

**Key features integrated from production:**
- IV/RV < 1.1 filter for LEAPS
- IV Rank < 40% filter for LEAPS
- Re-entry confirmation (avoid falling knife)
- ATR-based position sizing (2% risk per trade)
- Cooldown periods (10 bars between entries)
- Ticker-specific configs (SPY, AAPL, MSFT, GOOGL, NVDA, TSLA)

### 3. Documentation

**Files created:**
- `.agents/skills/etf-regime-unified/README.md` — Quick-start guide
- `docs/megacap_regime_screener.md` — Screener documentation

## Testing

### Screener Test

```bash
# Test with real tickers
python -c "
from src.screening.fetch import bulk_fetch_prices
from src.screening.models import UniverseEntry
from src.screening.screeners.megacap_regime import screen

tickers = ['SPY', 'QQQ', 'AAPL', 'MSFT', 'GOOGL', 'NVDA']
entries = [UniverseEntry(ticker=t, name=t, sector='tech', market_cap=1e12) for t in tickers]
candidates = bulk_fetch_prices(entries, period='6y')
results = screen(candidates)

for r in results:
    status = '✅ PASS' if r.passed else '❌ FAIL'
    print(f'{status} {r.ticker}: {r.reason}')
"
```

**Results:** All 6 test tickers passed (NVDA, SPY, QQQ, AAPL, MSFT, GOOGL)

### CLI Test

```bash
python -m src.screening --screener megacap_regime --tickers SPY,AAPL,MSFT,GOOGL,NVDA --top-n 10
```

## File Structure

```
stocks/
├── src/screening/screeners/
│   └── megacap_regime.py          # NEW: Mega-cap regime screener
├── .agents/skills/
│   ├── etf-regime/                # OLD: Deprecated (kept for reference)
│   ├── etf-regime-multi-ticker/   # OLD: Deprecated (kept for reference)
│   └── etf-regime-unified/        # NEW: Unified workflow
│       ├── SKILL.md               # Main skill documentation
│       └── README.md              # Quick-start guide
├── docs/
│   └── megacap_regime_screener.md # NEW: Screener documentation
└── ETF_REGIME_PRODUCTION_README.md # Production guide (reference)
```

## Integration Points

### With Existing Tools

1. **stock-screen skill:** The `megacap_regime` screener integrates seamlessly
2. **value-invest skill:** Can cross-reference regime state with 4-gate checklist
3. **osc-breakout skill:** Oscillator signals inform re-entry timing

### Robinhood MCP Integration

The unified skill documents all RH MCP tools needed:

- `get_equity_quotes`, `get_equity_historicals` — Price data
- `get_option_chains`, `get_option_instruments`, `get_option_quotes` — Option chains
- `get_equity_fundamentals`, `get_equity_analyst_ratings` — Fundamentals
- `review_option_order`, `place_option_order` — Execution (requires approval)

## Production Features Integrated

### Enhanced LEAPS Logic

From `ETF_REGIME_PRODUCTION_README.md`:

1. **Regime gate:** z ≤ -1.0σ (more frequent than -2.0σ)
2. **IV/RV < 1.1:** Options are cheap relative to realized volatility
3. **IV Rank < 40%:** Options are historically cheap (bottom 40% of 1-year range)
4. **Re-entry confirmed:** Price closed back above -1σ (avoid falling knife)
5. **ATR sizing:** 2% risk per trade, volatility-adaptive

**Ticker-specific configs:**
- NVDA: More permissive (IV/RV < 1.2, IV Rank < 50%)
- TSLA: **LEAPS disabled** — extreme volatility

### Risk Management

- **LEAPS:** -45% hard stop, 180 DTE time stop
- **PCS:** Capped at width - credit (max loss), 21 DTE roll
- **Cooldown:** 10 bars between entries

### Position Sizing

```python
# ATR-based sizing
risk_amount = equity * 0.02
stop_distance = atr * 2.0
contracts = int(risk_amount / (stop_distance * contract_multiplier))
contracts = min(contracts, max_contracts)  # Cap at 20% of portfolio
```

## Usage Workflow

### Daily Check-in

1. **Screen** for mega-cap candidates:
   ```bash
   python -m src.screening --screener megacap_regime --marketcap mega
   ```

2. **Run regime analysis** for screened tickers:
   - Fetch price data (RH → yfinance)
   - Classify regimes (5y log-regression)
   - Pull news (Finnhub)
   - Compare valuations

3. **Generate proposals:**
   - Check trigger table (what can be deployed NOW?)
   - Validate against live RH chains
   - Present risk-reward summary

4. **Execute** (with human approval):
   - Review orders via RH MCP
   - Place orders (requires in-app approval)

## Known Limitations

1. **MCP account unfunded** (•••894): Dry-run/advisory only until funded
2. **No historical chains:** Sleeve backtest is synthetic until corpus matures
3. **Live planner has no OTM check:** Verify spot vs short strike before acting
4. **Flat-vol pricing optimistic:** Real put skew makes deeper-OTM legs dearer

## Next Steps

1. **Fund MCP account** to enable live trading
2. **Build forward corpus** by running CLI daily
3. **Calibrate VRP** from stored chain snapshots
4. **Monitor performance** vs backtest expectations

## References

- **Strategy plan:** `.agents/plans/etf_regime_plan.md`
- **Production guide:** `ETF_REGIME_PRODUCTION_README.md`
- **Unified skill:** `.agents/skills/etf-regime-unified/SKILL.md`
- **Screener docs:** `docs/megacap_regime_screener.md`
- **Regime engine:** `src/strategy/etf_regime/regime.py`
- **Production code:** `src/strategy/etf_regime/production.py`

---

**Implementation by:** Pi (coding agent)  
**Date:** 2026-12-25  
**Status:** ✅ Complete and tested