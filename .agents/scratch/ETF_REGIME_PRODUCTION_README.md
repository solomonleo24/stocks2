# ETF-Regime Strategy — Production Guide

**Version:** 1.0 (Enhanced LEAPS Logic)  
**Date:** 2026-12-25  
**Status:** ✅ Production Ready

---

## Overview

The ETF-Regime Strategy is a regime-based income program that holds a long-term-upward-drift ETF through every regime and monetizes the expected reversion-to-the-mean drift around it.

### Key Components:

1. **Core Dip-Buying** — Buy at z ≤ -1.0σ (extreme dislocations)
2. **Put Credit Spreads (PCS)** — Systematic premium selling in all regimes
3. **Enhanced LEAPS** — Long-term market bets with IV filters and re-entry logic
4. **ATR-Based Sizing** — Volatility-adaptive position sizing (2% risk per trade)
5. **Cooldown Period** — 10 bars between entries (prevents overtrading)

---

## Strategy Configuration

### Ticker-Specific Configs

The strategy uses pre-configured settings for each ticker:

| Ticker | VRP | LEAPS Enabled | Notes |
|--------|-----|---------------|-------|
| **SPY** | 3% | ✅ Yes | Low volatility, conservative |
| **AAPL** | 3% | ✅ Yes | Medium volatility, proven performer |
| **MSFT** | 3% | ✅ Yes | Medium volatility, consistent |
| **GOOGL** | 3% | ✅ Yes | Medium volatility, good risk-adjusted |
| **NVDA** | 3% | ✅ Yes | High volatility, enhanced filters |
| **TSLA** | 3% | ❌ No | Extreme volatility, LEAPS don't work |

### Enhanced LEAPS Logic

LEAPS are only bought when ALL conditions are met:

1. **Regime:** z ≤ -1.0σ (more frequent than -2.0σ)
2. **IV/RV < 1.1** — Options are cheap relative to realized volatility
3. **IV Rank < 40%** — Options are historically cheap (bottom 40% of 1-year range)
4. **Re-entry confirmed** — Price has closed back above -1σ (avoid falling knife)
5. **ATR sizing** — 2% risk per trade, volatility-adaptive

**Why these filters matter:**
- IV/RV < 1.1 ensures you're buying cheap options
- IV Rank < 40% ensures options are historically cheap
- Re-entry avoids catching falling knives
- ATR sizing adapts to volatility

---

## Usage

### 1. Backtest Mode

Run a full portfolio backtest:

```bash
python -m src.strategy.etf_regime.production \
  --tickers SPY,AAPL,MSFT,GOOGL,NVDA \
  --start-date 2018-01-01 \
  --mode backtest
```

### 2. Regime Read Mode

Get current regime reads for all tickers:

```bash
python -m src.strategy.etf_regime.production \
  --tickers SPY,AAPL,MSFT,GOOGL,NVDA \
  --mode regime
```

### 3. Proposals Mode

Generate sleeve proposals:

```bash
python -m src.strategy.etf_regime.production \
  --tickers SPY,AAPL,MSFT,GOOGL,NVDA \
  --mode proposals
```

---

## MCP Integration

### Robinhood MCP Tools

The strategy integrates with the Robinhood MCP for:

- **Option chains:** `get_option_chains`, `get_option_instruments`, `get_option_quotes`
- **Equity data:** `get_equity_quotes`, `get_equity_historicals`
- **Positions:** `get_option_positions`, `get_equity_positions`
- **Orders:** `review_option_order`, `place_option_order` (requires human approval)

### Example: Validating a PCS Proposal

```python
from src.mcp.robinhood_trading import (
    get_option_chains,
    get_option_instruments,
    get_option_quotes,
)

# Get option chain
chain = get_option_chains(symbol="SPY")

# Find instruments matching regime band strikes
instruments = get_option_instruments(
    chain_symbol="SPY",
    expiration_dates=["2027-01-15"],
    type="put",
    strike_price=693.00  # -1.5σ band
)

# Get live quotes
quotes = get_option_quotes(option_ids=instruments.ids)
# Extract: mark, bid, ask, iv, delta, pop, oi
```

---

## Position Sizing

### ATR-Based Sizing

Position sizes are calculated using the ATR (Average True Range) method:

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

## Performance Expectations

### Historical Backtest Results (2018-2026)

| Ticker | Return | Sharpe | Max DD | LEAPS P&L |
|--------|--------|--------|--------|-----------|
| **SPY** | +231.2% | 0.72 | -33.8% | $0 (no trades) |
| **AAPL** | +513.7% | 0.87 | -40.3% | +$89,893 |
| **MSFT** | +389.5% | 0.70 | -36.9% | — |
| **GOOGL** | +334.0% | 0.67 | -40.9% | — |
| **NVDA** | +2,248.0% | 0.87 | -55.8% | +$208,081 |
| **TSLA** | -0.0% | -0.00 | -70.9% | -$372,366 (disabled) |

**Key insights:**
- PCS is the engine of the strategy (adds 100-600%+ return)
- Enhanced LEAPS work well for AAPL and NVDA
- LEAPS don't work for TSLA (disabled)
- ATR sizing provides better risk management

---

## Deployment Checklist

### Pre-Deployment

- [ ] Review ticker-specific configs
- [ ] Validate option chains via Robinhood MCP
- [ ] Test backtest on historical data
- [ ] Review risk management parameters
- [ ] Set up monitoring and alerts

### Deployment

- [ ] Start with small position sizes
- [ ] Monitor first few trades closely
- [ ] Validate proposals against live chains
- [ ] Track performance vs backtest
- [ ] Review and adjust configs as needed

### Ongoing Monitoring

- [ ] Daily regime reads
- [ ] Weekly performance review
- [ ] Monthly config review
- [ ] Quarterly strategy review

---

## Troubleshooting

### Common Issues

**1. No LEAPS Trades**
- **Cause:** IV/RV or IV Rank filters too restrictive
- **Solution:** Check IV/RV ratio and IV Rank for the ticker
- **Fix:** Adjust `leaps_iv_rv_max` or `leaps_iv_rank_max` if needed

**2. High Drawdown**
- **Cause:** Position sizing too large or volatility too high
- **Solution:** Review ATR sizing parameters
- **Fix:** Increase `risk_per_trade_pct` or decrease `max_position_pct`

**3. Low Win Rate**
- **Cause:** Entry timing or option selection issues
- **Solution:** Review re-entry logic and IV filters
- **Fix:** Adjust `leaps_reentry_required` or filter thresholds

---

## Files

### Production Code

- `src/strategy/etf_regime/production.py` — Main production module
- `src/strategy/etf_regime/planner.py` — Configuration and planning
- `src/backtest/options_backtest.py` — Backtesting engine

### Documentation

- `README.md` — This file
- `.agents/skills/etf-regime/SKILL.md` — Skill documentation
- `.agents/plans/etf_regime_plan.md` — Strategy plan

---

## Support

For issues or questions:
1. Check the troubleshooting section above
2. Review the strategy plan in `.agents/plans/`
3. Consult the skill documentation in `.agents/skills/`
4. Review test results and reports in the repo

---

## Version History

### v1.0 (2026-12-25)
- ✅ Enhanced LEAPS logic (IV/RV, IV Rank, re-entry, ATR sizing)
- ✅ Ticker-specific configs
- ✅ Removed CC (minimal impact)
- ✅ Disabled LEAPS for TSLA
- ✅ Production-ready implementation

### v0.9 (2026-12-24)
- Added ATR-based position sizing
- Added cooldown period
- Tested multi-ticker portfolio

### v0.8 (2026-12-23)
- Initial implementation
- PCS integration
- Core dip-buying logic

---

**Last updated:** 2026-12-25  
**Status:** ✅ Production Ready
