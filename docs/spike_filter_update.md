# ETF-Regime Unified Strategy - Updated Decision Tree (v1.1)

**Date:** 2026-12-26  
**Version:** 1.1  
**Change:** Added Spike Filter to LEAPS entry logic

---

## Summary of Changes

### New Filter: Spike Filter (Biggest Movers)

**Purpose:** Cut the universe by excluding tickers that are currently in the top 50 biggest movers across three timeframes:
- **Day:** Largest % change today
- **3M:** Largest % change over 3 months  
- **52W:** Largest % change over 52 weeks

**Rationale:**
1. **Avoid falling knives** — Large negative moves indicate potential distress
2. **Elevated volatility** — Spiking tickers have inflated option premiums (bad for LEAPS)
3. **Better re-entry signals** — Stabilization is more reliable on non-spiking names

**Impact:** Significantly reduces the LEAPS candidate universe (from demo: 25 tickers → 0 clean when all are spiking)

---

## Updated Options Trigger Table

| Strategy | Trigger Condition | Status | When It Fires |
|----------|-------------------|--------|---------------|
| **Buy Shares** | Price ≤ -2.5σ band | ✅/⏸️/⏳ | [status] |
| **Buy LEAPS** | z ≤ -1.0σ + IV/RV < 1.1 + IV Rank < 40% + **Spike Filter CLEAN** + Re-entry | ✅/⏸️/⏳ | [status] |
| **Sell Put Credit Spread** | Price > -2.0σ band (OTM-only) | ✅/⏸️/⏳ | [status] |
| **Diagonalize LEAPS** | Price = 0σ (regression line) | ✅/⏸️/⏳ | [status] |

**Status legend:**
- ✅ **READY NOW** — conditions met, can deploy immediately
- ⏸️ **PAUSED** — rule prevents deployment (e.g., OTM-only rule)
- ⏳ **WAITING** — conditions not yet met, wait for trigger

---

## Updated Decision Tree

```
Current State: [Price], Regime = [Regime] (z = [z-score])
│
├─ Can I buy shares now?
│  └─ [YES/NO] ([reason])
│
├─ Can I buy LEAPS now?
│  └─ [YES/NO] ([reason])
│     ├─ IV/RV = [value] (need < 1.1)
│     ├─ IV Rank = [value] (need < 40%)
│     ├─ **Spike Filter: [CLEAN / SPIKING] (need CLEAN)**
│     │  ├─ Day Movers: [rank]/[universe size]
│     │  ├─ 3M Movers: [rank]/[universe size]
│     │  └─ 52W Movers: [rank]/[universe size]
│     └─ Re-entry confirmed? [YES/NO]
│
├─ Can I sell put credit spread now?
│  └─ [YES/NO] ([reason])
│     └─ Wait for: [condition]
│
└─ Can I diagonalize now?
   └─ [YES/NO] ([reason])
      └─ Wait for: [condition]
```

---

## Enhanced LEAPS Logic (v1.1)

LEAPS are **only** bought when ALL **6** conditions are met:

1. **Regime:** z ≤ -1.0σ (more frequent than -2.0σ)
2. **IV/RV < 1.1** — Options are cheap relative to realized volatility
3. **IV Rank < 40%** — Options are historically cheap (bottom 40% of 1-year range)
4. **Spike Filter CLEAN** — Ticker is NOT in top 50 biggest movers (Day, 3M, 52W)
5. **Re-entry confirmed** — Price has closed back above -1σ (avoid falling knife)
6. **ATR sizing** — 2% risk per trade, volatility-adaptive

### Why These Filters Matter

| Filter | Purpose |
|--------|---------|
| **IV/RV < 1.1** | Ensures you're buying cheap options (not overpaying for vol) |
| **IV Rank < 40%** | Ensures options are historically cheap |
| **Spike Filter** | Excludes falling knives and elevated-volatility names |
| **Re-entry** | Avoids catching falling knives (wait for stabilization) |
| **ATR sizing** | Adapts position size to current volatility |

---

## Spike Filter Implementation

### Code Location
```
src/filters/spike_filter/spike_filter.py
```

### Usage

```python
from src.filters.spike_filter.spike_filter import filter_universe, check_spike_filter

# Filter a universe
universe = ["SPY", "QQQ", "AAPL", "MSFT", "GOOGL", "NVDA", ...]
clean_tickers, results = filter_universe(universe, top_n=50)

print(f"Clean tickers: {len(clean_tickers)} of {len(universe)}")

# Check a single ticker
result = check_spike_filter("NVDA", universe, top_n=50)
if result.passed:
    print(f"✅ {result.ticker}: {result.reason}")
else:
    print(f"⚠️ {result.ticker}: {result.reason}")
    print(f"   Day rank: {result.day_rank}")
    print(f"   3M rank: {result.m3_rank}")
    print(f"   52W rank: {result.w52_rank}")
```

### Output Example

```
✅ CLEAN (Pass filter): 5 tickers
  AAPL     | Day:  60 | 3M: 120 | 52W:  89
  MSFT     | Day: 100 | 3M: 150 | 52W: 120
  ...

⚠️  SPIKING (Fail filter): 20 tickers
  TSLA     | Day:   5 | 3M:   3 | 52W:   8 | SPIKING - In top movers: Day rank 5, 3M rank 3, 52W rank 8
  NVDA     | Day:  13 | 3M:   1 | 52W:  10 | SPIKING - In top movers: 3M rank 1
  ...
```

---

## Ticker-Specific Configs

| Ticker | LEAPS | IV/RV Max | IV Rank Max | Notes |
|--------|-------|-----------|-------------|-------|
| SPY    | ✅    | 1.1       | 40%         | Low volatility, conservative |
| AAPL   | ✅    | 1.1       | 40%         | Medium volatility, proven |
| MSFT   | ✅    | 1.1       | 40%         | Consistent performer |
| GOOGL  | ✅    | 1.1       | 40%         | Good risk-adjusted |
| NVDA   | ✅    | **1.2**   | **50%**     | High volatility, more permissive |
| TSLA   | ❌    | N/A       | N/A         | **Disabled** — extreme vol |

**Note:** NVDA has more permissive IV filters due to high volatility, but still must pass the spike filter.

---

## Workflow Integration

### Updated LEAPS Entry Flow

```
1. Screen mega-cap universe
   ↓
2. Run regime classification (z-score)
   ↓
3. Check IV/RV < 1.1?
   ├─ NO → Skip
   └─ YES ↓
4. Check IV Rank < 40%?
   ├─ NO → Skip
   └─ YES ↓
5. **Check Spike Filter (NEW)**
   ├─ SPIKING → Skip (wait for stabilization)
   └─ CLEAN ↓
6. Check re-entry confirmed?
   ├─ NO → Skip (wait for price > -1σ)
   └─ YES ↓
7. ✅ READY FOR LEAPS ENTRY
   → Calculate ATR sizing (2% risk)
   → Present proposal
```

---

## Testing

### Unit Tests
```bash
python -m pytest tests/test_spike_filter.py -v
```

### Demo Script
```bash
python demo_spike_filter.py
```

---

## Key Rules (Updated)

1. **No trade executes without explicit human approval** (AGENTS.md)
2. **Always present real chain numbers** from RH, never synthetic BS pricing
3. **Regime z uses residual σ only** — IV/RV never touch classification
4. **Advisory only** — Pi proposes, human approves
5. **Log decisions** — save run reports to `state.json` and watchlist files
6. **LEAPS filters are mandatory** — IV/RV, IV Rank, **Spike Filter**, re-entry must all pass
7. **ATR sizing is mandatory** — 2% risk, 20% cap
8. **Cooldown enforced** — 10 bars between entries

---

## Version History

### v1.1 (2026-12-26)
- ✅ **Added Spike Filter** — cuts universe by excluding biggest movers (Day, 3M, 52W)
- ✅ Updated LEAPS logic to require clean spike status before entry
- ✅ Implementation: `src/filters/spike_filter/spike_filter.py`
- ✅ Tests: `tests/test_spike_filter.py`
- ✅ Demo: `demo_spike_filter.py`

### v1.0 (2026-12-25)
- ✅ Unified single + multi-ticker workflow into one skill
- ✅ Integrated production LEAPS logic (IV/RV, IV Rank, re-entry, ATR sizing)
- ✅ Added `megacap_regime` screener for candidate selection
- ✅ Ticker-specific configs (SPY, AAPL, MSFT, GOOGL, NVDA, TSLA)
- ✅ RH MCP as primary data source with yfinance fallback
- ✅ Presentation order: trigger table → decision tree → details

---

## Troubleshooting

### No LEAPS Trades
- Verify re-entry confirmation (price closed above -1σ)
- **Check Spike Filter status** (is ticker in biggest movers? Wait for stabilization)
- Check if cooldown period has passed (10 bars)
- Review ATR calculation (ensure ATR > 0)

### Spike Filter Too Restrictive
- Adjust `top_n` parameter (default: 50)
- Consider timeframe-specific thresholds
- Review if market is in high-volatility regime (all tickers may spike)

---

**End of Update Summary**