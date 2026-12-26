# Mega-Cap Regime Screener

## Overview

The `megacap_regime` screener filters for stocks suitable for the ETF-regime strategy workflow. It ensures candidates are liquid enough for options trading and have sufficient history for the 5-year log-regression regime fit.

## Screening Criteria

**Gates (all must pass):**

1. **Market cap** ≥ $200B (default `min_market_cap=200_000_000_000`)
2. **Latest close** ≥ $20 (default `min_price=20.0`)
3. **Average daily volume** ≥ 2,000,000 shares (default `min_volume=2_000_000`)
4. **Price history** ≥ 500 trading days ≈ 2 years (default `min_history=500`)

**Ranking:** By average dollar volume (higher = more liquid, better options trading).

## Usage

### Local CLI

```bash
# Screen for mega-cap stocks
python -m src.screening --screener megacap_regime --marketcap mega --top-n 20

# Override options
python -m src.screening --screener megacap_regime \
  --option min_market_cap=100000000000 \
  --option min_price=50 \
  --top-n 10
```

### Python API

```python
from src.screening.screeners.megacap_regime import screen, MegaCapRegimeOptions
from src.screening.models import Candidate

# Run with default options
results = screen(candidates)

# Run with custom options
results = screen(
    candidates,
    min_market_cap=10_000_000_000,  # $100B
    min_volume=500_000,
    min_history=400,
)
```

## Integration with ETF-Regime Workflow

This screener is the first step in the unified ETF-regime workflow:

```
1. Screen universe → megacap_regime screener
2. Fetch price data (RH → yfinance)
3. Run regime classification (5y log-regression)
4. Pull news (Finnhub)
5. Compare valuations vs peers
6. Generate sleeve proposals (PCS, LEAPS, dip-buying)
7. Present risk-reward summary
```

### Why These Criteria?

- **Market cap ≥ $200B:** Ensures mega-cap liquidity and institutional following
- **Price ≥ $20:** Sufficient liquidity for options (avoids penny stocks)
- **Volume ≥ 2M:** Ensures tight bid-ask spreads in options
- **History ≥ 2 years:** Minimum for regime fit (5-year regression needs at least 2 years of data to be meaningful)

## Tunable Options

All options are defined in `MegaCapRegimeOptions`:

```python
@dataclass(frozen=True)
class MegaCapRegimeOptions:
    min_market_cap: float = 200_000_000_000.0  # $200B
    min_price: float = 20.0
    min_volume: float = 2_000_000.0
    min_history: int = 500  # ~2 years
    max_z: float = -2.0  # Exclude extreme dislocation (not used in screening)
```

**Note:** The `max_z` option is reserved for future use. Regime classification happens after screening (step 3 in the workflow), so we don't compute z-scores in the screener itself (expensive for large universes).

## Output

The screener writes results to the `screened_universe` table with:

- **ticker:** Stock symbol
- **passed:** Whether all gates passed
- **metrics:** 
  - `last_close`: Latest close price
  - `market_cap`: Market capitalization
  - `avg_volume`: Average daily volume
  - `dollar_vol`: Average dollar volume (price × volume)
  - `days`: Number of trading days in history
- **rank_key:** Dollar volume (for ranking)
- **reason:** Human-readable explanation
- **failures:** List of gate names that failed (empty if passed)

## Example Output

```
MEGA: passed=True
  reason: Mega-cap $300B, price $156.42, avg vol 3,142,567, dollar vol $491,234,567
  metrics: {
    'last_close': 156.42,
    'market_cap': 300000000000.0,
    'avg_volume': 3142567.0,
    'dollar_vol': 491234567.0,
    'days': 600
  }
```

## Future Enhancements

1. **Regime pre-filter:** Optionally compute regime z-score and exclude extreme dislocations (z ≤ -2.0) in the screener itself (requires fitting regression for each candidate)
2. **Options liquidity check:** Verify that the ticker has listed options with sufficient OI
3. **Sector filters:** Add sector-specific mega-cap lists (tech, healthcare, financials)
4. **Volatility filter:** Exclude extreme volatility names (e.g., ATR% > 5%)

## Related Files

- **Screener implementation:** `src/screening/screeners/megacap_regime.py`
- **Strategy playbook:** `.agents/skills/drift-rev/SKILL.md` (the former
  etf-regime / etf-regime-unified skills; multi-ticker and unified
  variants removed 2026-12-30 — they did not run the sandbox/promotion flow)
- **Regime engine:** `src/sandbox/indicators/regime.py`

---

**Version:** 1.0 (2026-12-25)  
**Status:** ✅ Production Ready