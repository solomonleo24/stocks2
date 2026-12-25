# Swing Test Plan — 1h Bar Oscillator with Classic Turtle Position Sizing

## Objective

Test the oscillator breakout system on a longer timeframe (1h bars instead of 5m) combined with classic turtle position sizing and exits:
- **N = ATR(20)** for unit sizing
- **10-day Donchian low** trailing stop (or ATR trail as alternative)

## Rationale

The current oscillator system runs on 5m bars for intraday signals. Testing on 1h bars provides:
- Fewer but more significant signals (less noise)
- More realistic position sizing with ATR-based risk
- Classic turtle-style position management (breakout entry, trailing stop)
- Longer holding periods (swing trading vs intraday)

## Architecture Changes Needed

### 1. New Timeframe Support

**Current:** 5m bars (Yahoo Finance caps at ~60 days for 5m)

**New:** 1h bars
- Yahoo Finance has much longer history for 1h bars (up to 730 days)
- Need to adjust warmup requirements
- Need to adjust bar counting for volatility/ADX calculations

### 2. Classic Turtle Sizing

**Current:** Fixed budgets ($5k options, $750 underlying/puts)

**New:** ATR-based unit sizing
```python
N = ATR(20)  # Wilder ATR
risk_dollars = equity * 0.01  # 1% risk
unit_shares = floor(risk_dollars / (2 * N))
stop_level = entry_price - 2 * N
```

### 3. Trailing Stop Options

**Option A:** 10-day Donchian low
- Track lowest low of last 10 days
- Exit when close breaks below this level

**Option B:** ATR trailing stop
- `stop = peak_price - (ATR_multiplier * N)`
- Classic turtle: 2N or 3N trailing stop
- Move stop up as price rises (never down)

### 4. Feature Window Adjustments

Current 5m features need recalibration for 1h bars:
- `osc_span=30` (5m bars) → ~2.5 days
- For 1h bars: `osc_span=30` → ~30 hours (need to recalculate for equivalent time window)
- `bound_window=156` (5m) → ~2 trading days
- For 1h: need ~48 bars for equivalent 2-day window

### 5. ADX Gate Considerations

Current: ADX >= 35 AND rising (daily bars, mapped to 5m timeline)

For 1h bars:
- Could use 1h ADX instead of daily ADX
- Or keep daily ADX mapped to 1h timeline
- Need to test both approaches

## Implementation Plan

### Phase 1: Create New Backtest Variant

1. **Create `backtest_swing.py`** — new module in `src/strategy/turtle_rev/`
   - Fetch 1h bars from Yahoo Finance
   - Adjust feature windows for 1h timeframe
   - Implement ATR(20) calculation
   - Implement position sizing: `shares = floor(0.01 * equity / (2 * N))`
   - Implement exits:
     - Primary: 10-day Donchian low breakdown
     - Alternative: ATR trailing stop (configurable)
   - Track equity curve and P&L

2. **Update CLI** — extend `__main__.py` or create new CLI
   - Add `--timeframe` parameter (default: "1h")
   - Add `--sizing` parameter: "budget" (current) or "atr" (new)
   - Add `--exit-mode` parameter: "donchian_low" or "atr_trail"
   - Add `--atr-mult` parameter (default: 2.0)

### Phase 2: Feature Recalibration

Test different window sizes for 1h bars:
- `osc_span`: 20, 24, 30 (test equivalent to current 5m span)
- `bound_window`: 48 (2 days × 24 hours)
- `vol_window`: 24 (1 day)
- `breakout_n`: 2 (keep same)

### Phase 3: Validation

Run backtests across multiple tickers:
- SPY, QQQ (highly liquid indices)
- AAPL, MSFT, NVDA (tech leaders)
- Compare 5m vs 1h performance
- Test with and without realistic pricing

### Phase 4: Permutation Testing

Run block-bootstrap permutation test to validate the 1h oscillator:
- Use `src/validation/osc_permutation.py`
- Test against null paths with same bar count
- Compare observed PF vs null distribution

## Configuration Parameters

```python
@dataclass
class SwingConfig:
    # Timeframe
    interval: str = "1h"
    
    # Oscillator knobs (need recalibration for 1h)
    osc_span: int = 30  # Test 20-30 for 1h
    bound_mult: float = 3.0
    breakout_n: int = 2
    
    # Classic turtle sizing
    atr_window: int = 20
    risk_pct: float = 0.01
    atr_trail_mult: float = 2.0  # N multiple for trailing stop
    
    # Exit mode
    exit_mode: str = "donchian_low"  # or "atr_trail"
    donchian_low_window: int = 10
    
    # Regime gate (optional)
    use_adx_gate: bool = True
    adx_period: int = 14
    adx_threshold: float = 35.0
    
    # Bar windows
    window_bars: int = 730  # ~3 years of 1h bars (Yahoo limit)
```

## Expected Outcomes

### Hypotheses to Test

1. **Fewer but stronger signals** — 1h bars should filter noise better than 5m
2. **ATR sizing improves risk management** — position size scales with volatility
3. **Trailing stops capture trends** — 2N or Donchian low exits should work better than fixed TP/SL
4. **Longer holding periods** — expect 1-5 day holds vs intraday for 5m system

### Success Criteria

- Win rate > 50%
- Profit factor > 1.5
- Maximum drawdown < 20%
- Permutation test: p < 0.05 (observed PF significantly above null)

### Comparison Metrics

Run both 5m and 1h on same ticker/window and compare:
- Number of trades
- Win rate
- Average win/loss
- Maximum drawdown
- Sharpe ratio
- Total P&L

## Risks and Unknowns

1. **Feature window mismatch** — 5m windows tuned for intraday may not translate to 1h
   - Mitigation: Test multiple window sizes, validate on out-of-sample

2. **Yahoo Finance data quality** — 1h bars may have gaps or adjustment issues
   - Mitigation: Cross-check with another source, validate data integrity

3. **Overfitting risk** — tuning windows on same data used for validation
   - Mitigation: Use walk-forward validation, permutation tests

4. **Reduced signal frequency** — 1h bars may produce too few trades for statistical significance
   - Mitigation: Test on longer time period (1-2 years), multiple tickers

## Next Steps

1. ✅ Create branch `swing-test`
2. ⏳ Implement `backtest_swing.py` with 1h bar support
3. ⏳ Add ATR-based position sizing
4. ⏳ Implement Donchian low and ATR trail exits
5. ⏳ Run initial backtest on SPY (1h, 1 year)
6. ⏳ Compare results with 5m baseline
7. ⏳ Validate with permutation test
8. ⏳ Document findings

## References

- Current oscillator: `src/strategy/turtle_rev/`
- Classic turtle: `src/strategy/turtle/planner.py`
- Backtest engine: `src/backtest/engine.py`
- Permutation testing: `src/validation/osc_permutation.py`