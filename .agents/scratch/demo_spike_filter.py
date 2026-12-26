"""
Demonstrate the Spike Filter for LEAPS entry.

This script shows how the spike filter cuts the universe by excluding
biggest movers (Day, 3M, 52W) before considering LEAPS entries.
"""

from src.filters.spike_filter.spike_filter import filter_universe, get_movers


def main():
    # Mega-cap universe (from screening)
    universe = [
        "SPY", "QQQ", "AAPL", "MSFT", "GOOGL", "NVDA", 
        "AMZN", "META", "TSLA", "BRK-B", "JPM", "V",
        "UNH", "MA", "JNJ", "PG", "HD", "CVX", "MRK",
        "ABBV", "LLY", "PEP", "KO", "COST", "AVGO"
    ]
    
    print("=" * 80)
    print("SPIKE FILTER DEMONSTRATION")
    print("=" * 80)
    print(f"\nUniverse size: {len(universe)} tickers")
    print(f"Filter: Exclude top 50 biggest movers (Day, 3M, 52W)")
    print("\nFetching price data and computing movers...")
    print("(This may take a moment...)\n")
    
    # Filter the universe
    clean_tickers, results = filter_universe(universe, top_n=50)
    
    print("=" * 80)
    print("RESULTS")
    print("=" * 80)
    print(f"\n✅ CLEAN (Pass filter): {len(clean_tickers)} tickers")
    for ticker in sorted(clean_tickers):
        r = results[ticker]
        print(f"  {ticker:8s} | Day: {r.day_rank:3d} | 3M: {r.m3_rank:3d} | 52W: {r.w52_rank:3d}")
    
    print(f"\n⚠️  SPIKING (Fail filter): {len(universe) - len(clean_tickers)} tickers")
    for ticker in sorted(set(universe) - set(clean_tickers)):
        r = results[ticker]
        print(f"  {ticker:8s} | Day: {r.day_rank:3d} | 3M: {r.m3_rank:3d} | 52W: {r.w52_rank:3d} | {r.reason}")
    
    print("\n" + "=" * 80)
    print("INTERPRETATION")
    print("=" * 80)
    print("""
The spike filter identifies tickers that are currently in the top 50
biggest movers across three timeframes:
  - Day: Largest % change today
  - 3M: Largest % change over 3 months  
  - 52W: Largest % change over 52 weeks

Tickers that "SPIKE" are excluded from LEAPS entry because:
  1. They may be falling knives (large negative moves)
  2. Volatility is elevated (bad for LEAPS pricing)
  3. Re-entry confirmation is more reliable on stable names

Only "CLEAN" tickers (not in top movers for any timeframe) proceed
to the next LEAPS checks: IV/RV, IV Rank, and re-entry confirmation.
""")


if __name__ == "__main__":
    main()