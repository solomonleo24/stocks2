"""
Oscillator Sigma & Velocity Analysis
=====================================

Analyzes how stock price evolves when:
1. Oscillator position ranges between -3σ and +3σ
2. Velocity is under 25th percentile
3. Velocity is over 75th percentile

Goal: Identify speed-increasing dislocations and their relationship to future stock price.

Method:
- Compute oscillator features (displacement, velocity, sigma bounds)
- Bucket by sigma position (-3σ to +3σ)
- Bucket by velocity percentile (under 25th, over 75th)
- Measure max % change in next N days (5, 10, 20, 40)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf

sys.path.insert(0, str(Path(__file__).parent.parent.parent))


def compute_oscillator_features(data: pd.DataFrame) -> pd.DataFrame:
    """Compute oscillator features for analysis."""
    
    close = data["Close"]
    
    # Oscillator: ln(EMA30) - ln(SMA200)
    ema = close.ewm(span=30, adjust=False).mean()
    sma = close.rolling(200).mean()
    
    y = np.log(ema) - np.log(sma)
    
    # Detrended oscillation
    yo = y - y.rolling(48, min_periods=24).mean()
    
    # Velocity (rate of change)
    velocity = yo.diff()
    
    # Sigma bounds
    sigma_y = y.rolling(48, min_periods=24).std()
    sigma_yo = yo.rolling(48, min_periods=24).std()
    
    # Position in sigma space
    sigma_position = yo / sigma_yo
    
    # Percentile ranks
    velocity_percentile = velocity.rolling(252, min_periods=126).rank(pct=True)
    sigma_percentile = sigma_position.rolling(252, min_periods=126).rank(pct=True)
    
    features = pd.DataFrame(index=data.index)
    features["close"] = close
    features["y"] = y
    features["yo"] = yo
    features["velocity"] = velocity
    features["sigma_y"] = sigma_y
    features["sigma_yo"] = sigma_yo
    features["sigma_position"] = sigma_position
    features["velocity_percentile"] = velocity_percentile
    features["sigma_percentile"] = sigma_percentile
    
    return features


def compute_forward_returns(data: pd.DataFrame, horizons: list[int]) -> pd.DataFrame:
    """Compute forward returns for different horizons."""
    
    close = data["Close"]
    
    forward_returns = pd.DataFrame(index=data.index)
    
    for horizon in horizons:
        # Max % change in next N days
        future_high = close.rolling(horizon).max().shift(-horizon)
        future_low = close.rolling(horizon).min().shift(-horizon)
        
        max_up_pct = (future_high / close - 1) * 100
        max_down_pct = (future_low / close - 1) * 100
        
        forward_returns[f"max_up_{horizon}d"] = max_up_pct
        forward_returns[f"max_down_{horizon}d"] = max_down_pct
        forward_returns[f"range_{horizon}d"] = max_up_pct.abs() + max_down_pct.abs()
    
    return forward_returns


def analyze_sigma_buckets(features: pd.DataFrame, 
                         forward_returns: pd.DataFrame) -> dict:
    """Analyze price evolution by sigma position buckets."""
    
    results = {}
    
    # Define sigma buckets
    sigma_buckets = [
        (-3, -2, "Extreme Low (-3σ to -2σ)"),
        (-2, -1, "Low (-2σ to -1σ)"),
        (-1, 0, "Below Zero (-1σ to 0σ)"),
        (0, 1, "Above Zero (0σ to 1σ)"),
        (1, 2, "High (1σ to 2σ)"),
        (2, 3, "Extreme High (2σ to 3σ)"),
        (3, np.inf, "Breakout (>3σ)"),
        (-np.inf, -3, "Breakdown (<-3σ)"),
    ]
    
    for lower, upper, label in sigma_buckets:
        if lower == -np.inf:
            mask = features["sigma_position"] < upper
        elif upper == np.inf:
            mask = features["sigma_position"] > lower
        else:
            mask = (features["sigma_position"] >= lower) & (features["sigma_position"] < upper)
        
        bucket_data = features[mask].copy()
        
        if len(bucket_data) == 0:
            continue
        
        # Merge with forward returns
        bucket_data = bucket_data.join(forward_returns)
        
        # Compute statistics
        stats = {
            "count": len(bucket_data),
            "pct_of_total": len(bucket_data) / len(features) * 100,
        }
        
        for horizon in [5, 10, 20, 40]:
            stats[f"avg_max_up_{horizon}d"] = bucket_data[f"max_up_{horizon}d"].mean()
            stats[f"avg_max_down_{horizon}d"] = bucket_data[f"max_down_{horizon}d"].mean()
            stats[f"avg_range_{horizon}d"] = bucket_data[f"range_{horizon}d"].mean()
            stats[f"median_range_{horizon}d"] = bucket_data[f"range_{horizon}d"].median()
        
        results[label] = stats
    
    return results


def analyze_velocity_percentiles(features: pd.DataFrame,
                                forward_returns: pd.DataFrame) -> dict:
    """Analyze price evolution by velocity percentile."""
    
    results = {}
    
    # Velocity percentiles
    velocity_conditions = [
        (0, 0.25, "Under 25th percentile"),
        (0.25, 0.75, "25th-75th percentile"),
        (0.75, 1.0, "Over 75th percentile"),
    ]
    
    for lower, upper, label in velocity_conditions:
        mask = (features["velocity_percentile"] >= lower) & (features["velocity_percentile"] < upper)
        
        bucket_data = features[mask].copy()
        
        if len(bucket_data) == 0:
            continue
        
        # Merge with forward returns
        bucket_data = bucket_data.join(forward_returns)
        
        # Compute statistics
        stats = {
            "count": len(bucket_data),
            "pct_of_total": len(bucket_data) / len(features) * 100,
        }
        
        for horizon in [5, 10, 20, 40]:
            stats[f"avg_max_up_{horizon}d"] = bucket_data[f"max_up_{horizon}d"].mean()
            stats[f"avg_max_down_{horizon}d"] = bucket_data[f"max_down_{horizon}d"].mean()
            stats[f"avg_range_{horizon}d"] = bucket_data[f"range_{horizon}d"].mean()
            stats[f"median_range_{horizon}d"] = bucket_data[f"range_{horizon}d"].median()
        
        results[label] = stats
    
    return results


def analyze_combined(features: pd.DataFrame,
                    forward_returns: pd.DataFrame) -> dict:
    """Analyze combined sigma position and velocity percentile."""
    
    results = {}
    
    # Define conditions
    conditions = [
        ("Extreme dislocation + Low velocity", 
         (features["sigma_position"].abs() > 2) & (features["velocity_percentile"] < 0.25)),
        ("Extreme dislocation + High velocity",
         (features["sigma_position"].abs() > 2) & (features["velocity_percentile"] > 0.75)),
        ("Normal range + Low velocity",
         (features["sigma_position"].abs() <= 2) & (features["velocity_percentile"] < 0.25)),
        ("Normal range + High velocity",
         (features["sigma_position"].abs() <= 2) & (features["velocity_percentile"] > 0.75)),
    ]
    
    for label, mask in conditions:
        bucket_data = features[mask].copy()
        
        if len(bucket_data) == 0:
            continue
        
        # Merge with forward returns
        bucket_data = bucket_data.join(forward_returns)
        
        # Compute statistics
        stats = {
            "count": len(bucket_data),
            "pct_of_total": len(bucket_data) / len(features) * 100,
        }
        
        for horizon in [5, 10, 20, 40]:
            stats[f"avg_max_up_{horizon}d"] = bucket_data[f"max_up_{horizon}d"].mean()
            stats[f"avg_max_down_{horizon}d"] = bucket_data[f"max_down_{horizon}d"].mean()
            stats[f"avg_range_{horizon}d"] = bucket_data[f"range_{horizon}d"].mean()
        
        results[label] = stats
    
    return results


def main():
    """Run analysis."""
    
    print("\n" + "="*70)
    print("OSCILLATOR SIGMA & VELOCITY ANALYSIS")
    print("="*70 + "\n")
    
    # Fetch data
    tickers = ["SPY", "QQQ", "AAPL", "MSFT", "NVDA"]
    
    all_results = {}
    
    for ticker in tickers:
        print(f"\nAnalyzing {ticker}...")
        
        # Fetch data
        data = yf.download(
            ticker,
            start="2022-01-01",
            end="2024-12-31",
            interval="1d",
            auto_adjust=True,
            progress=False,
        )
        
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)
        
        data = data.dropna(subset=["Close"])
        
        # Compute features
        features = compute_oscillator_features(data)
        
        # Compute forward returns
        forward_returns = compute_forward_returns(data, horizons=[5, 10, 20, 40])
        
        # Analyze sigma buckets
        sigma_results = analyze_sigma_buckets(features, forward_returns)
        
        # Analyze velocity percentiles
        velocity_results = analyze_velocity_percentiles(features, forward_returns)
        
        # Analyze combined
        combined_results = analyze_combined(features, forward_returns)
        
        all_results[ticker] = {
            "sigma_buckets": sigma_results,
            "velocity_percentiles": velocity_results,
            "combined": combined_results,
        }
    
    # Print results
    print("\n" + "="*70)
    print("RESULTS BY TICKER")
    print("="*70 + "\n")
    
    for ticker, results in all_results.items():
        print(f"\n{'='*70}")
        print(f"{ticker}")
        print(f"{'='*70}\n")
        
        # Sigma buckets
        print("1. By Sigma Position:")
        print("-" * 70)
        print(f"{'Bucket':<30} {'Count':<8} {'%':<6} {'Avg Up 20d':<12} {'Avg Down 20d':<14} {'Avg Range 20d':<14}")
        print("-" * 70)
        
        for label, stats in results["sigma_buckets"].items():
            print(f"{label:<30} {stats['count']:<8} {stats['pct_of_total']:>5.1f}% "
                  f"{stats['avg_max_up_20d']:>10.2f}% "
                  f"{stats['avg_max_down_20d']:>12.2f}% "
                  f"{stats['avg_range_20d']:>12.2f}%")
        
        # Velocity percentiles
        print("\n\n2. By Velocity Percentile:")
        print("-" * 70)
        print(f"{'Condition':<30} {'Count':<8} {'%':<6} {'Avg Up 20d':<12} {'Avg Down 20d':<14} {'Avg Range 20d':<14}")
        print("-" * 70)
        
        for label, stats in results["velocity_percentiles"].items():
            print(f"{label:<30} {stats['count']:<8} {stats['pct_of_total']:>5.1f}% "
                  f"{stats['avg_max_up_20d']:>10.2f}% "
                  f"{stats['avg_max_down_20d']:>12.2f}% "
                  f"{stats['avg_range_20d']:>12.2f}%")
        
        # Combined
        print("\n\n3. Combined (Sigma + Velocity):")
        print("-" * 70)
        print(f"{'Condition':<40} {'Count':<8} {'%':<6} {'Avg Up 20d':<12} {'Avg Down 20d':<14} {'Avg Range 20d':<14}")
        print("-" * 70)
        
        for label, stats in results["combined"].items():
            print(f"{label:<40} {stats['count']:<8} {stats['pct_of_total']:>5.1f}% "
                  f"{stats['avg_max_up_20d']:>10.2f}% "
                  f"{stats['avg_max_down_20d']:>12.2f}% "
                  f"{stats['avg_range_20d']:>12.2f}%")
    
    # Aggregate results
    print("\n\n" + "="*70)
    print("AGGREGATE RESULTS (All Tickers)")
    print("="*70 + "\n")
    
    # Aggregate sigma buckets
    print("1. Aggregate by Sigma Position:")
    print("-" * 70)
    print(f"{'Bucket':<30} {'Count':<8} {'Avg Up 20d':<12} {'Avg Down 20d':<14} {'Avg Range 20d':<14}")
    print("-" * 70)
    
    # Combine all sigma bucket results
    all_sigma = {}
    for ticker, results in all_results.items():
        for label, stats in results["sigma_buckets"].items():
            if label not in all_sigma:
                all_sigma[label] = {"count": 0, "up_sum": 0, "down_sum": 0, "range_sum": 0}
            
            all_sigma[label]["count"] += stats["count"]
            all_sigma[label]["up_sum"] += stats["avg_max_up_20d"] * stats["count"]
            all_sigma[label]["down_sum"] += stats["avg_max_down_20d"] * stats["count"]
            all_sigma[label]["range_sum"] += stats["avg_range_20d"] * stats["count"]
    
    for label, agg in all_sigma.items():
        if agg["count"] > 0:
            avg_up = agg["up_sum"] / agg["count"]
            avg_down = agg["down_sum"] / agg["count"]
            avg_range = agg["range_sum"] / agg["count"]
            
            print(f"{label:<30} {agg['count']:<8} {avg_up:>10.2f}% {avg_down:>12.2f}% {avg_range:>12.2f}%")
    
    # Aggregate velocity percentiles
    print("\n\n2. Aggregate by Velocity Percentile:")
    print("-" * 70)
    print(f"{'Condition':<30} {'Count':<8} {'Avg Up 20d':<12} {'Avg Down 20d':<14} {'Avg Range 20d':<14}")
    print("-" * 70)
    
    all_velocity = {}
    for ticker, results in all_results.items():
        for label, stats in results["velocity_percentiles"].items():
            if label not in all_velocity:
                all_velocity[label] = {"count": 0, "up_sum": 0, "down_sum": 0, "range_sum": 0}
            
            all_velocity[label]["count"] += stats["count"]
            all_velocity[label]["up_sum"] += stats["avg_max_up_20d"] * stats["count"]
            all_velocity[label]["down_sum"] += stats["avg_max_down_20d"] * stats["count"]
            all_velocity[label]["range_sum"] += stats["avg_range_20d"] * stats["count"]
    
    for label, agg in all_velocity.items():
        if agg["count"] > 0:
            avg_up = agg["up_sum"] / agg["count"]
            avg_down = agg["down_sum"] / agg["count"]
            avg_range = agg["range_sum"] / agg["count"]
            
            print(f"{label:<30} {agg['count']:<8} {avg_up:>10.2f}% {avg_down:>12.2f}% {avg_range:>12.2f}%")
    
    # Save results
    output_file = Path("data/sigma_velocity_analysis.json")
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_file, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    
    print(f"\n\nResults saved to: {output_file}\n")


if __name__ == "__main__":
    main()