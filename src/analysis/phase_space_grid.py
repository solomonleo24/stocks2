"""
Phase Space Grid Analysis
==========================

Creates a 2D grid showing stock price evolution based on:
- X-axis: Position sigma (-3σ to +3σ)
- Y-axis: Velocity sigma (-3σ to +3σ)

Each cell shows the average max % change in the next 20 days.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.analysis.sigma_velocity_analysis import compute_oscillator_features


def create_phase_space_grid(data: pd.DataFrame) -> dict:
    """Create phase space grid of position sigma vs velocity sigma."""
    
    features = compute_oscillator_features(data)
    close = data["Close"]
    
    # Compute velocity in sigma units
    velocity_sigma = features["velocity"] / features["velocity"].rolling(252, min_periods=126).std()
    
    # Define bins
    position_bins = [-3, -2, -1, 0, 1, 2, 3, np.inf]
    velocity_bins = [-3, -2, -1, 0, 1, 2, 3, np.inf]
    
    position_labels = ["<-3σ", "-3σ to -2σ", "-2σ to -1σ", "-1σ to 0σ", 
                       "0σ to 1σ", "1σ to 2σ", "2σ to 3σ", ">3σ"]
    velocity_labels = ["<-3σ", "-3σ to -2σ", "-2σ to -1σ", "-1σ to 0σ", 
                       "0σ to 1σ", "1σ to 2σ", "2σ to 3σ", ">3σ"]
    
    # Create grid
    grid = {}
    
    for i, (pos_lower, pos_upper) in enumerate(zip(position_bins[:-1], position_bins[1:])):
        for j, (vel_lower, vel_upper) in enumerate(zip(velocity_bins[:-1], velocity_bins[1:])):
            
            # Filter data
            if pos_upper == np.inf:
                pos_mask = features["sigma_position"] > pos_lower
            else:
                pos_mask = (features["sigma_position"] >= pos_lower) & (features["sigma_position"] < pos_upper)
            
            if vel_upper == np.inf:
                vel_mask = velocity_sigma > vel_lower
            else:
                vel_mask = (velocity_sigma >= vel_lower) & (velocity_sigma < vel_upper)
            
            mask = pos_mask & vel_mask
            
            if mask.sum() < 5:  # Skip cells with too few samples
                continue
            
            # Compute forward returns
            cell_data = features[mask].copy()
            cell_returns = close[mask]
            
            # Max % change in next 20 days
            future_20d = cell_returns.shift(-20) / cell_returns - 1
            max_up_20d = (cell_returns.rolling(20).max().shift(-20) / cell_returns - 1) * 100
            max_down_20d = (cell_returns.rolling(20).min().shift(-20) / cell_returns - 1) * 100
            
            grid[f"{position_labels[i]}|{velocity_labels[j]}"] = {
                "position": position_labels[i],
                "velocity": velocity_labels[j],
                "count": int(mask.sum()),
                "avg_return_20d": float(future_20d.mean() * 100),
                "avg_max_up_20d": float(max_up_20d.mean()),
                "avg_max_down_20d": float(max_down_20d.mean()),
                "avg_range_20d": float((max_up_20d.abs() + max_down_20d.abs()).mean()),
            }
    
    return grid


def print_phase_space_grid(grid: dict, title: str):
    """Print phase space grid in readable format."""
    
    print(f"\n{'='*100}")
    print(f"{title}")
    print(f"{'='*100}\n")
    
    # Position sigma rows, velocity sigma columns
    position_labels = ["<-3σ", "-3σ to -2σ", "-2σ to -1σ", "-1σ to 0σ", 
                       "0σ to 1σ", "1σ to 2σ", "2σ to 3σ", ">3σ"]
    velocity_labels = ["<-3σ", "-3σ to -2σ", "-2σ to -1σ", "-1σ to 0σ", 
                       "0σ to 1σ", "1σ to 2σ", "2σ to 3σ", ">3σ"]
    
    print("AVG MAX UP % (20-day horizon)")
    print("-" * 100)
    print(f"{'Position \\ Velocity':<20}", end="")
    for vel_label in velocity_labels:
        print(f"{vel_label:<10}", end="")
    print()
    print("-" * 100)
    
    for pos_label in position_labels:
        print(f"{pos_label:<20}", end="")
        for vel_label in velocity_labels:
            key = f"{pos_label}|{vel_label}"
            if key in grid:
                value = grid[key]["avg_max_up_20d"]
                print(f"{value:>9.2f}%", end="")
            else:
                print(f"{'N/A':>10}", end="")
        print()
    
    print("\n\nAVG MAX DOWN % (20-day horizon)")
    print("-" * 100)
    print(f"{'Position \\ Velocity':<20}", end="")
    for vel_label in velocity_labels:
        print(f"{vel_label:<10}", end="")
    print()
    print("-" * 100)
    
    for pos_label in position_labels:
        print(f"{pos_label:<20}", end="")
        for vel_label in velocity_labels:
            key = f"{pos_label}|{vel_label}"
            if key in grid:
                value = grid[key]["avg_max_down_20d"]
                print(f"{value:>9.2f}%", end="")
            else:
                print(f"{'N/A':>10}", end="")
        print()
    
    print("\n\nAVG RANGE % (20-day horizon)")
    print("-" * 100)
    print(f"{'Position \\ Velocity':<20}", end="")
    for vel_label in velocity_labels:
        print(f"{vel_label:<10}", end="")
    print()
    print("-" * 100)
    
    for pos_label in position_labels:
        print(f"{pos_label:<20}", end="")
        for vel_label in velocity_labels:
            key = f"{pos_label}|{vel_label}"
            if key in grid:
                value = grid[key]["avg_range_20d"]
                print(f"{value:>9.2f}%", end="")
            else:
                print(f"{'N/A':>10}", end="")
        print()
    
    print("\n\nSAMPLE COUNTS")
    print("-" * 100)
    print(f"{'Position \\ Velocity':<20}", end="")
    for vel_label in velocity_labels:
        print(f"{vel_label:<10}", end="")
    print()
    print("-" * 100)
    
    for pos_label in position_labels:
        print(f"{pos_label:<20}", end="")
        for vel_label in velocity_labels:
            key = f"{pos_label}|{vel_label}"
            if key in grid:
                count = grid[key]["count"]
                print(f"{count:>10}", end="")
            else:
                print(f"{'N/A':>10}", end="")
        print()


def main():
    """Create phase space grids for all tickers."""
    
    print("\n" + "="*100)
    print("PHASE SPACE GRID: POSITION SIGMA vs VELOCITY SIGMA")
    print("="*100 + "\n")
    
    # Fetch data
    tickers = ["SPY", "QQQ", "AAPL", "MSFT", "NVDA"]
    
    all_grids = {}
    
    for ticker in tickers:
        print(f"\nProcessing {ticker}...")
        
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
        
        # Create grid
        grid = create_phase_space_grid(data)
        all_grids[ticker] = grid
        
        # Print grid
        print_phase_space_grid(grid, f"{ticker} - PHASE SPACE GRID")
    
    # Save results
    output_file = Path("data/phase_space_grids.json")
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_file, "w") as f:
        json.dump(all_grids, f, indent=2, default=str)
    
    print(f"\n\nResults saved to: {output_file}\n")


if __name__ == "__main__":
    main()