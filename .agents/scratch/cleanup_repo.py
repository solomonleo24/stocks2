#!/usr/bin/env python
"""
Cleanup Script — Remove Test Files and Organize Repo

Removes temporary test files and scripts, keeping only production code.
"""

import os
import shutil
from pathlib import Path

# Files to remove (test scripts, logs, temporary reports)
TEST_FILES = [
    "run_etf_backtests.py",
    "run_etf_backtests_optimized.py",
    "run_etf_backtests_drift_preserved.py",
    "run_multi_ticker_backtest.py",
    "run_sized_strategy.py",
    "run_atr_strategy.py",
    "compare_bh_vs_strategy.py",
    "analyze_strategy_components.py",
    "test_enhanced_leaps.py",
]

LOG_FILES = [
    "backtest_results.log",
    "backtest_results_optimized.log",
    "backtest_results_drift_preserved.log",
    "multi_ticker_backtest.log",
    "sized_strategy_results.log",
    "atr_strategy_results.log",
    "atr_strategy_results_corrected.log",
    "bh_vs_strategy_comparison.log",
    "component_analysis.log",
    "enhanced_leaps_test.log",
    "tsla_leaps_test.log",
]

REPORT_FILES = [
    "ETF_REGIME_BACKTEST_REPORT.md",
    "MULTI_TICKER_BACKTEST_REPORT.md",
    "SIZED_STRATEGY_REPORT.md",
    "ATR_STRATEGY_REPORT.md",
    "BH_VS_STRATEGY_COMPARISON.md",
    "COMPONENT_ANALYSIS_REPORT.md",
    "ENHANCED_LEAPS_REPORT.md",
    "TSLA_LEAPS_ANALYSIS.md",
]

def cleanup_repo():
    """Remove test files, logs, and temporary reports."""
    repo_root = Path(__file__).parent
    
    removed = []
    errors = []
    
    # Remove test files
    for filename in TEST_FILES:
        filepath = repo_root / filename
        if filepath.exists():
            try:
                filepath.unlink()
                removed.append(filename)
            except Exception as e:
                errors.append(f"Error removing {filename}: {e}")
    
    # Remove log files
    for filename in LOG_FILES:
        filepath = repo_root / filename
        if filepath.exists():
            try:
                filepath.unlink()
                removed.append(filename)
            except Exception as e:
                errors.append(f"Error removing {filename}: {e}")
    
    # Remove report files
    for filename in REPORT_FILES:
        filepath = repo_root / filename
        if filepath.exists():
            try:
                filepath.unlink()
                removed.append(filename)
            except Exception as e:
                errors.append(f"Error removing {filename}: {e}")
    
    # Print summary
    print("="*80)
    print("CLEANUP SUMMARY")
    print("="*80)
    print(f"\nRemoved {len(removed)} files:")
    for filename in sorted(removed):
        print(f"  ✓ {filename}")
    
    if errors:
        print(f"\nErrors ({len(errors)}):")
        for error in errors:
            print(f"  ✗ {error}")
    
    print("\n" + "="*80)
    print("Cleanup complete!")
    print("="*80)

if __name__ == "__main__":
    cleanup_repo()
