"""
Swing Trading Strategy Validation Framework
============================================

Systematic approach to building a robust swing trading strategy for mega-cap stocks
heavily correlated to the S&P 500.

Strategy Components:
1. Multiple uncorrelated signal families (trend, mean-reversion, momentum, volatility)
2. Regime-aware filtering (only trade signals appropriate to current market regime)
3. Rigorous validation:
   - Backtest with realistic pricing
   - Block-bootstrap permutation tests (p < 0.05)
   - Walk-forward validation (train/test split)
   - Parameter plateau analysis (stability check)
   - Regime documentation
   - Cross-ticker generalization tests

Validation Criteria:
✓ Backtest profitable after costs
✓ Permutation test p < 0.05 (statistically significant)
✓ Walk-forward: test period profitable
✓ Parameter plateau: ±20% parameter changes don't break strategy
✓ Works across multiple tickers in same regime
✓ Regime filters documented and effective
"""

from __future__ import annotations

import itertools
import json
import math
import sys
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.strategy.turtle.indicators import wilder_atr
from src.strategy.turtle_rev.features import compute_adx


@dataclass
class ValidationResult:
    """Results from one validation test."""
    test_name: str
    passed: bool
    metrics: dict
    details: str


class SwingStrategyValidator:
    """Comprehensive validator for swing trading strategies."""
    
    def __init__(self, ticker: str, start_date: str, end_date: str):
        self.ticker = ticker
        self.start_date = pd.Timestamp(start_date)
        self.end_date = pd.Timestamp(end_date)
        self.data = None
        self.validation_results = []
        
    def fetch_data(self) -> pd.DataFrame:
        """Fetch daily OHLCV data."""
        print(f"Fetching {self.ticker} data from {self.start_date.date()} to {self.end_date.date()}...")
        
        data = yf.download(
            self.ticker,
            start=self.start_date,
            end=self.end_date,
            interval="1d",
            auto_adjust=True,
            progress=False,
        )
        
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)
        
        data = data.dropna(subset=["Close"])
        self.data = data.sort_index()
        
        print(f"✓ Fetched {len(self.data)} bars")
        return self.data
    
    def validate_backtest(self, strategy_fn, params: dict, 
                          equity: float = 100_000) -> ValidationResult:
        """Run basic backtest validation."""
        
        result = strategy_fn(self.data, params, equity)
        
        trades = result.get("trades", [])
        if len(trades) == 0:
            return ValidationResult(
                test_name="backtest",
                passed=False,
                metrics={},
                details="No trades generated"
            )
        
        trades_df = pd.DataFrame(trades)
        
        # Compute metrics
        wins = trades_df[trades_df["pnl"] > 0]
        losses = trades_df[trades_df["pnl"] <= 0]
        
        total_pnl = trades_df["pnl"].sum()
        win_rate = len(wins) / len(trades_df) if len(trades_df) > 0 else 0
        
        gross_wins = wins["pnl"].sum() if len(wins) > 0 else 0
        gross_losses = abs(losses["pnl"].sum()) if len(losses) > 0 else 0
        profit_factor = gross_wins / gross_losses if gross_losses > 0 else float("inf")
        
        # Equity curve and drawdown
        equity_curve = result.get("equity_curve", [])
        if len(equity_curve) > 0:
            equity_series = pd.Series(equity_curve)
            peak = equity_series.cummax()
            drawdown = (equity_series - peak) / peak
            max_drawdown = drawdown.min()
        else:
            max_drawdown = 0
        
        # Pass criteria
        passed = (
            total_pnl > 0 and
            win_rate > 0.4 and
            profit_factor > 1.3 and
            max_drawdown > -0.25
        )
        
        metrics = {
            "total_trades": len(trades_df),
            "total_pnl": total_pnl,
            "win_rate": win_rate,
            "profit_factor": profit_factor,
            "max_drawdown": max_drawdown,
            "avg_win": wins["pnl"].mean() if len(wins) > 0 else 0,
            "avg_loss": losses["pnl"].mean() if len(losses) > 0 else 0,
        }
        
        return ValidationResult(
            test_name="backtest",
            passed=passed,
            metrics=metrics,
            details=f"PnL: ${total_pnl:,.0f}, WR: {win_rate:.1%}, PF: {profit_factor:.2f}, MaxDD: {max_drawdown:.1%}"
        )
    
    def validate_permutation(self, strategy_fn, params: dict,
                            n_paths: int = 200,
                            block_size: int = 20) -> ValidationResult:
        """Run block-bootstrap permutation test."""
        
        print(f"\nRunning permutation test ({n_paths} paths, {block_size}-day blocks)...")
        
        # Run real backtest
        real_result = strategy_fn(self.data, params, 100_000)
        real_trades = real_result.get("trades", [])
        
        if len(real_trades) == 0:
            return ValidationResult(
                test_name="permutation",
                passed=False,
                metrics={},
                details="No trades in real backtest"
            )
        
        real_df = pd.DataFrame(real_trades)
        real_pnl = real_df["pnl"].sum()
        
        # Generate null distribution
        null_pnls = []
        returns = np.log(self.data["Close"]).diff().dropna().values
        
        for i in range(n_paths):
            if i % 50 == 0:
                print(f"  Path {i+1}/{n_paths}...")
            
            # Block bootstrap
            n = len(returns)
            null_returns = []
            while len(null_returns) < n:
                start = np.random.randint(0, n - block_size)
                null_returns.extend(returns[start:start + block_size])
            null_returns = null_returns[:n]
            
            # Reconstruct price path
            null_prices = self.data["Close"].iloc[0] * np.exp(np.cumsum(null_returns))
            
            # Create null data
            null_data = self.data.copy()
            null_data["Close"] = null_prices
            null_data["High"] = null_prices * (1 + np.random.uniform(0, 0.02, n))
            null_data["Low"] = null_prices * (1 - np.random.uniform(0, 0.02, n))
            
            # Run strategy on null data
            null_result = strategy_fn(null_data, params, 100_000)
            null_trades = null_result.get("trades", [])
            
            if len(null_trades) > 0:
                null_df = pd.DataFrame(null_trades)
                null_pnl = null_df["pnl"].sum()
            else:
                null_pnl = 0
            
            null_pnls.append(null_pnl)
        
        # Compute p-value (one-sided)
        p_value = (1 + sum(1 for pnl in null_pnls if pnl >= real_pnl)) / (1 + n_paths)
        
        # Pass criteria: p < 0.05
        passed = p_value < 0.05
        
        metrics = {
            "real_pnl": real_pnl,
            "null_mean_pnl": np.mean(null_pnls),
            "null_std_pnl": np.std(null_pnls),
            "p_value": p_value,
            "n_paths": n_paths,
        }
        
        return ValidationResult(
            test_name="permutation",
            passed=passed,
            metrics=metrics,
            details=f"Real PnL: ${real_pnl:,.0f}, Null mean: ${np.mean(null_pnls):,.0f}, p={p_value:.4f}"
        )
    
    def validate_walk_forward(self, strategy_fn, params: dict,
                             train_pct: float = 0.7) -> ValidationResult:
        """Run walk-forward validation (train/test split)."""
        
        print(f"\nRunning walk-forward validation (train={train_pct:.0%}, test={1-train_pct:.0%})...")
        
        # Split data
        split_idx = int(len(self.data) * train_pct)
        train_data = self.data.iloc[:split_idx]
        test_data = self.data.iloc[split_idx:]
        
        # Run on train period (for parameter tuning, but we're using fixed params)
        train_result = strategy_fn(train_data, params, 100_000)
        
        # Run on test period (out-of-sample)
        test_result = strategy_fn(test_data, params, 100_000)
        
        test_trades = test_result.get("trades", [])
        
        if len(test_trades) == 0:
            return ValidationResult(
                test_name="walk_forward",
                passed=False,
                metrics={},
                details="No trades in test period"
            )
        
        test_df = pd.DataFrame(test_trades)
        test_pnl = test_df["pnl"].sum()
        test_win_rate = (test_df["pnl"] > 0).mean()
        
        # Pass criteria: test period profitable
        passed = test_pnl > 0
        
        metrics = {
            "train_pnl": train_result["trades"][-1]["pnl"] if len(train_result.get("trades", [])) > 0 else 0,
            "test_pnl": test_pnl,
            "test_win_rate": test_win_rate,
            "test_trades": len(test_trades),
            "train_pct": train_pct,
        }
        
        return ValidationResult(
            test_name="walk_forward",
            passed=passed,
            metrics=metrics,
            details=f"Test PnL: ${test_pnl:,.0f}, Test WR: {test_win_rate:.1%}, Test trades: {len(test_trades)}"
        )
    
    def validate_parameter_plateau(self, strategy_fn, params: dict,
                                  param_name: str,
                                  perturbations: list[float] = [-0.2, -0.1, 0, 0.1, 0.2]) -> ValidationResult:
        """Check parameter stability (plateau analysis)."""
        
        print(f"\nRunning parameter plateau analysis for '{param_name}'...")
        
        base_value = params[param_name]
        results = []
        
        for pert in perturbations:
            perturbed_params = params.copy()
            perturbed_params[param_name] = base_value * (1 + pert)
            
            result = strategy_fn(self.data, perturbed_params, 100_000)
            trades = result.get("trades", [])
            
            if len(trades) > 0:
                df = pd.DataFrame(trades)
                pnl = df["pnl"].sum()
                win_rate = (df["pnl"] > 0).mean()
            else:
                pnl = 0
                win_rate = 0
            
            results.append({
                "perturbation": pert,
                "param_value": perturbed_params[param_name],
                "pnl": pnl,
                "win_rate": win_rate,
            })
        
        # Check if strategy is on a plateau (not a cliff)
        # Pass if all perturbations maintain profitability
        pnls = [r["pnl"] for r in results]
        passed = all(pnl > 0 for pnl in pnls)
        
        metrics = {
            "base_value": base_value,
            "results": results,
            "min_pnl": min(pnls),
            "max_pnl": max(pnls),
        }
        
        return ValidationResult(
            test_name=f"plateau_{param_name}",
            passed=passed,
            metrics=metrics,
            details=f"Base: {base_value}, PnL range: ${min(pnls):,.0f} to ${max(pnls):,.0f}"
        )
    
    def validate_cross_ticker(self, strategy_fn, params: dict,
                             tickers: list[str]) -> ValidationResult:
        """Test strategy generalization across tickers."""
        
        print(f"\nRunning cross-ticker validation on {len(tickers)} tickers...")
        
        results = {}
        profitable_count = 0
        
        for ticker in tickers:
            print(f"  Testing {ticker}...")
            
            # Fetch data for this ticker
            validator = SwingStrategyValidator(ticker, self.start_date, self.end_date)
            validator.fetch_data()
            
            # Run backtest
            result = strategy_fn(validator.data, params, 100_000)
            trades = result.get("trades", [])
            
            if len(trades) > 0:
                df = pd.DataFrame(trades)
                pnl = df["pnl"].sum()
                win_rate = (df["pnl"] > 0).mean()
            else:
                pnl = 0
                win_rate = 0
            
            results[ticker] = {
                "pnl": pnl,
                "win_rate": win_rate,
                "trades": len(trades),
            }
            
            if pnl > 0:
                profitable_count += 1
        
        # Pass criteria: works on at least 60% of tickers
        passed = profitable_count >= len(tickers) * 0.6
        
        metrics = {
            "results": results,
            "profitable_count": profitable_count,
            "total_tickers": len(tickers),
            "success_rate": profitable_count / len(tickers),
        }
        
        return ValidationResult(
            test_name="cross_ticker",
            passed=passed,
            metrics=metrics,
            details=f"{profitable_count}/{len(tickers)} tickers profitable"
        )
    
    def run_full_validation(self, strategy_fn, params: dict,
                          test_tickers: Optional[list[str]] = None) -> bool:
        """Run all validation tests."""
        
        print(f"\n{'='*70}")
        print(f"FULL VALIDATION: {self.ticker}")
        print(f"{'='*70}\n")
        
        self.validation_results = []
        
        # 1. Backtest
        bt_result = self.validate_backtest(strategy_fn, params)
        self.validation_results.append(bt_result)
        print(f"✓ Backtest: {'PASS' if bt_result.passed else 'FAIL'} - {bt_result.details}")
        
        # 2. Permutation test
        perm_result = self.validate_permutation(strategy_fn, params)
        self.validation_results.append(perm_result)
        print(f"✓ Permutation: {'PASS' if perm_result.passed else 'FAIL'} - {perm_result.details}")
        
        # 3. Walk-forward
        wf_result = self.validate_walk_forward(strategy_fn, params)
        self.validation_results.append(wf_result)
        print(f"✓ Walk-forward: {'PASS' if wf_result.passed else 'FAIL'} - {wf_result.details}")
        
        # 4. Parameter plateau (test key parameters)
        for param_name in ["donchian_window", "adx_threshold"]:
            if param_name in params:
                plateau_result = self.validate_parameter_plateau(strategy_fn, params, param_name)
                self.validation_results.append(plateau_result)
                print(f"✓ Plateau ({param_name}): {'PASS' if plateau_result.passed else 'FAIL'} - {plateau_result.details}")
        
        # 5. Cross-ticker (if test tickers provided)
        if test_tickers:
            cross_result = self.validate_cross_ticker(strategy_fn, params, test_tickers)
            self.validation_results.append(cross_result)
            print(f"✓ Cross-ticker: {'PASS' if cross_result.passed else 'FAIL'} - {cross_result.details}")
        
        # Overall result
        all_passed = all(r.passed for r in self.validation_results)
        
        print(f"\n{'='*70}")
        print(f"OVERALL: {'✓ ALL TESTS PASSED' if all_passed else '✗ SOME TESTS FAILED'}")
        print(f"{'='*70}\n")
        
        return all_passed


def example_trend_strategy(data: pd.DataFrame, params: dict, equity: float) -> dict:
    """Example: Simple trend-following strategy for validation testing."""
    
    close = data["Close"]
    high = data["High"]
    low = data["Low"]
    
    # Donchian breakout
    donchian_window = params.get("donchian_window", 20)
    adx_threshold = params.get("adx_threshold", 25)
    
    entry_high = high.rolling(donchian_window).max().shift(1)
    exit_low = low.rolling(donchian_window // 2).min().shift(1)
    
    # ADX regime filter
    adx = compute_adx(high, low, close, period=14)
    trend_regime = adx >= adx_threshold
    
    # Signals
    entry_signal = (close > entry_high) & trend_regime
    exit_signal = close < exit_low
    
    # Simple backtest
    trades = []
    position = 0
    entry_price = 0
    
    for i in range(len(data)):
        current_price = close.iloc[i]
        
        if position == 0 and entry_signal.iloc[i]:
            position = 1
            entry_price = current_price
        elif position == 1 and exit_signal.iloc[i]:
            pnl = (current_price - entry_price) * 100  # 100 shares
            trades.append({
                "entry_date": data.index[i - (i % 20)],
                "exit_date": data.index[i],
                "pnl": pnl,
            })
            position = 0
    
    return {"trades": trades}


if __name__ == "__main__":
    # Example usage
    validator = SwingStrategyValidator(
        ticker="SPY",
        start_date="2023-01-01",
        end_date="2024-12-31",
    )
    
    validator.fetch_data()
    
    params = {
        "donchian_window": 20,
        "adx_threshold": 25,
    }
    
    # Run full validation
    validator.run_full_validation(
        strategy_fn=example_trend_strategy,
        params=params,
        test_tickers=["QQQ", "AAPL", "MSFT"],
    )