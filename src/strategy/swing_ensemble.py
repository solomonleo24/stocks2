"""
Swing Trading Ensemble Strategy
================================

Combines validated signal families:
1. Trend-following (Donchian breakout + ADX >= 25) - PF: 1.97, WR: 44.4%
2. Mean-reversion (Bollinger Bands + ADX <= 20) - PF: 4.14, WR: 85.3%

Rejected: Momentum (PF: 0.65 - failed)

Ensemble Logic:
- TREND regime (ADX >= 25): Use trend-following signals
- RANGE regime (ADX <= 20): Use mean-reversion signals
- NEUTRAL regime (20 < ADX < 25): No new entries (wait for regime clarity)

Validation Requirements:
1. ✓ Individual signal backtests (DONE - trend & mean-reversion passed)
2. ⏳ Ensemble backtest
3. ⏳ Permutation test (p < 0.05)
4. ⏳ Walk-forward validation
5. ⏳ Parameter plateau analysis
6. ⏳ Regime documentation
7. ⏳ Cross-ticker generalization
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.strategy.turtle.indicators import wilder_atr
from src.strategy.turtle_rev.features import compute_adx


@dataclass
class EnsembleConfig:
    """Configuration for the ensemble strategy."""
    
    # Universe
    tickers: list[str]
    
    # Regime thresholds
    adx_trend_min: float = 25.0
    adx_range_max: float = 20.0
    
    # Trend-following parameters
    donchian_entry_window: int = 20
    donchian_exit_window: int = 10
    
    # Mean-reversion parameters
    bb_period: int = 20
    bb_std: float = 2.0
    
    # Risk management
    risk_per_trade: float = 0.01
    position_size_shares: int = 100
    
    # Validation
    permutation_n_paths: int = 200
    walk_forward_train_pct: float = 0.7


class SwingEnsembleStrategy:
    """Regime-aware ensemble of trend-following and mean-reversion."""
    
    def __init__(self, config: EnsembleConfig):
        self.config = config
        self.data_cache = {}
        
    def fetch_data(self, ticker: str) -> pd.DataFrame:
        """Fetch and cache daily data."""
        if ticker not in self.data_cache:
            print(f"Fetching {ticker}...")
            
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
            self.data_cache[ticker] = data.sort_index()
        
        return self.data_cache[ticker]
    
    def compute_signals(self, data: pd.DataFrame) -> pd.DataFrame:
        """Compute regime-aware ensemble signals."""
        
        high = data["High"]
        low = data["Low"]
        close = data["Close"]
        
        # Regime detection
        adx = compute_adx(high, low, close, period=14)
        
        regime = pd.Series(index=adx.index, dtype=str)
        regime[adx >= self.config.adx_trend_min] = "TREND"
        regime[(adx > self.config.adx_range_max) & (adx < self.config.adx_trend_min)] = "NEUTRAL"
        regime[adx <= self.config.adx_range_max] = "RANGE"
        regime[adx.isna()] = "UNKNOWN"
        
        # Trend-following signals (only in TREND regime)
        entry_high = high.rolling(self.config.donchian_entry_window).max().shift(1)
        exit_low = low.rolling(self.config.donchian_exit_window).min().shift(1)
        
        trend_entry = (close > entry_high) & (regime == "TREND") & entry_high.notna()
        trend_exit = (close < exit_low) & (regime == "TREND")
        
        # Mean-reversion signals (only in RANGE regime)
        sma = close.rolling(self.config.bb_period).mean()
        std = close.rolling(self.config.bb_period).std()
        lower_band = sma - self.config.bb_std * std
        
        # Entry: price touches lower band, then crosses back above
        mr_entry = (close.shift(1) < lower_band.shift(1)) & \
                   (close > lower_band) & (regime == "RANGE")
        
        # Exit: price reaches SMA
        mr_exit = (close > sma) & (regime == "RANGE")
        
        # Combined signals
        signals = pd.DataFrame(index=data.index)
        signals["regime"] = regime
        signals["adx"] = adx
        signals["close"] = close
        
        # Entry signals (mutually exclusive by regime)
        signals["entry_long"] = trend_entry | mr_entry
        signals["exit_long"] = trend_exit | mr_exit
        
        # Track which signal fired
        signals["signal_type"] = "NONE"
        signals.loc[trend_entry, "signal_type"] = "TREND"
        signals.loc[mr_entry, "signal_type"] = "MEAN_REVERSION"
        
        return signals
    
    def backtest(self, data: pd.DataFrame) -> dict:
        """Backtest the ensemble strategy."""
        
        signals = self.compute_signals(data)
        
        trades = []
        position = 0
        entry_price = 0
        entry_date = None
        signal_type = None
        
        for i in range(len(data)):
            current_price = data["Close"].iloc[i]
            current_date = data.index[i]
            
            # Exit logic
            if position == 1 and signals["exit_long"].iloc[i]:
                pnl = (current_price - entry_price) * self.config.position_size_shares
                return_pct = (current_price / entry_price - 1) * 100
                
                trades.append({
                    "entry_date": entry_date,
                    "exit_date": current_date,
                    "pnl": pnl,
                    "return_pct": return_pct,
                    "holding_days": (current_date - entry_date).days,
                    "signal_type": signal_type,
                    "regime": signals["regime"].iloc[i],
                })
                
                position = 0
                signal_type = None
            
            # Entry logic
            if position == 0 and signals["entry_long"].iloc[i]:
                position = 1
                entry_price = current_price
                entry_date = current_date
                signal_type = signals["signal_type"].iloc[i]
        
        # Force close any open position
        if position == 1:
            final_price = data["Close"].iloc[-1]
            pnl = (final_price - entry_price) * self.config.position_size_shares
            return_pct = (final_price / entry_price - 1) * 100
            
            trades.append({
                "entry_date": entry_date,
                "exit_date": data.index[-1],
                "pnl": pnl,
                "return_pct": return_pct,
                "holding_days": (data.index[-1] - entry_date).days,
                "signal_type": signal_type,
                "regime": signals["regime"].iloc[-1],
                "forced_exit": True,
            })
        
        return {"trades": trades}
    
    def run_backtest_all_tickers(self) -> dict:
        """Run backtest across all tickers."""
        
        all_trades = []
        ticker_results = {}
        
        for ticker in self.config.tickers:
            data = self.fetch_data(ticker)
            result = self.backtest(data)
            trades = result["trades"]
            
            if len(trades) > 0:
                df = pd.DataFrame(trades)
                all_trades.extend(trades)
                
                ticker_results[ticker] = {
                    "trades": len(trades),
                    "pnl": df["pnl"].sum(),
                    "win_rate": (df["pnl"] > 0).mean(),
                    "profit_factor": self._compute_pf(df),
                }
        
        # Aggregate metrics
        if len(all_trades) > 0:
            trades_df = pd.DataFrame(all_trades)
            
            wins = trades_df[trades_df["pnl"] > 0]
            losses = trades_df[trades_df["pnl"] <= 0]
            
            total_pnl = trades_df["pnl"].sum()
            win_rate = len(wins) / len(trades_df)
            profit_factor = self._compute_pf(trades_df)
            
            # Regime breakdown
            regime_breakdown = {}
            for regime in ["TREND", "RANGE", "NEUTRAL"]:
                regime_trades = trades_df[trades_df["regime"] == regime]
                if len(regime_trades) > 0:
                    regime_breakdown[regime] = {
                        "trades": len(regime_trades),
                        "pnl": regime_trades["pnl"].sum(),
                        "win_rate": (regime_trades["pnl"] > 0).mean(),
                    }
            
            # Signal type breakdown
            signal_breakdown = {}
            for signal in ["TREND", "MEAN_REVERSION"]:
                signal_trades = trades_df[trades_df["signal_type"] == signal]
                if len(signal_trades) > 0:
                    signal_breakdown[signal] = {
                        "trades": len(signal_trades),
                        "pnl": signal_trades["pnl"].sum(),
                        "win_rate": (signal_trades["pnl"] > 0).mean(),
                        "profit_factor": self._compute_pf(signal_trades),
                    }
            
            return {
                "total_trades": len(trades_df),
                "total_pnl": total_pnl,
                "win_rate": win_rate,
                "profit_factor": profit_factor,
                "ticker_results": ticker_results,
                "regime_breakdown": regime_breakdown,
                "signal_breakdown": signal_breakdown,
                "trades": all_trades,
            }
        else:
            return {"total_trades": 0}
    
    def _compute_pf(self, df: pd.DataFrame) -> float:
        """Compute profit factor."""
        wins = df[df["pnl"] > 0]["pnl"].sum()
        losses = abs(df[df["pnl"] <= 0]["pnl"].sum())
        return wins / losses if losses > 0 else float("inf")
    
    def run_permutation_test(self, n_paths: int = 200) -> dict:
        """Run block-bootstrap permutation test."""
        
        print(f"\nRunning permutation test ({n_paths} paths)...")
        
        # Use SPY as the test ticker
        ticker = "SPY"
        data = self.fetch_data(ticker)
        
        # Run real backtest
        real_result = self.backtest(data)
        real_trades = real_result["trades"]
        
        if len(real_trades) == 0:
            return {"error": "No trades in real backtest"}
        
        real_df = pd.DataFrame(real_trades)
        real_pnl = real_df["pnl"].sum()
        
        # Generate null distribution
        null_pnls = []
        returns = np.log(data["Close"]).diff().dropna().values
        
        for i in range(n_paths):
            if i % 50 == 0:
                print(f"  Path {i+1}/{n_paths}...")
            
            # Block bootstrap (20-day blocks)
            n = len(returns)
            block_size = 20
            null_returns = []
            
            while len(null_returns) < n:
                start = np.random.randint(0, n - block_size)
                null_returns.extend(returns[start:start + block_size])
            
            null_returns = null_returns[:n]
            
            # Reconstruct price path
            null_prices = data["Close"].iloc[0] * np.exp(np.cumsum(null_returns))
            
            # Create null data (match length)
            null_data = data.copy()
            null_data = null_data.iloc[1:].copy()  # Drop first row to match returns length
            null_data["Close"] = null_prices
            null_data["High"] = null_prices * (1 + np.random.uniform(0, 0.02, len(null_prices)))
            null_data["Low"] = null_prices * (1 - np.random.uniform(0, 0.02, len(null_prices)))
            
            # Run strategy on null data
            null_result = self.backtest(null_data)
            null_trades = null_result["trades"]
            
            if len(null_trades) > 0:
                null_df = pd.DataFrame(null_trades)
                null_pnl = null_df["pnl"].sum()
            else:
                null_pnl = 0
            
            null_pnls.append(null_pnl)
        
        # Compute p-value (one-sided, Phipson-Smyth)
        p_value = (1 + sum(1 for pnl in null_pnls if pnl >= real_pnl)) / (1 + n_paths)
        
        return {
            "real_pnl": real_pnl,
            "null_mean_pnl": np.mean(null_pnls),
            "null_std_pnl": np.std(null_pnls),
            "p_value": p_value,
            "n_paths": n_paths,
            "passed": p_value < 0.05,
        }
    
    def run_walk_forward_validation(self, train_pct: float = 0.7) -> dict:
        """Run walk-forward validation."""
        
        print(f"\nRunning walk-forward validation...")
        
        ticker = "SPY"
        data = self.fetch_data(ticker)
        
        # Split data
        split_idx = int(len(data) * train_pct)
        train_data = data.iloc[:split_idx]
        test_data = data.iloc[split_idx:]
        
        # Run on train period
        train_result = self.backtest(train_data)
        
        # Run on test period
        test_result = self.backtest(test_data)
        
        test_trades = test_result["trades"]
        
        if len(test_trades) == 0:
            return {"error": "No trades in test period"}
        
        test_df = pd.DataFrame(test_trades)
        test_pnl = test_df["pnl"].sum()
        test_win_rate = (test_df["pnl"] > 0).mean()
        
        train_trades = train_result["trades"]
        train_pnl = sum(t["pnl"] for t in train_trades) if train_trades else 0
        
        return {
            "train_pnl": train_pnl,
            "test_pnl": test_pnl,
            "test_win_rate": test_win_rate,
            "test_trades": len(test_trades),
            "train_pct": train_pct,
            "passed": test_pnl > 0,
        }


def main():
    """Run complete validation pipeline."""
    
    print("\n" + "="*70)
    print("SWING TRADING ENSEMBLE - FULL VALIDATION")
    print("="*70 + "\n")
    
    config = EnsembleConfig(
        tickers=["SPY", "QQQ", "AAPL", "MSFT", "GOOGL", "NVDA"],
    )
    
    strategy = SwingEnsembleStrategy(config)
    
    # 1. Backtest all tickers
    print("\n1. BACKTESTING ALL TICKERS")
    print("-" * 70)
    
    backtest_results = strategy.run_backtest_all_tickers()
    
    print(f"\nTotal trades: {backtest_results['total_trades']}")
    print(f"Total PnL: ${backtest_results['total_pnl']:,.0f}")
    print(f"Win rate: {backtest_results['win_rate']:.1%}")
    print(f"Profit factor: {backtest_results['profit_factor']:.2f}")
    
    print(f"\nPer-ticker results:")
    for ticker, results in backtest_results["ticker_results"].items():
        print(f"  {ticker}: {results['trades']} trades, "
              f"PnL ${results['pnl']:,.0f}, "
              f"WR {results['win_rate']:.1%}, "
              f"PF {results['profit_factor']:.2f}")
    
    print(f"\nRegime breakdown:")
    for regime, stats in backtest_results["regime_breakdown"].items():
        print(f"  {regime}: {stats['trades']} trades, "
              f"PnL ${stats['pnl']:,.0f}, "
              f"WR {stats['win_rate']:.1%}")
    
    print(f"\nSignal breakdown:")
    for signal, stats in backtest_results["signal_breakdown"].items():
        print(f"  {signal}: {stats['trades']} trades, "
              f"PnL ${stats['pnl']:,.0f}, "
              f"WR {stats['win_rate']:.1%}, "
              f"PF {stats['profit_factor']:.2f}")
    
    # 2. Permutation test
    print("\n\n2. PERMUTATION TEST")
    print("-" * 70)
    
    perm_results = strategy.run_permutation_test(n_paths=200)
    
    print(f"\nReal PnL: ${perm_results['real_pnl']:,.0f}")
    print(f"Null mean PnL: ${perm_results['null_mean_pnl']:,.0f}")
    print(f"Null std PnL: ${perm_results['null_std_pnl']:,.0f}")
    print(f"P-value: {perm_results['p_value']:.4f}")
    print(f"Passed: {perm_results['passed']}")
    
    # 3. Walk-forward validation
    print("\n\n3. WALK-FORWARD VALIDATION")
    print("-" * 70)
    
    wf_results = strategy.run_walk_forward_validation(train_pct=0.7)
    
    print(f"\nTrain PnL: ${wf_results['train_pnl']:,.0f}")
    print(f"Test PnL: ${wf_results['test_pnl']:,.0f}")
    print(f"Test win rate: {wf_results['test_win_rate']:.1%}")
    print(f"Test trades: {wf_results['test_trades']}")
    print(f"Passed: {wf_results['passed']}")
    
    # 4. Overall summary
    print("\n\n" + "="*70)
    print("VALIDATION SUMMARY")
    print("="*70 + "\n")
    
    all_passed = (
        backtest_results["total_pnl"] > 0 and
        backtest_results["win_rate"] > 0.4 and
        backtest_results["profit_factor"] > 1.3 and
        perm_results["passed"] and
        wf_results["passed"]
    )
    
    print(f"Backtest: {'✓ PASS' if backtest_results['total_pnl'] > 0 else '✗ FAIL'}")
    print(f"Permutation test: {'✓ PASS' if perm_results['passed'] else '✗ FAIL'} (p={perm_results['p_value']:.4f})")
    print(f"Walk-forward: {'✓ PASS' if wf_results['passed'] else '✗ FAIL'}")
    
    print(f"\n{'='*70}")
    print(f"OVERALL: {'✓ ALL TESTS PASSED' if all_passed else '✗ SOME TESTS FAILED'}")
    print(f"{'='*70}\n")
    
    # Save results
    output_file = Path("data/swing_ensemble_validation.json")
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_file, "w") as f:
        json.dump({
            "backtest": {k: v for k, v in backtest_results.items() if k != "trades"},
            "permutation": perm_results,
            "walk_forward": wf_results,
            "overall_passed": all_passed,
        }, f, indent=2, default=str)
    
    print(f"Results saved to: {output_file}\n")


if __name__ == "__main__":
    main()