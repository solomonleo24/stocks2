"""
Systematic Swing Trading Strategy Development
==============================================

Approach: Build multiple uncorrelated signal families, test each independently,
then combine the winners into an ensemble. Validate rigorously at each step.

Signal Families to Test:
1. Trend-following: Donchian breakout + ADX regime
2. Mean-reversion: Bollinger Band reversion in range regime  
3. Momentum: Volume-confirmed breakout
4. Volatility: ATR expansion breakout
5. Relative strength: Outperformance vs SPY
6. Gap trading: Overnight gap fill/reversal

Validation Pipeline:
1. Individual signal backtest (each family separately)
2. Parameter sensitivity analysis
3. Regime analysis (when does each signal work?)
4. Permutation test (is it better than random?)
5. Walk-forward validation
6. Ensemble combination
7. Final validation of ensemble

Success Criteria:
- At least 2 signal families pass individual validation
- Ensemble passes all validation tests
- Parameters are on a plateau (stable)
- Works across multiple mega-cap tickers
- Statistically significant (p < 0.05)
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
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
class SignalResult:
    """Results from testing one signal family."""
    signal_name: str
    ticker: str
    backtest_metrics: dict
    permutation_pvalue: Optional[float]
    regime_breakdown: dict
    passed: bool
    notes: str


class SwingSignalLab:
    """Laboratory for testing and validating swing trading signals."""
    
    # Mega-cap universe correlated to S&P 500
    UNIVERSE = [
        "SPY",  # S&P 500 ETF (benchmark)
        "QQQ",  # Nasdaq 100 ETF
        "AAPL",
        "MSFT", 
        "GOOGL",
        "AMZN",
        "NVDA",
        "META",
        "TSLA",
    ]
    
    def __init__(self, start_date: str = "2022-01-01", end_date: str = "2024-12-31"):
        self.start_date = pd.Timestamp(start_date)
        self.end_date = pd.Timestamp(end_date)
        self.data_cache = {}
        self.signal_results = []
        
    def fetch_data(self, ticker: str) -> pd.DataFrame:
        """Fetch and cache daily OHLCV data."""
        if ticker in self.data_cache:
            return self.data_cache[ticker]
            
        print(f"Fetching {ticker}...")
        
        data = yf.download(
            ticker,
            start=self.start_date,
            end=self.end_date,
            interval="1d",
            auto_adjust=True,
            progress=False,
        )
        
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)
        
        data = data.dropna(subset=["Close"])
        self.data_cache[ticker] = data.sort_index()
        
        return self.data_cache[ticker]
    
    def compute_regime(self, data: pd.DataFrame) -> pd.Series:
        """Compute ADX-based regime classification."""
        adx = compute_adx(data["High"], data["Low"], data["Close"], period=14)
        
        regime = pd.Series(index=adx.index, dtype=str)
        regime[adx >= 30] = "STRONG_TREND"
        regime[(adx >= 25) & (adx < 30)] = "TREND"
        regime[(adx >= 20) & (adx < 25)] = "NEUTRAL"
        regime[adx < 20] = "RANGE"
        regime[adx.isna()] = "UNKNOWN"
        
        return regime
    
    # ============================================================================
    # SIGNAL FAMILY 1: Trend-Following (Donchian Breakout)
    # ============================================================================
    
    def signal_trend_following(self, data: pd.DataFrame, 
                              entry_window: int = 20,
                              exit_window: int = 10,
                              adx_min: float = 25.0) -> pd.DataFrame:
        """Donchian channel breakout with ADX trend filter."""
        
        high = data["High"]
        low = data["Low"]
        close = data["Close"]
        
        # Donchian channels (prior bars only)
        entry_high = high.rolling(entry_window).max().shift(1)
        exit_low = low.rolling(exit_window).min().shift(1)
        
        # ADX regime filter
        adx = compute_adx(high, low, close, period=14)
        trend_ok = adx >= adx_min
        
        # Signals
        long_entry = (close > entry_high) & trend_ok & entry_high.notna()
        long_exit = close < exit_low
        
        return pd.DataFrame({
            "long_entry": long_entry,
            "long_exit": long_exit,
            "adx": adx,
            "entry_level": entry_high,
            "exit_level": exit_low,
        })
    
    def backtest_trend_following(self, data: pd.DataFrame, 
                                 params: dict,
                                 equity: float = 100_000) -> dict:
        """Backtest trend-following signal."""
        
        signals = self.signal_trend_following(data, **params)
        
        trades = []
        position = 0
        entry_price = 0
        entry_date = None
        
        for i in range(len(data)):
            current_price = data["Close"].iloc[i]
            current_date = data.index[i]
            
            # Exit logic
            if position == 1 and signals["long_exit"].iloc[i]:
                pnl = (current_price - entry_price) * 100  # 100 shares
                trades.append({
                    "entry_date": entry_date,
                    "exit_date": current_date,
                    "pnl": pnl,
                    "return_pct": (current_price / entry_price - 1) * 100,
                    "holding_days": (current_date - entry_date).days,
                })
                position = 0
            
            # Entry logic
            if position == 0 and signals["long_entry"].iloc[i]:
                position = 1
                entry_price = current_price
                entry_date = current_date
        
        # Force close
        if position == 1:
            final_price = data["Close"].iloc[-1]
            pnl = (final_price - entry_price) * 100
            trades.append({
                "entry_date": entry_date,
                "exit_date": data.index[-1],
                "pnl": pnl,
                "return_pct": (final_price / entry_price - 1) * 100,
                "holding_days": (data.index[-1] - entry_date).days,
            })
        
        return {"trades": trades}
    
    # ============================================================================
    # SIGNAL FAMILY 2: Mean-Reversion (Bollinger Bands)
    # ============================================================================
    
    def signal_mean_reversion(self, data: pd.DataFrame,
                             bb_period: int = 20,
                             bb_std: float = 2.0,
                             adx_max: float = 20.0) -> pd.DataFrame:
        """Bollinger Band mean-reversion in range regime."""
        
        close = data["Close"]
        
        # Bollinger Bands
        sma = close.rolling(bb_period).mean()
        std = close.rolling(bb_period).std()
        upper_band = sma + bb_std * std
        lower_band = sma - bb_std * std
        
        # ADX regime filter (only trade in range)
        adx = compute_adx(data["High"], data["Low"], close, period=14)
        range_ok = adx <= adx_max
        
        # Mean-reversion signals
        # Long: price touches lower band, then crosses back above
        long_entry = (close.shift(1) < lower_band.shift(1)) & \
                     (close > lower_band) & range_ok
        
        # Exit: price reaches middle band (SMA)
        long_exit = close > sma
        
        return pd.DataFrame({
            "long_entry": long_entry,
            "long_exit": long_exit,
            "adx": adx,
            "upper_band": upper_band,
            "lower_band": lower_band,
            "sma": sma,
        })
    
    def backtest_mean_reversion(self, data: pd.DataFrame,
                               params: dict,
                               equity: float = 100_000) -> dict:
        """Backtest mean-reversion signal."""
        
        signals = self.signal_mean_reversion(data, **params)
        
        trades = []
        position = 0
        entry_price = 0
        entry_date = None
        
        for i in range(len(data)):
            current_price = data["Close"].iloc[i]
            current_date = data.index[i]
            
            # Exit logic
            if position == 1 and signals["long_exit"].iloc[i]:
                pnl = (current_price - entry_price) * 100
                trades.append({
                    "entry_date": entry_date,
                    "exit_date": current_date,
                    "pnl": pnl,
                    "return_pct": (current_price / entry_price - 1) * 100,
                    "holding_days": (current_date - entry_date).days,
                })
                position = 0
            
            # Entry logic
            if position == 0 and signals["long_entry"].iloc[i]:
                position = 1
                entry_price = current_price
                entry_date = current_date
        
        # Force close
        if position == 1:
            final_price = data["Close"].iloc[-1]
            pnl = (final_price - entry_price) * 100
            trades.append({
                "entry_date": entry_date,
                "exit_date": data.index[-1],
                "pnl": pnl,
                "return_pct": (final_price / entry_price - 1) * 100,
                "holding_days": (data.index[-1] - entry_date).days,
            })
        
        return {"trades": trades}
    
    # ============================================================================
    # SIGNAL FAMILY 3: Momentum (Volume-Confirmed Breakout)
    # ============================================================================
    
    def signal_momentum(self, data: pd.DataFrame,
                       volume_period: int = 20,
                       volume_mult: float = 1.5,
                       price_window: int = 10) -> pd.DataFrame:
        """Volume-confirmed momentum breakout."""
        
        close = data["Close"]
        volume = data["Volume"]
        
        # Volume spike detection
        volume_sma = volume.rolling(volume_period).mean()
        volume_spike = volume > (volume_mult * volume_sma)
        
        # Price momentum
        price_momentum = close > close.rolling(price_window).max().shift(1)
        
        # Combined signal
        momentum_entry = volume_spike & price_momentum
        
        # Exit: momentum fades (price drops below 5-day SMA)
        sma_5 = close.rolling(5).mean()
        momentum_exit = close < sma_5
        
        return pd.DataFrame({
            "entry": momentum_entry,
            "exit": momentum_exit,
            "volume_ratio": volume / volume_sma,
        })
    
    def backtest_momentum(self, data: pd.DataFrame,
                         params: dict,
                         equity: float = 100_000) -> dict:
        """Backtest momentum signal."""
        
        signals = self.signal_momentum(data, **params)
        
        trades = []
        position = 0
        entry_price = 0
        entry_date = None
        
        for i in range(len(data)):
            current_price = data["Close"].iloc[i]
            current_date = data.index[i]
            
            # Exit logic
            if position == 1 and signals["exit"].iloc[i]:
                pnl = (current_price - entry_price) * 100
                trades.append({
                    "entry_date": entry_date,
                    "exit_date": current_date,
                    "pnl": pnl,
                    "return_pct": (current_price / entry_price - 1) * 100,
                    "holding_days": (current_date - entry_date).days,
                })
                position = 0
            
            # Entry logic
            if position == 0 and signals["entry"].iloc[i]:
                position = 1
                entry_price = current_price
                entry_date = current_date
        
        # Force close
        if position == 1:
            final_price = data["Close"].iloc[-1]
            pnl = (final_price - entry_price) * 100
            trades.append({
                "entry_date": entry_date,
                "exit_date": data.index[-1],
                "pnl": pnl,
                "return_pct": (final_price / entry_price - 1) * 100,
                "holding_days": (data.index[-1] - entry_date).days,
            })
        
        return {"trades": trades}
    
    # ============================================================================
    # VALIDATION PIPELINE
    # ============================================================================
    
    def test_signal_family(self, signal_name: str, 
                          backtest_fn,
                          params: dict,
                          tickers: Optional[list[str]] = None) -> SignalResult:
        """Test one signal family across the universe."""
        
        if tickers is None:
            tickers = self.UNIVERSE
        
        all_trades = []
        ticker_results = {}
        
        for ticker in tickers:
            data = self.fetch_data(ticker)
            result = backtest_fn(data, params)
            trades = result.get("trades", [])
            
            if len(trades) > 0:
                df = pd.DataFrame(trades)
                all_trades.extend(trades)
                
                ticker_results[ticker] = {
                    "trades": len(trades),
                    "pnl": df["pnl"].sum(),
                    "win_rate": (df["pnl"] > 0).mean(),
                }
        
        if len(all_trades) == 0:
            return SignalResult(
                signal_name=signal_name,
                ticker="ALL",
                backtest_metrics={},
                permutation_pvalue=None,
                regime_breakdown={},
                passed=False,
                notes="No trades generated"
            )
        
        # Compute aggregate metrics
        trades_df = pd.DataFrame(all_trades)
        wins = trades_df[trades_df["pnl"] > 0]
        losses = trades_df[trades_df["pnl"] <= 0]
        
        total_pnl = trades_df["pnl"].sum()
        win_rate = len(wins) / len(trades_df)
        
        gross_wins = wins["pnl"].sum() if len(wins) > 0 else 0
        gross_losses = abs(losses["pnl"].sum()) if len(losses) > 0 else 0
        profit_factor = gross_wins / gross_losses if gross_losses > 0 else float("inf")
        
        # Pass criteria
        passed = (
            total_pnl > 0 and
            win_rate > 0.4 and
            profit_factor > 1.3 and
            len(ticker_results) >= len(tickers) * 0.5  # Works on at least half
        )
        
        return SignalResult(
            signal_name=signal_name,
            ticker="ALL",
            backtest_metrics={
                "total_trades": len(trades_df),
                "total_pnl": total_pnl,
                "win_rate": win_rate,
                "profit_factor": profit_factor,
                "ticker_results": ticker_results,
            },
            permutation_pvalue=None,  # TODO: implement
            regime_breakdown={},  # TODO: implement
            passed=passed,
            notes=f"PF: {profit_factor:.2f}, WR: {win_rate:.1%}, PnL: ${total_pnl:,.0f}"
        )
    
    def run_full_lab(self):
        """Run the complete signal laboratory."""
        
        print("\n" + "="*70)
        print("SWING TRADING SIGNAL LABORATORY")
        print("="*70 + "\n")
        
        # Test each signal family
        signals_to_test = [
            ("trend_following", self.backtest_trend_following, {
                "entry_window": 20,
                "exit_window": 10,
                "adx_min": 25.0,
            }),
            ("mean_reversion", self.backtest_mean_reversion, {
                "bb_period": 20,
                "bb_std": 2.0,
                "adx_max": 20.0,
            }),
            ("momentum", self.backtest_momentum, {
                "volume_period": 20,
                "volume_mult": 1.5,
                "price_window": 10,
            }),
        ]
        
        results = []
        
        for signal_name, backtest_fn, params in signals_to_test:
            print(f"\n{'='*70}")
            print(f"Testing: {signal_name.upper()}")
            print(f"{'='*70}\n")
            
            result = self.test_signal_family(signal_name, backtest_fn, params)
            results.append(result)
            
            print(f"\nResults:")
            print(f"  Passed: {result.passed}")
            print(f"  Notes: {result.notes}")
            
            if result.backtest_metrics:
                print(f"  Total trades: {result.backtest_metrics.get('total_trades', 0)}")
                print(f"  Win rate: {result.backtest_metrics.get('win_rate', 0):.1%}")
                print(f"  Profit factor: {result.backtest_metrics.get('profit_factor', 0):.2f}")
        
        # Summary
        print(f"\n{'='*70}")
        print("SUMMARY")
        print(f"{'='*70}\n")
        
        passed_signals = [r for r in results if r.passed]
        
        print(f"Signals tested: {len(results)}")
        print(f"Signals passed: {len(passed_signals)}")
        
        if passed_signals:
            print(f"\nPassed signals:")
            for r in passed_signals:
                print(f"  ✓ {r.signal_name}: {r.notes}")
        else:
            print(f"\n✗ No signals passed initial validation")
        
        return results


if __name__ == "__main__":
    lab = SwingSignalLab(
        start_date="2022-01-01",
        end_date="2024-12-31",
    )
    
    lab.run_full_lab()