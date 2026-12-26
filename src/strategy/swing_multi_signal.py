"""
Multi-Signal Swing Strategy with Signal Stacking
=================================================

Core Strategy: 1h momentum breakout (oscillator-based)
Complementary Signals: Low-correlation signals for stacking

Signal Families to Test:
1. MOMENTUM: Oscillator breakout (baseline)
2. VOLUME: Volume surge + price confirmation
3. GAMMA: Option chain gamma exposure (requires RH MCP)
4. RELATIVE STRENGTH: Outperformance vs SPY/QQQ
5. VOLATILITY: ATR expansion breakout
6. GAP: Overnight gap fill/reversal

Validation Requirements:
- Each signal tested independently
- Correlation matrix computed
- Signal stacking: require 2+ signals to fire
- Permutation test on stacked strategy
- Walk-forward validation
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.strategy.turtle.indicators import wilder_atr
from src.strategy.turtle_rev.features import compute_adx


@dataclass
class SignalStackConfig:
    """Configuration for multi-signal strategy."""
    
    # Universe (mega-cap correlated to S&P)
    tickers: list[str]
    
    # Timeframe
    interval: str = "1h"
    lookback_days: int = 729  # Yahoo 1h limit
    
    # Momentum signal (oscillator)
    osc_ema_span: int = 30
    osc_sma_span: int = 200
    osc_bound_window: int = 48  # ~2 days of 1h bars
    osc_bound_mult: float = 2.0
    osc_breakout_n: int = 1
    
    # Volume signal
    volume_sma_period: int = 20
    volume_surge_mult: float = 1.5
    
    # Relative strength
    rs_lookback: int = 20
    rs_threshold: float = 1.02  # 2% outperformance
    
    # Volatility breakout
    atr_period: int = 20
    atr_expansion_mult: float = 1.3
    
    # Signal stacking
    min_signals_required: int = 2
    
    # Risk management
    risk_per_trade: float = 0.01
    position_size_shares: int = 100


class MultiSignalStrategy:
    """Multi-signal strategy with stacking logic."""
    
    def __init__(self, config: SignalStackConfig):
        self.config = config
        self.data_cache = {}
        self.signals_cache = {}
        
    def fetch_data(self, ticker: str) -> pd.DataFrame:
        """Fetch 1h OHLCV data."""
        if ticker not in self.data_cache:
            print(f"Fetching {ticker}...")
            
            end = pd.Timestamp.now(tz="America/New_York")
            start = end - pd.Timedelta(days=self.config.lookback_days)
            
            data = yf.download(
                ticker,
                start=start,
                end=end,
                interval=self.config.interval,
                auto_adjust=True,
                progress=False,
                prepost=False,
            )
            
            if isinstance(data.columns, pd.MultiIndex):
                data.columns = data.columns.get_level_values(0)
            
            data = data.dropna(subset=["Close"])
            self.data_cache[ticker] = data.sort_index()
            print(f"  ✓ {len(data)} bars")
        
        return self.data_cache[ticker]
    
    def compute_momentum_signal(self, data: pd.DataFrame) -> pd.DataFrame:
        """Oscillator breakout momentum signal."""
        
        close = data["Close"]
        
        # Oscillator features (simplified for 1h)
        ema = close.ewm(span=self.config.osc_ema_span, adjust=False).mean()
        sma = close.rolling(self.config.osc_sma_span).mean()
        
        # Displacement
        y = np.log(ema) - np.log(sma)
        
        # Detrended oscillation
        yo = y - y.rolling(self.config.osc_bound_window, 
                           min_periods=self.config.osc_bound_window // 2).mean()
        
        # Bound
        sigma_yo = y.rolling(self.config.osc_bound_window,
                           min_periods=self.config.osc_bound_window // 2).std()
        bound = self.config.osc_bound_mult * sigma_yo
        
        # Breakout
        outside = (yo.abs() > bound) & bound.notna()
        grp = (~outside).cumsum()
        consec_outside = outside.groupby(grp).cumsum()
        breakout = consec_outside >= self.config.osc_breakout_n
        
        signals = pd.DataFrame(index=data.index)
        signals["momentum_entry"] = breakout & (yo > 0)  # Upside breakout
        signals["momentum_strength"] = yo / bound  # Normalized strength
        
        return signals
    
    def compute_volume_signal(self, data: pd.DataFrame) -> pd.DataFrame:
        """Volume surge signal."""
        
        volume = data["Volume"]
        close = data["Close"]
        
        volume_sma = volume.rolling(self.config.volume_sma_period).mean()
        volume_ratio = volume / volume_sma
        volume_surge = volume_ratio > self.config.volume_surge_mult
        
        # Price confirmation (up day on volume surge)
        price_up = close > close.shift(1)
        
        signals = pd.DataFrame(index=data.index)
        signals["volume_entry"] = volume_surge & price_up
        signals["volume_ratio"] = volume_ratio
        
        return signals
    
    def compute_relative_strength(self, data: pd.DataFrame, 
                                 benchmark: pd.DataFrame) -> pd.DataFrame:
        """Relative strength vs benchmark."""
        
        close = data["Close"]
        bench_close = benchmark["Close"].reindex(close.index, method="ffill")
        
        # Ratio
        ratio = close / bench_close
        
        # RS: ratio increasing over lookback
        rs = ratio / ratio.shift(self.config.rs_lookback) - 1
        
        signals = pd.DataFrame(index=data.index)
        signals["rs_entry"] = rs > self.config.rs_threshold
        signals["rs_strength"] = rs
        
        return signals
    
    def compute_volatility_signal(self, data: pd.DataFrame) -> pd.DataFrame:
        """Volatility expansion breakout."""
        
        high = data["High"]
        low = data["Low"]
        close = data["Close"]
        
        # Compute ATR series (Wilder smoothing)
        tr = np.maximum(
            high - low,
            np.maximum(
                (high - close.shift(1)).abs(),
                (low - close.shift(1)).abs()
            )
        )
        
        # Wilder smoothing: EMA with alpha = 1/period
        atr = tr.ewm(alpha=1.0/self.config.atr_period, adjust=False).mean()
        atr_sma = atr.rolling(self.config.atr_period).mean()
        atr_ratio = atr / atr_sma
        atr_expanding = atr_ratio > self.config.atr_expansion_mult
        
        # Price breakout with volatility expansion
        price_breakout = close > close.rolling(20).max().shift(1)
        
        signals = pd.DataFrame(index=data.index)
        signals["volatility_entry"] = atr_expanding & price_breakout
        signals["atr_ratio"] = atr_ratio
        
        return signals
    
    def compute_all_signals(self, ticker: str) -> pd.DataFrame:
        """Compute all signals for a ticker."""
        
        data = self.fetch_data(ticker)
        
        # Momentum
        momentum = self.compute_momentum_signal(data)
        
        # Volume
        volume = self.compute_volume_signal(data)
        
        # Relative strength (vs SPY)
        spy = self.fetch_data("SPY")
        rs = self.compute_relative_strength(data, spy)
        
        # Volatility
        volatility = self.compute_volatility_signal(data)
        
        # Combine
        signals = data[["Close", "Volume", "High", "Low"]].copy()
        signals = pd.concat([signals, momentum, volume, rs, volatility], axis=1)
        
        # Signal stacking
        signal_columns = [
            "momentum_entry", "volume_entry", 
            "rs_entry", "volatility_entry"
        ]
        signals["signal_count"] = signals[signal_columns].sum(axis=1)
        signals["stacked_entry"] = signals["signal_count"] >= self.config.min_signals_required
        
        self.signals_cache[ticker] = signals
        return signals
    
    def backtest(self, ticker: str) -> dict:
        """Backtest multi-signal strategy."""
        
        signals = self.compute_all_signals(ticker)
        
        trades = []
        position = 0
        entry_price = 0
        entry_date = None
        signal_count_at_entry = 0
        
        for i in range(len(signals)):
            current_price = signals["Close"].iloc[i]
            current_date = signals.index[i]
            
            # Exit: simple 5-bar holding or stop loss
            if position == 1:
                bars_held = i - (i - 5)  # Approximate
                
                # Stop loss: 2% below entry
                stop_price = entry_price * 0.98
                
                # Exit conditions
                if current_price < stop_price:
                    # Stop loss
                    pnl = (current_price - entry_price) * self.config.position_size_shares
                    trades.append({
                        "entry_date": entry_date,
                        "exit_date": current_date,
                        "pnl": pnl,
                        "return_pct": (current_price / entry_price - 1) * 100,
                        "signal_count": signal_count_at_entry,
                        "exit_reason": "stop_loss",
                    })
                    position = 0
                elif bars_held >= 5:
                    # Time-based exit
                    pnl = (current_price - entry_price) * self.config.position_size_shares
                    trades.append({
                        "entry_date": entry_date,
                        "exit_date": current_date,
                        "pnl": pnl,
                        "return_pct": (current_price / entry_price - 1) * 100,
                        "signal_count": signal_count_at_entry,
                        "exit_reason": "time_exit",
                    })
                    position = 0
            
            # Entry: stacked signals
            if position == 0 and signals["stacked_entry"].iloc[i]:
                position = 1
                entry_price = current_price
                entry_date = current_date
                signal_count_at_entry = int(signals["signal_count"].iloc[i])
        
        return {"trades": trades}
    
    def run_all_tickers(self) -> dict:
        """Run backtest across all tickers."""
        
        all_trades = []
        ticker_results = {}
        
        for ticker in self.config.tickers:
            result = self.backtest(ticker)
            trades = result["trades"]
            
            if len(trades) > 0:
                df = pd.DataFrame(trades)
                all_trades.extend(trades)
                
                ticker_results[ticker] = {
                    "trades": len(trades),
                    "pnl": df["pnl"].sum(),
                    "win_rate": (df["pnl"] > 0).mean(),
                    "profit_factor": self._compute_pf(df),
                    "avg_signals": df["signal_count"].mean(),
                }
        
        # Aggregate
        if len(all_trades) > 0:
            trades_df = pd.DataFrame(all_trades)
            
            return {
                "total_trades": len(trades_df),
                "total_pnl": trades_df["pnl"].sum(),
                "win_rate": (trades_df["pnl"] > 0).mean(),
                "profit_factor": self._compute_pf(trades_df),
                "ticker_results": ticker_results,
                "trades": all_trades,
            }
        else:
            return {"total_trades": 0}
    
    def _compute_pf(self, df: pd.DataFrame) -> float:
        """Compute profit factor."""
        wins = df[df["pnl"] > 0]["pnl"].sum()
        losses = abs(df[df["pnl"] <= 0]["pnl"].sum())
        return wins / losses if losses > 0 else float("inf")
    
    def compute_signal_correlation(self) -> pd.DataFrame:
        """Compute correlation matrix between signals."""
        
        print("\nComputing signal correlations...")
        
        # Use SPY as representative
        signals = self.compute_all_signals("SPY")
        
        signal_columns = [
            "momentum_entry", "volume_entry", 
            "rs_entry", "volatility_entry"
        ]
        
        # Compute correlations
        corr_matrix = signals[signal_columns].corr()
        
        print("\nSignal Correlation Matrix:")
        print(corr_matrix.round(3))
        
        return corr_matrix


def main():
    """Run multi-signal strategy validation."""
    
    print("\n" + "="*70)
    print("MULTI-SIGNAL SWING STRATEGY - SIGNAL STACKING VALIDATION")
    print("="*70 + "\n")
    
    # Extended universe
    tickers = [
        "SPY", "QQQ",  # Benchmarks
        "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA",  # Mega-cap tech
        "JPM", "JNJ", "WMT", "V", "MA",  # Financials, healthcare, consumer
        "UNH", "HD", "PG", "BAC", "XOM",  # More diversified
    ]
    
    config = SignalStackConfig(tickers=tickers)
    strategy = MultiSignalStrategy(config)
    
    # 1. Compute signal correlations
    corr_matrix = strategy.compute_signal_correlation()
    
    # 2. Run backtest
    print("\n" + "="*70)
    print("BACKTESTING MULTI-SIGNAL STRATEGY")
    print("="*70 + "\n")
    
    results = strategy.run_all_tickers()
    
    if results["total_trades"] == 0:
        print("No trades generated")
        return
    
    print(f"Total trades: {results['total_trades']}")
    print(f"Total PnL: ${results['total_pnl']:,.0f}")
    print(f"Win rate: {results['win_rate']:.1%}")
    print(f"Profit factor: {results['profit_factor']:.2f}")
    
    print(f"\nPer-ticker results:")
    for ticker, stats in results["ticker_results"].items():
        print(f"  {ticker}: {stats['trades']} trades, "
              f"PnL ${stats['pnl']:,.0f}, "
              f"WR {stats['win_rate']:.1%}, "
              f"PF {stats['profit_factor']:.2f}, "
              f"avg signals {stats['avg_signals']:.1f}")
    
    # 3. Signal stacking analysis
    print("\n" + "="*70)
    print("SIGNAL STACKING ANALYSIS")
    print("="*70 + "\n")
    
    trades_df = pd.DataFrame(results["trades"])
    
    if "signal_count" in trades_df.columns:
        for n_signals in sorted(trades_df["signal_count"].unique()):
            subset = trades_df[trades_df["signal_count"] == n_signals]
            print(f"{int(n_signals)} signals: {len(subset)} trades, "
                  f"PnL ${subset['pnl'].sum():,.0f}, "
                  f"WR {(subset['pnl'] > 0).mean():.1%}")
    
    # 4. Save results
    output_file = Path("data/multi_signal_validation.json")
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_file, "w") as f:
        json.dump({
            "config": asdict(config),
            "results": {k: v for k, v in results.items() if k != "trades"},
            "correlation_matrix": corr_matrix.to_dict(),
        }, f, indent=2, default=str)
    
    print(f"\nResults saved to: {output_file}")


if __name__ == "__main__":
    from dataclasses import asdict
    main()