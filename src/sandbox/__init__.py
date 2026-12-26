"""Options backtesting sandbox — atomic pieces for strategy development.

Run a strategy on one ticker over a date range using yfinance data and
synthetic Black-Scholes option prices. End-of-day bars only.

Synthetic results test strategy logic and relative behavior; they are
not evidence of real profitability (skew, term structure, liquidity and
volatility spikes are only approximated).
"""