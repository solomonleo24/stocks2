"""ETF regime-income strategy package.

Regime-based allocation for long-term-upward-drift ETFs (SPY primary):
a z-score of log-price vs a 5-year log-regression line, in units of the
long-range regression residual sigma, classifies the market into four
regimes that drive an options sleeve program (put credit spreads,
covered calls, deep-ITM LEAPS, T-bill reserve) on top of the core
equity hold.

Modules:
    regime   — RegimeEngine: the 5y log-regression fit + regime classifier.
    strategy — EtfRegimeStrategy: BaseStrategy for the core equity sleeve
               (compatible with src.backtest.engine.run_backtest).
    planner  — RegimeConfig + SleevePlanner: live sleeve proposals from
               the stored option chain (advisory).
    __main__ — CLI: python -m src.strategy.etf_regime --tickers SPY
"""