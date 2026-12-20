"""Backtest result object — in-memory summary of a single run.

Holds the equity curve, closed trade log, headline statistics, and the
buy-&-hold benchmark for one strategy/ticker backtest. Results are kept
in memory only; persist them via a future ingestion layer if needed.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# Headline stats extracted from backtesting.py's result Series.
_STAT_KEYS: dict[str, str] = {
    "start": "Start",
    "end": "End",
    "return_pct": "Return [%]",
    "benchmark_return_pct": "Buy & Hold Return [%]",
    "annualized_return_pct": "Return (Ann.) [%]",
    "volatility_ann_pct": "Volatility (Ann.) [%]",
    "sharpe": "Sharpe Ratio",
    "max_drawdown_pct": "Max. Drawdown [%]",
    "exposure_pct": "Exposure Time [%]",
    "n_trades": "# Trades",
    "win_rate_pct": "Win Rate [%]",
    "equity_final": "Equity Final [$]",
}


@dataclass
class BacktestResult:
    """In-memory backtest outcome for one strategy on one ticker.

    Attributes:
        ticker: Stock ticker symbol.
        strategy_id: Identifier of the signal strategy that was run.
        equity_curve: Equity values (USD) indexed by date.
        trades: Closed-trade log with columns entry_time, exit_time,
            size, entry_price, exit_price, pl, pl_pct. Empty DataFrame
            if no trades occurred.
        stats: Headline metrics keyed by name (see ``_STAT_KEYS``).
        benchmark_return_pct: Buy-&-hold return over the same window.
    """

    ticker: str
    strategy_id: str
    equity_curve: pd.Series
    trades: pd.DataFrame
    stats: dict = field(default_factory=dict)
    benchmark_return_pct: float = 0.0
    risk_free_rate: float = 0.0
    rf_adjusted_sharpe: float | None = None

    def summary(self) -> str:
        """Return a human-readable one-screen summary of the run.

        Returns:
            Multi-line string with identity, headline stats, benchmark
            comparison, and the trade log.
        """
        lines = [
            f"Backtest: {self.ticker} — {self.strategy_id}",
            f"Period:       {self._fmt(self.stats.get('start'))} → {self._fmt(self.stats.get('end'))}",
            f"Return:       {self.stats.get('return_pct', float('nan')):+.2f}%  "
            f"(buy & hold: {self.benchmark_return_pct:+.2f}%)",
            f"Ann. return:  {self.stats.get('annualized_return_pct', float('nan')):+.2f}%  "
            f"Volatility:   {self.stats.get('volatility_ann_pct', float('nan')):.2f}%",
            f"Sharpe:       {self.stats.get('sharpe', float('nan')):.2f}  "
            f"Max drawdown: {self.stats.get('max_drawdown_pct', float('nan')):.2f}%"
            + (
                f"  |  rf-adj Sharpe ({self.risk_free_rate:.0%}): "
                f"{self.rf_adjusted_sharpe:.2f}"
                if self.rf_adjusted_sharpe is not None and self.risk_free_rate
                else ""
            ),
            f"Exposure:     {self.stats.get('exposure_pct', float('nan')):.1f}%",
            f"Trades:       {int(self.stats.get('n_trades', 0))}  "
            f"Win rate:     {self.stats.get('win_rate_pct', float('nan')):.1f}%",
            f"Equity:       ${self.stats.get('equity_final', float('nan')):,.2f}",
        ]
        if len(self.trades) > 0:
            lines.append("")
            lines.append("Trades:")
            for _, row in self.trades.iterrows():
                lines.append(
                    f"  {row['entry_time']} → {row['exit_time']}: "
                    f"{row['size']:+.0f} sh @ {row['entry_price']:.2f} → "
                    f"{row['exit_price']:.2f}  P&L {row['pl']:+.2f} "
                    f"({row['pl_pct']:+.2f}%)"
                )
        else:
            lines.append("")
            lines.append("No trades.")
        return "\n".join(lines)

    @staticmethod
    def _fmt(value) -> str:
        """Format a timestamp-like stat value for display.

        Args:
            value: Value from the stats dict (may be None/NaT).

        Returns:
            ISO date string, or ``"?"`` when unavailable.
        """
        try:
            return str(pd.Timestamp(value).date())
        except (ValueError, TypeError):
            return "?"


def trades_to_frame(closed_trades) -> pd.DataFrame:
    """Convert backtesting.py Trade objects to a flat DataFrame.

    Args:
        closed_trades: Iterable of ``backtesting.backtesting.Trade``.

    Returns:
        DataFrame with columns entry_time, exit_time, size, entry_price,
        exit_price, pl, pl_pct. Empty (but well-typed) if no trades.
    """
    columns = ["entry_time", "exit_time", "size", "entry_price", "exit_price", "pl", "pl_pct"]
    rows = [
        {
            "entry_time": t.entry_time,
            "exit_time": t.exit_time,
            "size": t.size,
            "entry_price": t.entry_price,
            "exit_price": t.exit_price if t.exit_price is not None else np.nan,
            "pl": t.pl,
            "pl_pct": t.pl_pct,
        }
        for t in closed_trades
    ]
    return pd.DataFrame(rows, columns=columns)