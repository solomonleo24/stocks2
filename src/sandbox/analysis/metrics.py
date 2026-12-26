"""Performance metrics from a sandbox :class:`Result`.

Metrics: CAGR, max drawdown, Sharpe, win rate, average win/loss, peak
collateral, and a buy-and-hold comparison over the same window.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from src.sandbox.data.market import MarketData
from src.sandbox.engine.harness import Result

# Tags excluded from win/loss statistics (not strategy decisions).
_NON_STRATEGY_TAGS = ("dividends", "expiry", "assignment", "lifecycle")


@dataclass
class Metrics:
    """Run performance metrics.

    Attributes:
        cagr: Compound annual growth rate (decimal).
        max_drawdown: Peak-to-trough equity decline (decimal, positive).
        sharpe: Annualized Sharpe of daily returns (rf = 0).
        win_rate: Fraction of strategy tags with positive P&L.
        avg_win: Mean P&L of winning tags.
        avg_loss: Mean P&L of losing tags.
        peak_collateral: Maximum collateral locked during the run.
        total_pnl: Final equity minus initial cash.
        bh_cagr: Buy-and-hold CAGR over the same window.
        bh_return: Buy-and-hold total return (decimal).
        n_trades: Number of strategy tags evaluated.
    """

    cagr: float
    max_drawdown: float
    sharpe: float
    win_rate: float
    avg_win: float
    avg_loss: float
    peak_collateral: float
    total_pnl: float
    bh_cagr: float
    bh_return: float
    n_trades: int

    def to_dict(self) -> dict:
        """Serializable snapshot."""
        return {
            "cagr": round(self.cagr, 6),
            "max_drawdown": round(self.max_drawdown, 6),
            "sharpe": round(self.sharpe, 4),
            "win_rate": round(self.win_rate, 4),
            "avg_win": round(self.avg_win, 2),
            "avg_loss": round(self.avg_loss, 2),
            "peak_collateral": round(self.peak_collateral, 2),
            "total_pnl": round(self.total_pnl, 2),
            "bh_cagr": round(self.bh_cagr, 6),
            "bh_return": round(self.bh_return, 6),
            "n_trades": self.n_trades,
        }


def _cagr(initial: float, final: float, days: float) -> float:
    """Compound annual growth rate over ``days`` calendar days."""
    if initial <= 0 or final <= 0 or days <= 0:
        return 0.0
    return (final / initial) ** (365.0 / days) - 1.0


def max_drawdown(equity_curve: list[tuple]) -> float:
    """Largest peak-to-trough decline of the equity curve."""
    peak = -math.inf
    mdd = 0.0
    for _, equity in equity_curve:
        peak = max(peak, equity)
        if peak > 0:
            mdd = max(mdd, (peak - equity) / peak)
    return mdd


def sharpe(equity_curve: list[tuple]) -> float:
    """Annualized Sharpe ratio of daily equity returns (rf = 0)."""
    if len(equity_curve) < 3:
        return 0.0
    equities = [e for _, e in equity_curve]
    rets = [(b / a - 1.0) for a, b in zip(equities[:-1], equities[1:]) if a > 0]
    if len(rets) < 2:
        return 0.0
    mean = sum(rets) / len(rets)
    var = sum((r - mean) ** 2 for r in rets) / (len(rets) - 1)
    std = math.sqrt(var)
    if std == 0:
        return 0.0
    return mean / std * math.sqrt(252.0)


def buy_hold_comparison(market: MarketData, initial_cash: float) -> tuple[float, float]:
    """Buy-and-hold CAGR and total return over the market window.

    Args:
        market: Market data for the underlying.
        initial_cash: Cash the comparison starts with.

    Returns:
        ``(bh_cagr, bh_return)``.
    """
    days = market.trading_days
    if not days:
        return 0.0, 0.0
    first_close = market.spot(days[0])
    last_close = market.spot(days[-1])
    if first_close <= 0:
        return 0.0, 0.0
    shares = initial_cash / first_close
    final = shares * last_close
    bh_return = final / initial_cash - 1.0
    span = (days[-1] - days[0]).days
    return _cagr(initial_cash, final, span), bh_return


def compute_metrics(result: Result, market: MarketData, initial_cash: float) -> Metrics:
    """Compute the full metric set for one run.

    Args:
        result: The run result.
        market: Market data for the buy-and-hold comparison.
        initial_cash: Starting cash.

    Returns:
        A :class:`Metrics` record.
    """
    curve = result.equity_curve
    final_equity = curve[-1][1] if curve else initial_cash
    span = (curve[-1][0] - curve[0][0]).days if len(curve) >= 2 else 0

    strategy_pnl = {
        tag: pnl
        for tag, pnl in result.trade_pnl.items()
        if not tag.startswith(_NON_STRATEGY_TAGS) and not tag.startswith("liquidate")
    }
    wins = [p for p in strategy_pnl.values() if p > 0]
    losses = [p for p in strategy_pnl.values() if p <= 0]
    bh_cagr, bh_return = buy_hold_comparison(market, initial_cash)

    return Metrics(
        cagr=_cagr(initial_cash, final_equity, span),
        max_drawdown=max_drawdown(curve),
        sharpe=sharpe(curve),
        win_rate=(len(wins) / len(strategy_pnl)) if strategy_pnl else 0.0,
        avg_win=(sum(wins) / len(wins)) if wins else 0.0,
        avg_loss=(sum(losses) / len(losses)) if losses else 0.0,
        peak_collateral=max((e.collateral for e in result.margin_events), default=0.0),
        total_pnl=final_equity - initial_cash,
        bh_cagr=bh_cagr,
        bh_return=bh_return,
        n_trades=len(strategy_pnl),
    )