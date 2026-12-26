"""The harness: bar loop, strategy context, run configuration, Result.

Loop (orders decided at one close fill at the next close — conservative,
no lookahead):

.. code-block:: text

    for date in trading_days:
        broker.fill(pending, date)         # yesterday's orders, today's prices
        lifecycle.dividends(date)
        lifecycle.early_assignment(date)
        lifecycle.expirations(date)
        portfolio.mark(date)
        margin.check(date)
        pending = strategy.on_bar(context(date))

At the end of the run, open positions are force-closed at the final
bar's quotes so every tag's P&L is fully realized.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date as date_type
from typing import Callable, Optional

import pandas as pd

from src.sandbox.core.types import (
    Bar,
    Fill,
    Instrument,
    Order,
    Option,
    Quote,
    RejectedOrder,
    Stock,
    Trade,
)
from src.sandbox.data.cache import DATA_VERSION
from src.sandbox.data.market import MarketData
from src.sandbox.engine.broker import Broker, BrokerConfig
from src.sandbox.engine.lifecycle import Lifecycle
from src.sandbox.engine.margin import MarginChecker, MarginEvent
from src.sandbox.engine.portfolio import Portfolio, PortfolioView
from src.sandbox.pricing.chain import ChainBuilder, stock_quote
from src.sandbox.pricing.vol import VolModel, default_vol_model
from src.sandbox.strategies.base import Strategy


@dataclass
class SandboxConfig:
    """Run configuration.

    Attributes:
        symbol: Underlying ticker.
        start: First trading date.
        end: Last trading date.
        initial_cash: Starting cash.
        broker: Execution cost parameters.
        vol_model: Volatility model (default: per-symbol sensible pick).
        commission: Convenience alias for option commission per contract.
        slippage: Convenience alias for broker slippage.
    """

    symbol: str
    start: date_type
    end: date_type
    initial_cash: float = 100_000.0
    broker: BrokerConfig = field(default_factory=BrokerConfig)
    vol_model: Optional[VolModel] = None
    spread_multiplier: float = 1.0
    # Years of pre-start bars for long-window indicators (regimes).
    warmup_years: int = 1
    # Monthly-expiry horizon for the chain (LEAPS need 400+ days).
    chain_monthly_horizon_days: int = 400
    # Test seam: pre-built market data (skips download/cache entirely).
    market: Optional[MarketData] = None

    def to_dict(self) -> dict:
        """Serializable config snapshot for the Result."""
        return {
            "symbol": self.symbol,
            "start": self.start.isoformat(),
            "end": self.end.isoformat(),
            "initial_cash": self.initial_cash,
            "broker": {
                "option_commission_per_contract": self.broker.option_commission_per_contract,
                "stock_commission_per_order": self.broker.stock_commission_per_order,
                "slippage": self.broker.slippage,
            },
            "data_version": DATA_VERSION,
            "warmup_years": self.warmup_years,
        }


@dataclass
class Result:
    """Everything a run produced.

    Attributes:
        equity_curve: ``(date, equity)`` pairs, one per trading day.
        fills: All executed legs.
        trades: One record per order tag.
        trade_pnl: Realized P&L per tag.
        rejected: Rejected orders with reasons.
        margin_events: Per-date margin observations.
        order_log: ``(date, order)`` for every order the strategy emitted
            (used by the no-lookahead tests).
        config: Config snapshot.
        data_version: Cache data version.
        final_equity: Ending equity.
    """

    equity_curve: list[tuple[date_type, float]]
    fills: list[Fill]
    trades: list[Trade]
    trade_pnl: dict[str, float]
    rejected: list[RejectedOrder]
    margin_events: list[MarginEvent]
    order_log: list[tuple[date_type, Order]]
    config: dict
    data_version: str
    final_equity: float


class Context:
    """Read-only view handed to :meth:`Strategy.on_bar`.

    Offers ``date``, ``history``, ``chain(min_dte, max_dte)``,
    ``quote(instrument)`` and the read-only portfolio.

    Attributes:
        date: Current bar date.
        market: Point-in-time market data.
        chain_builder: Option chain for the underlying.
    """

    def __init__(
        self,
        date: date_type,
        market: MarketData,
        chain_builder: ChainBuilder,
        portfolio_view: PortfolioView,
    ) -> None:
        self.date = date
        self._market = market
        self._chain = chain_builder
        self._portfolio = portfolio_view

    @property
    def portfolio(self) -> PortfolioView:
        """Read-only portfolio view."""
        return self._portfolio

    @property
    def chain_builder(self) -> ChainBuilder:
        """The option chain builder for the underlying."""
        return self._chain

    @property
    def symbol(self) -> str:
        """Underlying ticker."""
        return self._market.symbol

    def history(self, lookback: int | None = None) -> pd.DataFrame:
        """Bars up to and including today — never future rows."""
        return self._market.history(self.date, lookback)

    def bar(self) -> Bar:
        """Today's bar."""
        bar = self._market.bar(self.date)
        assert bar is not None
        return bar

    def chain(self, min_dte: int = 1, max_dte: int = 365) -> tuple[Option, ...]:
        """Live option contracts with DTE in range."""
        return self._chain.chain(self.date, min_dte, max_dte)

    def quote(self, instrument: Instrument) -> Quote:
        """Quote for any instrument (stock or listed option)."""
        if isinstance(instrument, Option):
            return self._chain.quote(instrument, self.date)
        return stock_quote(self._market, self.date)

    def risk_free_rate(self) -> float:
        """Current risk-free rate (decimal)."""
        return self._market.risk_free_rate(self.date)

    def realized_vol(self, window: int = 30) -> float:
        """Trailing realized volatility (decimal)."""
        return self._market.realized_vol(self.date, window)


class Harness:
    """Runs one strategy over one ticker and date range.

    Attributes:
        config: Run configuration.
        strategy: The strategy to run.
    """

    def __init__(self, config: SandboxConfig, strategy: Strategy) -> None:
        self.config = config
        self.strategy = strategy
        self.market = config.market or MarketData.load(
            config.symbol, config.start, config.end, warmup_years=config.warmup_years
        )
        vol_model = config.vol_model or default_vol_model(config.symbol)
        self.chain = ChainBuilder(
            config.symbol,
            self.market,
            vol_model,
            spread_multiplier=config.spread_multiplier,
            monthly_horizon_days=config.chain_monthly_horizon_days,
        )
        self.portfolio = Portfolio(cash=config.initial_cash)

        def quote_fn(instr: Instrument, d: date_type | None = None) -> Quote:
            if isinstance(instr, Option):
                return self.chain.quote(instr, d or self._current_date)
            return stock_quote(self.market, d or self._current_date)

        self._current_date: date_type = config.start
        self._quote_fn = quote_fn
        self.broker = Broker(self.portfolio, config.broker)
        self.lifecycle = Lifecycle(
            self.portfolio,
            self.market,
            option_mid=lambda opt, d: self.chain.quote(opt, d).mid,
        )
        self.margin = MarginChecker(self.portfolio)

    def run(self) -> Result:
        """Execute the bar loop and return the :class:`Result`.

        Returns:
            The full result record.
        """
        fills: list[Fill] = []
        rejected: list[RejectedOrder] = []
        order_log: list[tuple[date_type, Order]] = []
        pending: list[Order] = []

        view = PortfolioView(self.portfolio, lambda i: self._quote_fn(i, self._current_date))

        for d in self.market.trading_days:
            self._current_date = d
            # 1. Fill yesterday's orders at today's prices.
            if pending:
                new_fills, new_rejects = self.broker.fill(pending, d, lambda i: self._quote_fn(i, d))
                fills.extend(new_fills)
                rejected.extend(new_rejects)
            # 2. Lifecycle events.
            self.lifecycle.dividends(d)
            self.lifecycle.early_assignment(d)
            self.lifecycle.expirations(d)
            # 3. Marks and margin.
            self.portfolio.mark(d, lambda i: self._quote_fn(i, d))
            self.margin.check(d, lambda i: self._quote_fn(i, d))
            # 4. Strategy decides today's orders (fill tomorrow).
            ctx = Context(d, self.market, self.chain, view)
            orders = self.strategy.on_bar(ctx) or []
            order_log.extend((d, o) for o in orders)
            pending = list(orders)

        # Force-close open positions at the final bar so P&L is realized.
        pending = self._liquidation_orders()
        if pending:
            last = self.market.trading_days[-1]
            new_fills, new_rejects = self.broker.fill(pending, last, lambda i: self._quote_fn(i, last))
            fills.extend(new_fills)
            rejected.extend(new_rejects)
            self.portfolio.mark(last, lambda i: self._quote_fn(i, last))

        return Result(
            equity_curve=list(self.portfolio.equity_curve),
            fills=fills,
            trades=self.portfolio.trades(),
            trade_pnl=self.portfolio.trade_pnl(),
            rejected=rejected,
            margin_events=list(self.margin.events),
            order_log=order_log,
            config=self.config.to_dict(),
            data_version=DATA_VERSION,
            final_equity=self.portfolio.equity_curve[-1][1] if self.portfolio.equity_curve else self.portfolio.cash,
        )

    def _liquidation_orders(self) -> list[Order]:
        """Build closing orders for every open position at the final bar.

        Each liquidation is tagged with the tag that opened the position
        (when identifiable), so per-tag P&L closes as a true round trip
        instead of splitting across a synthetic ``liquidate:*`` tag.
        """
        from src.sandbox.core.types import Leg

        orders: list[Order] = []
        for instr, qty in list(self.portfolio.positions.items()):
            if qty == 0:
                continue
            tag = self.portfolio.dominant_tag(instr) or f"liquidate:{getattr(instr, 'symbol', '?')}"
            orders.append(Order(legs=(Leg(instr, -qty),), tag=tag))
        return orders


def run_sandbox(
    config: SandboxConfig,
    strategy: Strategy,
) -> Result:
    """Convenience entry point: build a harness and run it.

    Args:
        config: Run configuration.
        strategy: Strategy instance.

    Returns:
        The :class:`Result`.
    """
    return Harness(config, strategy).run()