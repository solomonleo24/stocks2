"""QuoteSource / MarketSource seams (step 1-2).

Synthetic wrappers delegate to today's ChainBuilder/MarketData — no
behavior change. LiveQuoteSource resolves Option -> RH option_id UUIDs
via get_option_instruments and quotes via get_option_quotes.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import date as date_type
from typing import Any

from src.sandbox.core.types import Instrument, Option, Quote, Right, Stock
from src.sandbox.data.market import MarketData
from src.sandbox.pricing.chain import ChainBuilder, stock_quote
from src.sandbox.promotion.rh_types import BrokerClient


class QuoteSource(ABC):
    """Prices one instrument on one date."""

    @abstractmethod
    def quote(self, instrument: Instrument, d: date_type) -> Quote:
        """Return a Quote for ``instrument`` as of ``d``."""

    def chain(self, d: date_type, min_dte: int = 1, max_dte: int = 365) -> tuple[Option, ...]:
        """Live contracts in DTE range (synthetic only; live uses instruments)."""
        raise NotImplementedError


class MarketSource(ABC):
    """Bars / spot / RV. Live history stays yfinance (decision Q2)."""

    symbol: str

    @abstractmethod
    def spot(self, d: date_type) -> float: ...

    @abstractmethod
    def realized_vol(self, d: date_type, window: int = 30) -> float: ...

    @abstractmethod
    def history(self, d: date_type, lookback: int | None = None) -> Any: ...


class SyntheticQuoteSource(QuoteSource):
    """Wrap a ChainBuilder: identical pricing to the backtest."""

    def __init__(self, chain: ChainBuilder, market: MarketData) -> None:
        self._chain = chain
        self._market = market

    def quote(self, instrument: Instrument, d: date_type) -> Quote:
        if isinstance(instrument, Option):
            return self._chain.quote(instrument, d)
        return stock_quote(self._market, d)

    def chain(self, d: date_type, min_dte: int = 1, max_dte: int = 365) -> tuple[Option, ...]:
        return self._chain.chain(d, min_dte, max_dte)


class SyntheticMarketSource(MarketSource):
    """Wrap MarketData (yfinance history)."""

    def __init__(self, market: MarketData) -> None:
        self._market = market
        self.symbol = market.symbol

    def spot(self, d: date_type) -> float:
        return self._market.spot(d)

    def realized_vol(self, d: date_type, window: int = 30) -> float:
        return self._market.realized_vol(d, window)

    def history(self, d: date_type, lookback: int | None = None) -> Any:
        return self._market.history(d, lookback)


def _option_key(opt: Option) -> str:
    return f"{opt.symbol}|{opt.expiry.isoformat()}|{opt.strike}|{opt.right.value}"


class LiveQuoteSource(QuoteSource):
    """RH-backed quotes + Option -> option_id UUID resolution.

    Args:
        client: BrokerClient.
        symbol: Underlying.
        market: MarketData for history/spot fallback (Q2).
    """

    def __init__(self, client: BrokerClient, symbol: str, market: MarketData | None = None) -> None:
        self._client = client
        self.symbol = symbol
        self._market = market
        self._uuid: dict[Option, str] = {}
        self._by_uuid: dict[str, Option] = {}

    def resolve(self, option: Option) -> str:
        """Return the RH option_id for ``option`` (cached)."""
        if option in self._uuid:
            return self._uuid[option]
        data = self._client.get_option_instruments(
            chain_symbol=option.symbol,
            expiration_dates=option.expiry.isoformat(),
            strike_price=f"{option.strike:.4f}",
            type=option.right.value,
            state="active",
        )
        for inst in data.get("instruments") or []:
            if not inst:
                continue
            try:
                strike = float(inst.get("strike_price"))
            except (TypeError, ValueError):
                continue
            if strike == option.strike and inst.get("expiration_date") == option.expiry.isoformat() \
                    and inst.get("type") == option.right.value:
                self._uuid[option] = inst["id"]
                self._by_uuid[inst["id"]] = option
                return inst["id"]
        raise LookupError(f"no active RH instrument for {option}")

    def instrument_map(self) -> dict[str, Option]:
        """Known option_id -> Option map (for position keying)."""
        return dict(self._by_uuid)

    def quote(self, instrument: Instrument, d: date_type) -> Quote:
        if isinstance(instrument, Stock):
            data = self._client.get_equity_quotes(symbols=[instrument.symbol])
            for entry in data.get("results") or []:
                q = entry.get("quote") or {}
                bid, ask = float(q.get("bid_price") or 0), float(q.get("ask_price") or 0)
                last = float(q.get("last_trade_price") or 0)
                mid = (bid + ask) / 2 if bid and ask else last
                return Quote(bid=bid, ask=ask, mid=mid, iv=0.0, delta=1.0, theta=0.0)
            raise LookupError(f"no live equity quote for {instrument.symbol}")
        oid = self.resolve(instrument)
        data = self._client.get_option_quotes(instrument_ids=[oid])
        for entry in data.get("results") or []:
            q = entry.get("quote") or {}
            if q.get("instrument_id") != oid:
                continue
            bid, ask = float(q.get("bid_price") or 0), float(q.get("ask_price") or 0)
            mid = float(q.get("mark_price") or ((bid + ask) / 2 if bid and ask else 0))
            return Quote(
                bid=bid, ask=ask, mid=mid,
                iv=float(q.get("implied_volatility") or 0),
                delta=float(q.get("delta") or 0),
                theta=float(q.get("theta") or 0),
            )
        raise LookupError(f"no live quote for {instrument}")

    def spot(self, d: date_type) -> float:
        """Live spot via equity quote; falls back to MarketData if given."""
        try:
            return self.quote(Stock(self.symbol), d).mid
        except LookupError:
            if self._market is not None:
                return self._market.spot(d)
            raise
