"""Pydantic v2 data models for capitol trades scraper."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class Politician(BaseModel):
    """Politician information from a trade."""

    name: str
    party: str
    chamber: str
    state: str


class Issuer(BaseModel):
    """Stock/ETF/bond issuer information."""

    name: str
    ticker: str


class TradeDates(BaseModel):
    """Dates associated with a trade."""

    disclosure_date: str = Field(description="Date trade was disclosed/published")
    trade_date: str = Field(description="Date trade was executed")
    reporting_gap_days: int = Field(description="Days between trade and disclosure")


class Trade(BaseModel):
    """A single politician stock trade."""

    politician: Politician
    issuer: Issuer
    dates: TradeDates
    owner: str
    action: str
    size_range: str
    price: Optional[float] = None

    @property
    def symbol(self) -> str:
        """Return the issuer ticker symbol."""
        return self.issuer.ticker

    @property
    def politician_name(self) -> str:
        """Return the politician's name."""
        return self.politician.name


class TradeStats(BaseModel):
    """Aggregate statistics for the capitoltrades site."""

    total_trades: int
    total_filings: int
    total_volume: str
    total_politicians: int
    total_issuers: int


class PaginatedResult(BaseModel):
    """Pagination metadata from a trades page."""

    current_page: int
    total_pages: int


class TopTradedAsset(BaseModel):
    """Most traded asset ranked by volume."""

    issuer: str
    ticker: str
    trade_count: int


class MomentumAsset(BaseModel):
    """Asset with buy momentum metrics."""

    rank: int
    issuer: str
    ticker: str
    buys: int
    sells: int
    net_buys: int
    buy_sell_ratio: float
    total_transactions: int


class PartyBreakdown(BaseModel):
    """Buy/sell activity broken down by party."""

    issuer: str
    ticker: str
    democrats: dict
    republicans: dict
    score: int
    rank: int


class PoliticianStats(BaseModel):
    """Trading statistics for a specific politician."""

    politician: str
    days: int
    total_trades: int
    buys: int
    sells: int
    receives: int
    exchanges: int
    buy_sell_ratio: float
    most_traded_assets: list[dict]


class AssetStats(BaseModel):
    """Trading statistics for a specific asset."""

    symbol: str
    days: int
    total_trades: int
    buys: int
    sells: int
    receives: int
    exchanges: int
    buy_sell_ratio: float
    most_active_traders: list[dict]


class PartyBuyMomentum(BaseModel):
    """Buy momentum broken down by political party."""

    limit: int
    days: int
    disclaimer: str
    consensus: list[MomentumAsset]
    democrat_favorites: list[MomentumAsset]
    republican_favorites: list[MomentumAsset]


class BuyMomentumResult(BaseModel):
    """Assets with high buy momentum from politician activity."""

    limit: int
    days: int
    total_assets: int
    disclaimer: str
    assets: list[MomentumAsset]


class TopTradedResult(BaseModel):
    """Top traded assets by politician activity."""

    limit: int
    days: int
    total_assets: int
    assets: list[TopTradedAsset]


class TradesResponse(BaseModel):
    """Response from querying politician trades."""

    filters: dict
    total_trades: int
    trades: list[Trade]
