"""Capitol Trades scraper — politician stock trade data from capitoltrades.com.

Async-first scraper with rate limiting, filtering, analytics, and
SQLite + ChromaDB persistence.

Usage::

    from src.capitol import CapitolTrades

    async def main():
        capitol = CapitolTrades()

        # Scrape trades (sequential, rate-limited)
        trades = await capitol.scrape_trades(limit=50)

        # Filter by stock
        apple_trades = await capitol.get_politician_trades(symbol="AAPL")

        # Stats
        stats = await capitol.get_politician_stats("Nancy Pelosi")

        # Persistence
        capitol.storage.save_trades(trades)

    asyncio.run(main())
"""

from .filters import get_all_trades_with_filters
from .models import (
    AssetStats,
    BuyMomentumResult,
    PartyBuyMomentum,
    PoliticianStats,
    TopTradedAsset,
    TopTradedResult,
    Trade,
    TradeStats,
)
from .scraper import CapitolTradesScraper
from .stats import (
    get_asset_stats,
    get_buy_momentum_assets,
    get_party_buy_momentum,
    get_politician_stats,
    get_top_traded_assets,
)
from .storage import CapitolTradesStorage


class CapitolTrades:
    """High-level interface to the capitol trades scraper.

    Combines the scraper, ID resolution/filters, analytics, and
    storage into a single class with sensible defaults for rate
    limiting to avoid being blocked.

    Args:
        max_concurrent: Max parallel HTTP requests (default 2).
        min_delay_sec: Min delay between requests in seconds (default 1.5).
        max_delay_sec: Max delay between requests in seconds (default 3.0).
        max_retries: Retry attempts per request (default 3).
        sqlite_path: Optional path to SQLite database.
        chroma_path: Optional path to ChromaDB storage.
        chroma_collection: ChromaDB collection name.
    """

    def __init__(
        self,
        max_concurrent: int = 2,
        min_delay_sec: float = 1.5,
        max_delay_sec: float = 3.0,
        max_retries: int = 3,
        sqlite_path: str | None = None,
        chroma_path: str | None = None,
        chroma_collection: str = "capitol_trades",
    ) -> None:
        self.scraper = CapitolTradesScraper(
            max_concurrent=max_concurrent,
            min_delay_sec=min_delay_sec,
            max_delay_sec=max_delay_sec,
            max_retries=max_retries,
        )
        self.storage = CapitolTradesStorage(
            sqlite_path=sqlite_path,
            chroma_path=chroma_path,
            chroma_collection=chroma_collection,
        )

    async def scrape_trades(
        self,
        limit: int = 50,
        *,
        save: bool = True,
    ) -> list[Trade]:
        """Scrape the latest trades from capitoltrades.com.

        Uses sequential page fetching with delays to avoid being blocked.

        Args:
            limit: Maximum number of trades to return.
            save: Whether to persist trades to SQLite + ChromaDB.

        Returns:
            List of Trade objects.
        """
        trades = await self.scraper.scrape_all(limit=limit, sequential=True)
        if save:
            self.storage.save_trades(trades)
        return trades

    async def get_politician_trades(
        self,
        politician: str,
        days: int = 90,
        limit: int = 50,
    ) -> dict:
        """Get trades filtered by politician name.

        Resolves the politician name to an ID, builds a filtered URL,
        and fetches trades sequentially with delays.

        Args:
            politician: Politician name (e.g., "Nancy Pelosi").
            days: Lookback period in days.
            limit: Maximum trades to return.

        Returns:
            Dict with filters and trade list.
        """
        return await get_all_trades_with_filters(
            self.scraper,
            politician=politician,
            days=days,
            limit=limit,
        )

    async def get_issuer_trades(
        self,
        symbol: str,
        days: int = 90,
        limit: int = 50,
    ) -> dict:
        """Get trades filtered by ticker symbol or issuer name.

        Resolves the symbol to an issuer ID, builds a filtered URL,
        and fetches trades sequentially with delays.

        Args:
            symbol: Ticker symbol or issuer name (e.g., "AAPL").
            days: Lookback period in days.
            limit: Maximum trades to return.

        Returns:
            Dict with filters and trade list.
        """
        return await get_all_trades_with_filters(
            self.scraper,
            symbol=symbol,
            days=days,
            limit=limit,
        )

    async def get_top_traded_assets(
        self,
        limit: int = 10,
        days: int = 90,
    ) -> TopTradedResult:
        """Get the most traded assets by politician activity.

        Args:
            limit: Maximum assets to return (default 10).
            days: Lookback period in days.

        Returns:
            TopTradedResult with ranked assets.
        """
        return await get_top_traded_assets(self.scraper, limit=limit, days=days)

    async def get_politician_stats(
        self,
        politician: str,
        days: int = 90,
    ) -> PoliticianStats:
        """Get trading statistics for a specific politician.

        Args:
            politician: Politician name.
            days: Lookback period in days.

        Returns:
            PoliticianStats with detailed breakdown.
        """
        return await get_politician_stats(self.scraper, politician, days=days)

    async def get_asset_stats(
        self,
        symbol: str,
        days: int = 90,
    ) -> AssetStats:
        """Get trading statistics for a specific asset.

        Args:
            symbol: Ticker symbol or asset name.
            days: Lookback period in days.

        Returns:
            AssetStats with detailed breakdown.
        """
        return await get_asset_stats(self.scraper, symbol, days=days)

    async def get_buy_momentum_assets(
        self,
        limit: int = 10,
        days: int = 90,
    ) -> BuyMomentumResult:
        """Get assets with high buy momentum from politician activity.

        Returns assets where politicians are net buyers.

        Args:
            limit: Maximum assets to return (default 10).
            days: Lookback period in days.

        Returns:
            BuyMomentumResult with ranked assets.
        """
        return await get_buy_momentum_assets(self.scraper, limit=limit, days=days)

    async def get_party_buy_momentum(
        self,
        limit: int = 5,
        days: int = 90,
    ) -> PartyBuyMomentum:
        """Get buy momentum broken down by political party.

        Categorizes assets into consensus, democrat favorites,
        and republican favorites.

        Args:
            limit: Maximum assets per category (default 5).
            days: Lookback period in days.

        Returns:
            PartyBuyMomentum with consensus and party-favorite lists.
        """
        return await get_party_buy_momentum(self.scraper, limit=limit, days=days)

    def query_saved_trades(
        self,
        symbol: str | None = None,
        politician: str | None = None,
        action: str | None = None,
        party: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        limit: int = 100,
    ) -> list[dict]:
        """Query saved trades from SQLite.

        Args:
            symbol: Filter by ticker symbol.
            politician: Filter by politician name (partial match).
            action: Filter by action (BUY, SELL, RECEIVE, EXCHANGE).
            party: Filter by party (DEMOCRAT, REPUBLICAN).
            start_date: Filter trades on or after this date (YYYY-MM-DD).
            end_date: Filter trades on or before this date (YYYY-MM-DD).
            limit: Maximum results to return.

        Returns:
            List of trade dicts.
        """
        return self.storage.query_trades(
            symbol=symbol,
            politician=politician,
            action=action,
            party=party,
            start_date=start_date,
            end_date=end_date,
            limit=limit,
        )

    def get_total_trades_saved(self) -> int:
        """Return total number of trades saved in the database."""
        return self.storage.get_total_count()

    def get_scrape_metadata(self) -> dict:
        """Retrieve scraper metadata from the database."""
        return self.storage.get_metadata()


__all__ = [
    "CapitolTrades",
    "CapitolTradesScraper",
    "CapitolTradesStorage",
    "Trade",
    "TradeStats",
    "TopTradedResult",
    "TopTradedAsset",
    "PoliticianStats",
    "AssetStats",
    "BuyMomentumResult",
    "PartyBuyMomentum",
    "get_all_trades_with_filters",
]
