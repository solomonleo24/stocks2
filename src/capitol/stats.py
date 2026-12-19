"""Aggregation and analytics functions for capitol trades data.

Provides high-level analysis tools on top of the scraped trade data:
- Top traded assets by volume
- Politician trading statistics
- Asset trading statistics
- Buy momentum analysis
- Party buy momentum analysis

All functions use the CapitolTradesScraper to fetch data and perform
in-memory aggregation with rate limiting to avoid excessive requests.
"""

from __future__ import annotations

from collections import Counter

from .filters import build_trades_url, resolve_issuer_id, resolve_politician_id
from .models import (
    AssetStats,
    BuyMomentumResult,
    MomentumAsset,
    PartyBuyMomentum,
    PoliticianStats,
    TopTradedAsset,
    TopTradedResult,
    Trade,
)
from .scraper import CapitolTradesScraper


async def get_top_traded_assets(
    scraper: CapitolTradesScraper,
    limit: int = 10,
    days: int = 90,
) -> TopTradedResult:
    """Get the most traded assets by politician activity.

    Fetches all trades in the time window, groups by issuer, and
    returns the top N by trade count.

    Args:
        scraper: CapitolTradesScraper instance.
        limit: Maximum assets to return (default 10, max 50).
        days: Lookback period in days.

    Returns:
        TopTradedResult with ranked list of assets.
    """
    url = build_trades_url(days=days)
    trades = await scraper.scrape_all(url, limit=500, sequential=True)

    # Group by issuer name, track ticker
    issuer_counts: dict[str, dict] = {}
    for trade in trades:
        name = trade.issuer.name
        if name not in issuer_counts:
            issuer_counts[name] = {"count": 0, "ticker": trade.issuer.ticker}
        issuer_counts[name]["count"] += 1
        if trade.issuer.ticker and trade.issuer.ticker != "N/A":
            issuer_counts[name]["ticker"] = trade.issuer.ticker

    sorted_assets = sorted(
        issuer_counts.items(),
        key=lambda x: x[1]["count"],
        reverse=True,
    )[:limit]

    assets = [
        TopTradedAsset(
            issuer=name,
            ticker=data["ticker"],
            trade_count=data["count"],
        )
        for name, data in sorted_assets
    ]

    return TopTradedResult(
        limit=limit,
        days=days,
        total_assets=len(assets),
        assets=assets,
    )


async def get_politician_stats(
    scraper: CapitolTradesScraper,
    politician: str,
    days: int = 90,
) -> PoliticianStats:
    """Get trading statistics for a specific politician.

    Resolves the politician name to an ID, fetches their trades,
    and computes buy/sell/receive/exchange counts, ratios, and
    most traded assets.

    Args:
        scraper: CapitolTradesScraper instance.
        politician: Politician name.
        days: Lookback period in days.

    Returns:
        PoliticianStats with detailed breakdown.
    """
    pol_id = await resolve_politician_id(scraper, politician)
    url = build_trades_url(politician=pol_id, days=days)
    trades = await scraper.scrape_all(url, limit=200, sequential=True)

    buys = sum(1 for t in trades if t.action.lower() == "buy")
    sells = sum(1 for t in trades if t.action.lower() == "sell")
    receives = sum(1 for t in trades if t.action.lower() == "receive")
    exchanges = sum(1 for t in trades if t.action.lower() == "exchange")

    if sells > 0:
        buy_sell_ratio = round(buys / sells, 2)
    elif buys > 0:
        buy_sell_ratio = float(buys)
    else:
        buy_sell_ratio = 0.0

    # Most traded assets
    asset_counter: Counter = Counter()
    asset_tickers: dict[str, str] = {}
    for trade in trades:
        name = trade.issuer.name
        asset_counter[name] += 1
        if trade.issuer.ticker and trade.issuer.ticker != "N/A":
            asset_tickers[name] = trade.issuer.ticker

    most_traded = [
        {
            "issuer": name,
            "ticker": asset_tickers.get(name, "N/A"),
            "transaction_count": count,
        }
        for name, count in asset_counter.most_common(10)
    ]

    return PoliticianStats(
        politician=politician,
        days=days,
        total_trades=len(trades),
        buys=buys,
        sells=sells,
        receives=receives,
        exchanges=exchanges,
        buy_sell_ratio=buy_sell_ratio,
        most_traded_assets=most_traded,
    )


async def get_asset_stats(
    scraper: CapitolTradesScraper,
    symbol: str,
    days: int = 90,
) -> AssetStats:
    """Get trading statistics for a specific asset.

    Resolves the symbol to an issuer ID, fetches trades, and
    computes stats with most active trader breakdown.

    Args:
        scraper: CapitolTradesScraper instance.
        symbol: Ticker symbol or asset name.
        days: Lookback period in days.

    Returns:
        AssetStats with detailed breakdown.
    """
    issuer_id = await resolve_issuer_id(scraper, symbol)
    url = build_trades_url(symbol=issuer_id, days=days)
    trades = await scraper.scrape_all(url, limit=200, sequential=True)

    buys = sum(1 for t in trades if t.action.lower() == "buy")
    sells = sum(1 for t in trades if t.action.lower() == "sell")
    receives = sum(1 for t in trades if t.action.lower() == "receive")
    exchanges = sum(1 for t in trades if t.action.lower() == "exchange")

    if sells > 0:
        buy_sell_ratio = round(buys / sells, 2)
    elif buys > 0:
        buy_sell_ratio = float(buys)
    else:
        buy_sell_ratio = 0.0

    # Most active traders
    trader_counter: Counter = Counter()
    trader_info: dict[str, dict] = {}
    for trade in trades:
        name = trade.politician.name
        trader_counter[name] += 1
        trader_info[name] = {
            "party": trade.politician.party,
            "chamber": trade.politician.chamber,
        }

    most_active = [
        {
            "politician": name,
            **trader_info[name],
            "transaction_count": count,
        }
        for name, count in trader_counter.most_common(10)
    ]

    return AssetStats(
        symbol=symbol,
        days=days,
        total_trades=len(trades),
        buys=buys,
        sells=sells,
        receives=receives,
        exchanges=exchanges,
        buy_sell_ratio=buy_sell_ratio,
        most_active_traders=most_active,
    )


async def get_buy_momentum_assets(
    scraper: CapitolTradesScraper,
    limit: int = 10,
    days: int = 90,
) -> BuyMomentumResult:
    """Get assets with high buy momentum from politician activity.

    Fetches all trades, groups by issuer, and returns assets where
    politicians are net buyers (buys > sells), sorted by ratio and
    volume.

    Args:
        scraper: CapitolTradesScraper instance.
        limit: Maximum assets to return (default 10, max 50).
        days: Lookback period in days.

    Returns:
        BuyMomentumResult with ranked assets.
    """
    url = build_trades_url(days=days)
    trades = await scraper.scrape_all(url, limit=500, sequential=True)

    # Group by issuer
    issuer_data: dict[str, dict] = {}
    for trade in trades:
        name = trade.issuer.name
        if name not in issuer_data:
            issuer_data[name] = {
                "ticker": trade.issuer.ticker,
                "buys": 0,
                "sells": 0,
                "total": 0,
            }
        issuer_data[name]["total"] += 1
        action = trade.action.lower()
        if action == "buy":
            issuer_data[name]["buys"] += 1
        elif action == "sell":
            issuer_data[name]["sells"] += 1

    # Filter net buyers and compute ratios
    net_buyers = []
    for name, data in issuer_data.items():
        if data["buys"] > data["sells"]:
            ratio = data["buys"] / data["sells"] if data["sells"] > 0 else float(data["buys"])
            net_buyers.append({
                "name": name,
                **data,
                "net_buys": data["buys"] - data["sells"],
                "buy_sell_ratio": round(ratio, 2),
            })

    # Sort by ratio desc, then by buys desc
    net_buyers.sort(key=lambda x: (x["buy_sell_ratio"], x["buys"]), reverse=True)

    # Add rank
    assets = []
    for i, asset in enumerate(net_buyers[:limit]):
        assets.append(MomentumAsset(
            rank=i + 1,
            issuer=asset["name"],
            ticker=asset["ticker"],
            buys=asset["buys"],
            sells=asset["sells"],
            net_buys=asset["net_buys"],
            buy_sell_ratio=asset["buy_sell_ratio"],
            total_transactions=asset["total"],
        ))

    return BuyMomentumResult(
        limit=limit,
        days=days,
        total_assets=len(assets),
        disclaimer=(
            "Shows assets where politicians are net buyers. "
            "Not investment advice."
        ),
        assets=assets,
    )


async def get_party_buy_momentum(
    scraper: CapitolTradesScraper,
    limit: int = 5,
    days: int = 90,
) -> PartyBuyMomentum:
    """Get buy momentum broken down by political party.

    Categorizes assets into:
    - Consensus: both parties are net buyers
    - Democrat favorites: net buyers, more Democrat activity
    - Republican favorites: net buyers, more Republican activity

    Args:
        scraper: CapitolTradesScraper instance.
        limit: Maximum assets per category (default 5, max 20).
        days: Lookback period in days.

    Returns:
        PartyBuyMomentum with consensus, dem fav, and rep fav lists.
    """
    url = build_trades_url(days=days)
    trades = await scraper.scrape_all(url, limit=500, sequential=True)

    # Group by issuer, split by party
    issuer_data: dict[str, dict] = {}
    for trade in trades:
        name = trade.issuer.name
        party = trade.politician.party.lower()
        action = trade.action.lower()

        if name not in issuer_data:
            issuer_data[name] = {
                "ticker": trade.issuer.ticker,
                "democrats": {"buys": 0, "sells": 0},
                "republicans": {"buys": 0, "sells": 0},
            }

        data = issuer_data[name]
        if "democrat" in party:
            target = data["democrats"]
        elif "republican" in party:
            target = data["republicans"]
        else:
            continue

        if action == "buy":
            target["buys"] += 1
        elif action == "sell":
            target["sells"] += 1

    consensus = []
    dem_favorites = []
    rep_favorites = []

    for name, data in issuer_data.items():
        dem_net = data["democrats"]["buys"] - data["democrats"]["sells"]
        rep_net = data["republicans"]["buys"] - data["republicans"]["sells"]
        dem_total = data["democrats"]["buys"] + data["democrats"]["sells"]
        rep_total = data["republicans"]["buys"] + data["republicans"]["sells"]

        dem_breakdown = {
            "buys": data["democrats"]["buys"],
            "sells": data["democrats"]["sells"],
            "net_buys": dem_net,
        }
        rep_breakdown = {
            "buys": data["republicans"]["buys"],
            "sells": data["republicans"]["sells"],
            "net_buys": rep_net,
        }

        # Consensus: both parties net buyers with significant activity
        if dem_net > 0 and rep_net > 0 and dem_total >= 2 and rep_total >= 2:
            consensus.append({
                "issuer": name,
                "ticker": data["ticker"],
                "democrats": dem_breakdown,
                "republicans": rep_breakdown,
                "score": dem_net + rep_net,
            })

        # Democrat favorites: net buyers, more Dem activity
        if dem_net > 0 and dem_total >= rep_total:
            dem_favorites.append({
                "issuer": name,
                "ticker": data["ticker"],
                "democrats": dem_breakdown,
                "republicans": rep_breakdown,
                "score": dem_net,
            })

        # Republican favorites: net buyers, more Rep activity
        if rep_net > 0 and rep_total >= dem_total:
            rep_favorites.append({
                "issuer": name,
                "ticker": data["ticker"],
                "democrats": dem_breakdown,
                "republicans": rep_breakdown,
                "score": rep_net,
            })

    # Sort each by score desc
    consensus.sort(key=lambda x: x["score"], reverse=True)
    dem_favorites.sort(key=lambda x: x["score"], reverse=True)
    rep_favorites.sort(key=lambda x: x["score"], reverse=True)

    def _to_momentum(lst: list, offset: int = 0) -> list[MomentumAsset]:
        return [
            MomentumAsset(
                rank=i + 1 + offset,
                issuer=item["issuer"],
                ticker=item["ticker"],
                buys=item["democrats"]["buys"] + item["republicans"]["buys"],
                sells=item["democrats"]["sells"] + item["republicans"]["sells"],
                net_buys=item["score"],
                buy_sell_ratio=0.0,
                total_transactions=(
                    item["democrats"]["buys"]
                    + item["democrats"]["sells"]
                    + item["republicans"]["buys"]
                    + item["republicans"]["sells"]
                ),
            )
            for i, item in enumerate(lst[:limit])
        ]

    return PartyBuyMomentum(
        limit=limit,
        days=days,
        disclaimer="Not investment advice.",
        consensus=_to_momentum(consensus, 0),
        democrat_favorites=_to_momentum(dem_favorites, 0),
        republican_favorites=_to_momentum(rep_favorites, 0),
    )
