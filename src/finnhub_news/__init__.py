"""Finnhub news integration module.

Provides company and market news from the Finnhub API with
Pydantic-typed data models for structured access.
"""

from .tools import (
    FinnhubCompanyNews,
    FinnhubMarketNews,
    FinnhubNews,
    fetch_company_news_range,
    format_company_news,
    format_company_news_for_sentiment,
    format_market_news,
    get_company_news,
    get_market_news,
)

__all__ = [
    "FinnhubCompanyNews",
    "FinnhubMarketNews",
    "FinnhubNews",
    "fetch_company_news_range",
    "format_company_news",
    "format_company_news_for_sentiment",
    "format_market_news",
    "get_company_news",
    "get_market_news",
]
