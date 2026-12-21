"""Tests for Finnhub news tools."""

from __future__ import annotations

import pytest

from src.finnhub_news import (
    FinnhubCompanyNews,
    FinnhubMarketNews,
    FinnhubNews,
    format_company_news,
    format_company_news_for_sentiment,
    format_market_news,
    get_company_news,
)


class TestFinnhubNewsModels:
    def test_finnhub_news_creation(self):
        news = FinnhubNews(
            headline="AAPL beats earnings",
            source="Bloomberg",
            summary="Apple reported Q4 earnings above consensus",
            url="https://example.com",
            related="AAPL",
            category="earnings",
            datetime=1700000000,
            datetime_iso="2023-11-14T22:13:20+00:00",
        )
        assert news.headline == "AAPL beats earnings"
        assert news.source == "Bloomberg"
        assert news.category == "earnings"

    def test_finnhub_company_news_creation(self):
        news = FinnhubCompanyNews(
            ticker="AAPL",
            total_count=5,
            articles=[
                FinnhubNews(headline="Article 1", source="Reuters"),
                FinnhubNews(headline="Article 2", source="CNBC"),
            ],
        )
        assert news.ticker == "AAPL"
        assert news.total_count == 5
        assert len(news.articles) == 2

    def test_finnhub_market_news_creation(self):
        news = FinnhubMarketNews(
            total_count=10,
            articles=[
                FinnhubNews(headline="Fed rate decision", source="WSJ"),
            ],
        )
        assert news.total_count == 10
        assert len(news.articles) == 1


class TestFormatCompanyNews:
    def test_with_articles(self):
        news = FinnhubCompanyNews(
            ticker="AAPL",
            articles=[
                FinnhubNews(
                    headline="Apple reports strong Q4",
                    source="Bloomberg",
                    datetime_iso="2023-11-14T22:13:20+00:00",
                ),
                FinnhubNews(
                    headline="New AI features announced",
                    source="CNBC",
                ),
            ],
        )
        result = format_company_news(news)
        assert "AAPL" in result
        assert "Apple reports strong Q4" in result
        assert "Bloomberg" in result
        assert "2 articles" in result

    def test_no_articles(self):
        news = FinnhubCompanyNews(ticker="TSLA")
        result = format_company_news(news)
        assert "No articles found" in result


class TestFormatCompanyNewsForSentiment:
    def test_with_articles_and_summaries(self):
        news = FinnhubCompanyNews(
            ticker="MSFT",
            articles=[
                FinnhubNews(
                    headline="Microsoft Azure growth accelerates",
                    source="Reuters",
                    summary="Azure cloud revenue grew 31% year-over-year, beating estimates",
                ),
            ],
        )
        result = format_company_news_for_sentiment(news)
        assert "MSFT" in result
        assert "Microsoft Azure growth accelerates" in result
        assert "Azure cloud revenue grew" in result

    def test_long_summary_truncation(self):
        long_summary = "This is a very long summary that should be truncated at 200 characters. " * 5
        news = FinnhubCompanyNews(
            ticker="GOOGL",
            articles=[
                FinnhubNews(
                    headline="Google news",
                    source="Test",
                    summary=long_summary,
                ),
            ],
        )
        result = format_company_news_for_sentiment(news)
        assert "..." in result  # Should show truncation marker
        assert "Google news" in result

    def test_no_articles(self):
        news = FinnhubCompanyNews(ticker="TSLA")
        result = format_company_news_for_sentiment(news)
        assert "None available" in result
        assert "TSLA" in result


class TestFormatMarketNews:
    def test_with_articles(self):
        news = FinnhubMarketNews(
            articles=[
                FinnhubNews(
                    headline="Fed holds rates steady",
                    source="WSJ",
                    datetime_iso="2023-11-14",
                ),
            ],
        )
        result = format_market_news(news)
        assert "Fed holds rates steady" in result
        assert "WSJ" in result
        assert "1 articles" in result

    def test_no_articles(self):
        news = FinnhubMarketNews()
        result = format_market_news(news)
        assert "No recent articles found" in result


class TestGetCompanyNews:
    def test_returns_empty_when_no_api_key(self, monkeypatch, tmp_path):
        """Without an API key, should return empty news object.

        Simulates a missing key by stubbing the client factory — the old
        version asserted on the developer's real .env, which made this
        test fail on any machine with FINNHUB_API_KEY configured.
        """
        from src.finnhub_news import tools

        monkeypatch.setattr(tools, "_get_finnhub_client", lambda: None)
        news = tools.get_company_news("AAPL", days=5, db_path=str(tmp_path / "n.db"))
        assert news.ticker == "AAPL"
        assert news.articles == []
