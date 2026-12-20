"""Tests for formatting tools in daily_prep."""

from __future__ import annotations

import pytest

from src.agents.daily_prep.state import (
    FundamentalResult,
    SentimentResult,
    TechnicalResult,
)
from src.agents.daily_prep.tools import (
    format_fundamental_summary,
    format_sentiment_input,
    format_sentiment_result,
    format_synthesis_input,
    format_technical_summary,
    format_verdict_input,
)


class TestFormatTechnicalSummary:
    def test_basic(self):
        r = TechnicalResult(
            ticker="AAPL", signal="bullish", strength=0.75,
            key_levels=["$190", "$195"], raw_summary="placeholder",
        )
        result = format_technical_summary(r, current_price=192.50)
        assert "AAPL" in result
        assert "Bullish" in result
        assert "75%" in result
        assert "$192.50" in result

    def test_no_price(self):
        r = TechnicalResult(
            ticker="MSFT", signal="bearish", strength=0.3,
            key_levels=[], raw_summary="placeholder",
        )
        result = format_technical_summary(r)
        assert "MSFT" in result
        assert "Bearish" in result

    def test_neutral(self):
        r = TechnicalResult(
            ticker="GOOGL", signal="neutral", strength=0.5,
            key_levels=[], raw_summary="placeholder",
        )
        result = format_technical_summary(r)
        assert "Neutral" in result


class TestFormatFundamentalSummary:
    def test_basic(self):
        r = FundamentalResult(
            ticker="AAPL", score=0.72, valuation_assessment="fair",
            valuation_gap_pct=-5.3, risk_level="low", raw_summary="placeholder",
        )
        result = format_fundamental_summary(r)
        assert "AAPL" in result
        assert "Fair" in result
        assert "-5.3%" in result

    def test_cheap_assessment(self):
        r = FundamentalResult(
            ticker="GOOGL", score=0.85, valuation_assessment="cheap",
            valuation_gap_pct=15.0, risk_level="medium", raw_summary="placeholder",
        )
        result = format_fundamental_summary(r)
        assert "Cheap" in result
        assert "+15.0%" in result

    def test_unknown(self):
        r = FundamentalResult(
            ticker="TSLA", score=0.5, valuation_assessment="unknown",
            valuation_gap_pct=0.0, risk_level="high", raw_summary="placeholder",
        )
        result = format_fundamental_summary(r)
        assert "Unknown" in result


class TestFormatSentimentResult:
    def test_bullish(self):
        r = SentimentResult(
            ticker="AAPL", sentiment_score=0.5,
            summary="Very positive", key_catalysts=["Earnings beat"],
            capitol_net_buys=5, raw_summary="",
        )
        result = format_sentiment_result(r)
        assert "Bullish" in result
        assert "+0.50" in result

    def test_bearish(self):
        r = SentimentResult(
            ticker="TSLA", sentiment_score=-0.4,
            summary="Negative outlook", key_catalysts=[],
            capitol_net_buys=-2, raw_summary="",
        )
        result = format_sentiment_result(r)
        assert "Bearish" in result
        assert "-0.40" in result

    def test_neutral(self):
        r = SentimentResult(
            ticker="MSFT", sentiment_score=0.1,
            summary="Mixed signals", key_catalysts=[],
            capitol_net_buys=0, raw_summary="",
        )
        result = format_sentiment_result(r)
        assert "Neutral" in result


class TestFormatSentimentInput:
    def test_with_all_data(self):
        company_news = "Company News (AAPL) — last 5 days:\n- AAPL beats earnings expectations [Bloomberg]"

        result = format_sentiment_input(
            company_news=company_news,
            capitol=None,
            tech_signal="bullish",
            fund_score=0.75,
        )
        assert "bullish" in result
        assert "0.75" in result
        assert "Company News" in result
        assert "AAPL" in result

    def test_with_empty_data(self):
        company_news = "Company news for MSFT: None available in last 5 days"

        result = format_sentiment_input(
            company_news=company_news,
            capitol=None,
            tech_signal="neutral",
            fund_score=0.5,
        )
        assert "neutral" in result
        assert "0.50" in result
        assert "None available" in result


class TestFormatSynthesisInput:
    def test_combines_all(self):
        tech = "[AAPL] Signal: Bullish (75%)"
        fund = "[AAPL] Score: 72% | Valuation: Fair"
        sent = "[AAPL] Sentiment: Bullish (+0.30)"

        result = format_synthesis_input(tech, fund, sent)
        assert "Bullish" in result
        assert "72%" in result
        assert "+0.30" in result


class TestFormatVerdictInput:
    def test_basic(self):
        result = format_verdict_input(
            ticker="AAPL",
            signal="bullish",
            strength=0.75,
            score=0.72,
            valuation_gap_pct=-5.0,
            sentiment_score=0.3,
            risk_level="low",
        )
        assert "AAPL" in result
        assert "bullish" in result
        assert "0.75" in result
        assert "-5.0%" in result
        assert "low" in result
