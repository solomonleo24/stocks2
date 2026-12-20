"""Tests for state dataclasses and DailyState TypedDict."""

from __future__ import annotations

import pytest

from src.agents.daily_prep.state import (
    DailyState,
    FundamentalResult,
    SentimentResult,
    SynthesisResult,
    TechnicalResult,
    VerdictResult,
)


class TestTechnicalResult:
    def test_create(self):
        r = TechnicalResult(
            ticker="AAPL",
            signal="bullish",
            strength=0.75,
            key_levels=["$190", "$195", "$200"],
            raw_summary="[AAPL] Signal: Bullish (75%)",
        )
        assert r.ticker == "AAPL"
        assert r.signal == "bullish"
        assert r.strength == 0.75
        assert r.key_levels == ["$190", "$195", "$200"]

    def test_defaults(self):
        r = TechnicalResult(
            ticker="MSFT", signal="neutral", strength=0.5,
            key_levels=[], raw_summary="neutral",
        )
        assert r.signal == "neutral"
        assert r.strength == 0.5


class TestFundamentalResult:
    def test_create(self):
        r = FundamentalResult(
            ticker="GOOGL",
            score=0.72,
            valuation_assessment="fair",
            valuation_gap_pct=-5.3,
            risk_level="low",
            raw_summary="[GOOGL] Score: 72%",
        )
        assert r.ticker == "GOOGL"
        assert r.score == 0.72
        assert r.valuation_assessment == "fair"
        assert r.valuation_gap_pct == -5.3
        assert r.risk_level == "low"

    def test_with_valuation_details(self):
        r = FundamentalResult(
            ticker="AAPL",
            score=0.80,
            valuation_assessment="cheap",
            valuation_gap_pct=12.5,
            risk_level="low",
            base_eps_fair_value=210.00,
            base_eps_upside_pct=12.5,
            base_fcf_fair_value=220.50,
            base_fcf_upside_pct=18.0,
            bear_eps_fair_value=185.00,
            bull_eps_fair_value=240.00,
            fcf_yield=0.045,
            raw_summary="[AAPL] P/E=28.5 | FCF Yld=4.5% | EPS-DCF=$210.00(+13%)",
        )
        assert r.base_eps_fair_value == 210.00
        assert r.base_fcf_fair_value == 220.50
        assert r.bear_eps_fair_value == 185.00
        assert r.bull_eps_fair_value == 240.00
        assert r.fcf_yield == 0.045


class TestSentimentResult:
    def test_create(self):
        r = SentimentResult(
            ticker="TSLA",
            sentiment_score=0.3,
            summary="Cautiously positive",
            key_catalysts=["Earnings beat", "Guidance raised"],
            capitol_net_buys=3,
            raw_summary="",
        )
        assert r.sentiment_score == 0.3
        assert r.key_catalysts == ["Earnings beat", "Guidance raised"]
        assert r.capitol_net_buys == 3

    def test_with_finnhub_source(self):
        r = SentimentResult(
            ticker="AAPL",
            sentiment_score=0.5,
            summary="Positive on product cycle",
            key_catalysts=["AI features announcement"],
            capitol_net_buys=2,
            news_source="finnhub",
            raw_summary="",
        )
        assert r.news_source == "finnhub"


class TestSynthesisResult:
    def test_create(self):
        r = SynthesisResult(
            ticker="AAPL",
            narrative="AAPL trades near highs...",
            recent_moves="Up 2% on volume",
            news_highlights=["New product launch", "AI features"],
            sentiment_label="bullish",
            key_risks=["China risk", "Valuation"],
        )
        assert r.narrative == "AAPL trades near highs..."
        assert r.sentiment_label == "bullish"


class TestVerdictResult:
    def test_create(self):
        r = VerdictResult(
            ticker="MSFT",
            action="BUY",
            confidence=0.75,
            target_price=450.0,
            stop_loss=400.0,
            risk_factors=["Rate sensitivity"],
            rationale="Undervalued with positive setup",
        )
        assert r.action == "BUY"
        assert r.confidence == 0.75
        assert r.target_price == 450.0
        assert r.stop_loss == 400.0

    def test_null_targets(self):
        r = VerdictResult(
            ticker="META",
            action="WATCH",
            confidence=0.3,
            target_price=None,
            stop_loss=None,
            risk_factors=["Unclear"],
            rationale="Waiting for catalyst",
        )
        assert r.target_price is None
        assert r.stop_loss is None


class TestDailyState:
    def test_state_structure(self):
        """DailyState should accept all expected keys."""
        state: DailyState = {
            "date": "2025-01-19",
            "tickers": ["AAPL", "MSFT"],
            "technical": {},
            "fundamentals": {},
            "news_sentiment": {},
            "synthesis": {},
            "verdict": {},
            "base_url_b": "http://localhost:8080/v1",
            "model_name_b": "/path/to/model.gguf",
            "errors": [],  # errors is now a list of (ticker, msg) tuples
        }
        assert state["date"] == "2025-01-19"
        assert state["tickers"] == ["AAPL", "MSFT"]
