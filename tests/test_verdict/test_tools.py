"""Tests for verdict formatting tools."""

from __future__ import annotations

from src.agents.verdict.state import FundamentalResult, NewsResult, TechnicalResult
from src.agents.verdict.tools import build_verdict_context, format_valuation_lines
from src.fundamentals.runway import CashRunway


def _tech() -> TechnicalResult:
    return TechnicalResult(
        ticker="AAPL",
        signal="bullish",
        strength=0.67,
        key_levels=["SMA20: $190.00"],
        current_price=195.0,
        raw_summary="[AAPL] Price: $195.00 | ADX=24.0",
    )


def _fund() -> FundamentalResult:
    return FundamentalResult(
        ticker="AAPL",
        pe_ratio=28.5,
        fcf_yield=0.045,
        base_eps_fair_value=210.0,
        base_eps_upside_pct=7.7,
        base_fcf_fair_value=205.0,
        base_fcf_upside_pct=5.1,
        ttm_eps=6.5,
        eps_5y_avg=5.8,
        peak_indicator="NORMAL",
        raw_summary="[AAPL] P/E=28.5 | FCF Yld=4.5%",
    )


def _news() -> NewsResult:
    return NewsResult(
        ticker="AAPL",
        news_text="Apple announces new AI features",
        news_count=3,
        capitol_buys=2,
        capitol_sells=0,
        capitol_net_buys=2,
    )


class TestBuildVerdictContext:
    def test_contains_all_sections(self):
        context = build_verdict_context(_tech(), _fund(), _news())
        assert "TECHNICAL / PROJECTION" in context
        assert "FUNDAMENTALS / VALUATION" in context
        assert "RECENT NEWS" in context
        assert "$195.00" in context
        assert "P/E=28.5" in context
        assert "Apple announces" in context

    def test_capitol_line_when_trades_present(self):
        context = build_verdict_context(_tech(), _fund(), _news())
        assert "buys=2, sells=0" in context
        assert "+2" in context

    def test_capitol_line_when_unavailable(self):
        news = NewsResult(ticker="AAPL")
        context = build_verdict_context(_tech(), _fund(), news)
        assert "unavailable" in context

    def test_no_news_text(self):
        news = NewsResult(ticker="AAPL")
        context = build_verdict_context(_tech(), _fund(), news)
        assert "No news available." in context


class TestFormatValuationLines:
    def test_includes_dcf_and_eps(self):
        lines = format_valuation_lines(_fund())
        joined = "\n".join(lines)
        assert "EPS DCF (Base)" in joined
        assert "$210.00" in joined
        assert "FCF DCF (Base)" in joined
        assert "FCF Yield" in joined
        assert "TTM EPS" in joined

    def test_empty_when_no_data(self):
        fund = FundamentalResult(ticker="AAPL")
        assert format_valuation_lines(fund) == []

    def test_runway_line_when_burning(self):
        fund = _fund()
        fund.runway = CashRunway(
            ticker="AAPL",
            liquid_assets=400e6,
            annual_burn=200e6,
            runway_years=2.0,
            burn_trend="STABLE",
            gate_passed=True,
        )
        joined = "\n".join(format_valuation_lines(fund))
        assert "Cash runway" in joined
        assert "2.0y" in joined

    def test_gate_fail_line(self):
        fund = _fund()
        fund.runway = CashRunway(
            ticker="AAPL",
            liquid_assets=50e6,
            annual_burn=200e6,
            runway_years=0.25,
            stress_reasons=["zero-growth runway 0.2y < 2y"],
            gate_passed=False,
        )
        joined = "\n".join(format_valuation_lines(fund))
        assert "Runway gate FAILED" in joined
        assert "zero-growth runway" in joined

    def test_no_line_without_burn(self):
        fund = _fund()
        fund.runway = CashRunway(
            ticker="AAPL", liquid_assets=9e9, annual_burn=0.0, gate_passed=True
        )
        joined = "\n".join(format_valuation_lines(fund))
        assert "runway" not in joined.lower()