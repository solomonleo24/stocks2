"""Tests for valuation multiples calculation."""

import pytest
from src.fundamentals.dataclass import (
    FinancialRaw,
    Fundamental,
    Profitability,
    Solvency,
    Efficiency,
    CashFlowQuality,
)
from src.fundamentals.valuation import ValuationMultiples


@pytest.fixture
def sample_fundamental():
    """Create a Fundamental object for testing."""
    raw = FinancialRaw(
        revenue=1000.0,
        net_income=150.0,
        eps_diluted=1.50,
        stockholders_equity=1000.0,
        total_debt=400.0,
        cash_and_cash_equivalents=200.0,
        operating_income=200.0,
        weighted_average_shares_basic=100.0,
        free_cash_flow=120.0,
        dividends_paid=30.0,
    )
    return Fundamental(
        ticker="TEST",
        company_name="Test Co",
        cik="12345",
        fiscal_year_end="2024-12-31",
        filing_date="2025-01-15",
        period_end_date="2024-12-31",
        financials=raw,
        profitability=Profitability.from_raw(raw),
        solvency=Solvency.from_raw(raw),
        efficiency=Efficiency.from_raw(raw),
        cash_flow_quality=CashFlowQuality.from_raw(raw),
    )


def test_market_cap(sample_fundamental):
    multiples = ValuationMultiples.from_fundamental(sample_fundamental, stock_price=100)
    assert multiples.market_cap == 100 * 100  # price * shares


def test_enterprise_value(sample_fundamental):
    multiples = ValuationMultiples.from_fundamental(sample_fundamental, stock_price=100)
    # EV = MC + Debt - Cash = 10000 + 400 - 200 = 10200
    assert multiples.enterprise_value == 10200


def test_pe_ratio(sample_fundamental):
    multiples = ValuationMultiples.from_fundamental(sample_fundamental, stock_price=100)
    # P/E = 100 / 1.50 = 66.67
    assert multiples.pe_ratio is not None
    assert abs(multiples.pe_ratio - 66.67) < 0.1


def test_pb_ratio(sample_fundamental):
    multiples = ValuationMultiples.from_fundamental(sample_fundamental, stock_price=100)
    # BVPS = 1000 / 100 = 10
    # P/B = 100 / 10 = 10
    assert multiples.pb_ratio == 10.0


def test_ev_revenue(sample_fundamental):
    multiples = ValuationMultiples.from_fundamental(sample_fundamental, stock_price=100)
    # EV/Revenue = 10200 / 1000 = 10.2
    assert multiples.ev_revenue == 10.2


def test_fcf_yield(sample_fundamental):
    multiples = ValuationMultiples.from_fundamental(sample_fundamental, stock_price=100)
    # FCF/share = 120 / 100 = 1.2
    # FCF Yield = 1.2 / 100 = 0.012
    assert multiples.fcf_yield == 0.012


def test_pfcf(sample_fundamental):
    multiples = ValuationMultiples.from_fundamental(sample_fundamental, stock_price=100)
    # FCF/share = 1.2
    # P/FCF = 100 / 1.2 = 83.33
    assert abs(multiples.pfcf - 83.33) < 0.1


def test_dividend_yield(sample_fundamental):
    multiples = ValuationMultiples.from_fundamental(sample_fundamental, stock_price=100)
    # Div/share = 30 / 100 = 0.30
    # Div Yield = 0.30 / 100 = 0.003
    assert multiples.dividend_yield == 0.003


def test_payout_ratio(sample_fundamental):
    multiples = ValuationMultiples.from_fundamental(sample_fundamental, stock_price=100)
    # Payout = 30 / 150 = 0.20
    assert multiples.payout_ratio == 0.2


def test_valuation_missing_shares():
    """Test that missing shares raises ValueError."""
    raw = FinancialRaw(revenue=100, eps_diluted=1.0)
    fund = Fundamental(
        ticker="TEST",
        company_name="Test",
        cik="123",
        fiscal_year_end="2024",
        filing_date="2025-01-01",
        period_end_date="2024-12-31",
        financials=raw,
        profitability=Profitability(),
        solvency=Solvency(),
        efficiency=Efficiency(),
        cash_flow_quality=CashFlowQuality(),
    )
    with pytest.raises(ValueError, match="shares outstanding"):
        ValuationMultiples.from_fundamental(fund, stock_price=100)


def test_valuation_none_eps():
    """Test that None EPS doesn't cause division by zero."""
    raw = FinancialRaw(
        revenue=100,
        stockholders_equity=50,
        weighted_average_shares_basic=10.0,
    )
    fund = Fundamental(
        ticker="TEST",
        company_name="Test",
        cik="123",
        fiscal_year_end="2024",
        filing_date="2025-01-01",
        period_end_date="2024-12-31",
        financials=raw,
        profitability=Profitability(),
        solvency=Solvency(),
        efficiency=Efficiency(),
        cash_flow_quality=CashFlowQuality(),
    )
    multiples = ValuationMultiples.from_fundamental(fund, stock_price=100)
    assert multiples.pe_ratio is None


def test_ev_ebitda(sample_fundamental):
    multiples = ValuationMultiples.from_fundamental(sample_fundamental, stock_price=100)
    # EV/EBITDA (using operating income) = 10200 / 200 = 51
    assert multiples.ev_ebitda == 51.0


def test_valuation_summary_to_dict(sample_fundamental):
    """Test ValuationSummary.to_dict() structure.

    The summary model evolved (eba8071) to horizon-less perpetual DCF:
    scenarios → method ("eps"/"fcf") → result. No horizons dimension.
    """
    from src.fundamentals.valuation import ValuationSummary

    summary = ValuationSummary.from_fundamental(sample_fundamental, price=100.0)
    d = summary.to_dict()

    assert d["ticker"] == "TEST"
    assert d["current_price"] == 100.0
    for scenario in ["bear", "base", "bull"]:
        assert scenario in d["scenarios"]
        for method in ["eps", "fcf"]:
            assert method in d["scenarios"][scenario]
            assert "fair_value_per_share" in d["scenarios"][scenario][method]
            assert "projections" in d["scenarios"][scenario][method]


def test_valuation_summary_structure(sample_fundamental):
    """Scenario → method nesting is consistent at object and dict level."""
    from src.fundamentals.valuation import ValuationSummary

    summary = ValuationSummary.from_fundamental(sample_fundamental, price=100.0)
    d = summary.to_dict()
    for scenario in ["bear", "base", "bull"]:
        assert set(summary.scenarios[scenario]) == {"eps", "fcf"}
        assert set(d["scenarios"][scenario]) == {"eps", "fcf"}


def test_valuation_summary_eps_vs_fcf_upside(sample_fundamental):
    """Test that the EPS and FCF methods produce different fair values."""
    from src.fundamentals.valuation import ValuationSummary

    summary = ValuationSummary.from_fundamental(sample_fundamental, price=100.0)
    d = summary.to_dict()
    eps_fair = d["scenarios"]["base"]["eps"]["fair_value_per_share"]
    fcf_fair = d["scenarios"]["base"]["fcf"]["fair_value_per_share"]
    # They use different methods so values should differ
    assert eps_fair != fcf_fair



class TestFCFSanityGuards:
    """Guards added after the GTM 4.5e10% FCF-yield incident."""

    def _fund(self, fcf, shares=100.0):
        raw = FinancialRaw(
            revenue=1000.0,
            free_cash_flow=fcf,
            weighted_average_shares_basic=shares,
        )
        return Fundamental(
            ticker="TEST",
            company_name="Test Co",
            cik="12345",
            fiscal_year_end="2024-12-31",
            filing_date="2025-01-15",
            period_end_date="2024-12-31",
            financials=raw,
            profitability=Profitability.from_raw(raw),
            solvency=Solvency.from_raw(raw),
            efficiency=Efficiency.from_raw(raw),
            cash_flow_quality=CashFlowQuality.from_raw(raw),
        )

    def test_implausible_yield_dropped(self):
        # Tiny share count → absurd yield → must be None, not 4.5e10%
        m = ValuationMultiples.from_fundamental(self._fund(1e9, shares=0.001), stock_price=10.0)
        assert m.fcf_yield is None

    def test_negative_fcf_no_pfcf_but_yield_kept(self):
        # -50 FCF / 100 shares = -$0.50/sh; / $100 price = -0.5% yield
        m = ValuationMultiples.from_fundamental(self._fund(-50.0), stock_price=100.0)
        assert m.pfcf is None
        assert m.fcf_yield == pytest.approx(-0.005)

    def test_zero_shares_raises(self):
        with pytest.raises(ValueError):
            ValuationMultiples.from_fundamental(
                self._fund(100.0, shares=0.0), stock_price=10.0
            )
