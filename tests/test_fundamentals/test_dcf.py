"""Tests for DCF and FCF multiple valuation calculations."""

import pytest

from src.fundamentals.dataclass import FinancialRaw, Profitability, Solvency, Efficiency, CashFlowQuality, Fundamental
from src.fundamentals.dcf import (
    calculate_wacc,
    calculate_terminal_value,
    project_fcf_and_eps,
    calculate_dcf,
    calculate_fcf_multiple,
    DCFResult,
    ProjectionYear,
    _fetch_beta,
)
from src.fundamentals.scenarios import Scenario, bear_scenario, base_scenario, bull_scenario


def _mock_fundamental(financials: FinancialRaw) -> Fundamental:
    return Fundamental(
        ticker="TEST",
        company_name="Test Corp",
        cik="0000000001",
        fiscal_year_end="2024-12-31",
        filing_date="2025-02-01",
        period_end_date="2024-12-31",
        financials=financials,
        profitability=Profitability.from_raw(financials),
        solvency=Solvency.from_raw(financials),
        efficiency=Efficiency.from_raw(financials),
        cash_flow_quality=CashFlowQuality.from_raw(financials),
    )


@pytest.fixture
def sample_fundamental(sample_financials) -> Fundamental:
    return _mock_fundamental(sample_financials)


@pytest.fixture
def sample_scenario(sample_fundamental) -> Scenario:
    return base_scenario(sample_fundamental, horizon=5)


class TestCalculateTerminalValue:
    def test_basic_calculation(self):
        result = calculate_terminal_value(100.0, 2.5, 0.09)
        expected = 100.0 * 1.025 / (0.09 - 0.025)
        assert result == pytest.approx(expected)

    def test_zero_fcf(self):
        assert calculate_terminal_value(0.0, 2.0, 0.08) == 0.0

    def test_wacc_equals_terminal_raises(self):
        with pytest.raises(ValueError, match="WACC"):
            calculate_terminal_value(100.0, 9.0, 0.09)

    def test_wacc_less_than_terminal_raises(self):
        with pytest.raises(ValueError, match="WACC"):
            calculate_terminal_value(100.0, 10.0, 0.08)


class TestCalculateWacc:
    def test_basic_wacc(self, sample_fundamental):
        scenario = Scenario(
            name="test",
            horizon=5,
            revenue_growth_rates=[0.05] * 5,
            share_count_growth_rates=[0.0] * 5,
            risk_free_rate=4.5,
            market_risk_premium=5.5,
            beta=1.0,
            cost_of_debt=5.0,
            tax_rate=0.21,
        )
        wacc = calculate_wacc(scenario, sample_fundamental, 185.0)
        assert 0.0 < wacc < 0.20

    def test_high_beta_higher_wacc(self, sample_fundamental):
        low_beta = Scenario(
            name="test", horizon=5,
            revenue_growth_rates=[0.05] * 5,
            share_count_growth_rates=[0.0] * 5,
            beta=0.7,
            risk_free_rate=4.5,
            market_risk_premium=5.5,
            cost_of_debt=5.0,
            tax_rate=0.21,
        )
        high_beta = Scenario(
            name="test", horizon=5,
            revenue_growth_rates=[0.05] * 5,
            share_count_growth_rates=[0.0] * 5,
            beta=1.5,
            risk_free_rate=4.5,
            market_risk_premium=5.5,
            cost_of_debt=5.0,
            tax_rate=0.21,
        )
        wacc_low = calculate_wacc(low_beta, sample_fundamental, 185.0)
        wacc_high = calculate_wacc(high_beta, sample_fundamental, 185.0)
        assert wacc_high > wacc_low

    def test_zero_equity_uses_fallback(self, sample_financials):
        mock = _mock_fundamental(sample_financials)
        mock.financials.weighted_average_shares_diluted = 0
        mock.financials.weighted_average_shares_basic = 0
        scenario = Scenario(
            name="test", horizon=5,
            revenue_growth_rates=[0.05] * 5,
            share_count_growth_rates=[0.0] * 5,
            beta=1.0,
            risk_free_rate=4.5,
            market_risk_premium=5.5,
            cost_of_debt=5.0,
            tax_rate=0.21,
        )
        wacc = calculate_wacc(scenario, mock, 100.0)
        assert wacc > 0


class TestProjectFcfAndEps:
    def test_projections_have_correct_length(self, sample_fundamental):
        scenario = base_scenario(sample_fundamental, horizon=5)
        projections = project_fcf_and_eps(sample_fundamental, 5, scenario)
        assert len(projections) == 5

    def test_revenue_grows_each_year(self, sample_fundamental):
        scenario = Scenario(
            name="test",
            horizon=5,
            revenue_growth_rates=[0.10, 0.10, 0.10, 0.10, 0.10],
            share_count_growth_rates=[0.0] * 5,
            target_net_margin=0.15,
            fcf_conversion_rate=1.0,
        )
        projections = project_fcf_and_eps(sample_fundamental, 5, scenario)
        revenues = [p.revenue for p in projections]
        assert revenues == sorted(revenues)

    def test_eps_is_positive(self, sample_fundamental):
        scenario = base_scenario(sample_fundamental, horizon=5)
        projections = project_fcf_and_eps(sample_fundamental, 5, scenario)
        for p in projections:
            assert p.eps > 0

    def test_margin_transition(self, sample_fundamental):
        current_margin = sample_fundamental.profitability.net_margin
        scenario = Scenario(
            name="test",
            horizon=3,
            revenue_growth_rates=[0.05] * 3,
            share_count_growth_rates=[0.0] * 3,
            target_net_margin=0.30,
            margin_transition_years=3,
            fcf_conversion_rate=1.0,
        )
        projections = project_fcf_and_eps(sample_fundamental, 3, scenario)
        margins = [p.net_margin for p in projections]
        assert margins[0] < margins[1] < margins[2]
        assert margins[2] == 0.30

    def test_10_year_horizon(self, sample_fundamental):
        scenario = base_scenario(sample_fundamental, horizon=10)
        projections = project_fcf_and_eps(sample_fundamental, 10, scenario)
        assert len(projections) == 10


class TestCalculateDcf:
    def test_dcf_returns_valid_result(self, sample_fundamental):
        scenario = base_scenario(sample_fundamental, horizon=5)
        result = calculate_dcf(sample_fundamental, 5, scenario, 185.0)
        assert result.method == "dcf"
        assert result.horizon == 5
        assert result.scenario_name == "base"
        assert result.enterprise_value > 0
        assert result.fair_value_per_share > 0
        assert len(result.projections) == 5

    def test_dcf_bear_lower_upside(self, sample_fundamental):
        bear = bear_scenario(sample_fundamental, horizon=5)
        bull = bull_scenario(sample_fundamental, horizon=5)
        bear_result = calculate_dcf(sample_fundamental, 5, bear, 185.0)
        bull_result = calculate_dcf(sample_fundamental, 5, bull, 185.0)
        assert bear_result.upside_percent < bull_result.upside_percent

    def test_dcf_to_dict(self, sample_fundamental):
        scenario = base_scenario(sample_fundamental, horizon=5)
        result = calculate_dcf(sample_fundamental, 5, scenario, 185.0)
        d = result.to_dict()
        assert d["method"] == "dcf"
        assert "enterprise_value" in d
        assert "projections" in d
        assert len(d["projections"]) == 5
        assert "year" in d["projections"][0]


class TestCalculateFcfMultiple:
    def test_fcf_multiple_returns_valid_result(self, sample_fundamental):
        scenario = base_scenario(sample_fundamental, horizon=5)
        result = calculate_fcf_multiple(sample_fundamental, 5, scenario, 185.0)
        assert result.method == "fcf_multiple"
        assert result.horizon == 5
        assert result.enterprise_value > 0
        assert result.fair_value_per_share > 0

    def test_fcf_multiple_no_terminal_value(self, sample_fundamental):
        scenario = base_scenario(sample_fundamental, horizon=5)
        result = calculate_fcf_multiple(sample_fundamental, 5, scenario, 185.0)
        assert result.terminal_value == 0.0

    def test_fcf_multiple_to_dict(self, sample_fundamental):
        scenario = base_scenario(sample_fundamental, horizon=5)
        result = calculate_fcf_multiple(sample_fundamental, 5, scenario, 185.0)
        d = result.to_dict()
        assert d["method"] == "fcf_multiple"
        assert "implied_fcf_multiple" in d


class TestProjectionYear:
    def test_to_dict(self):
        p = ProjectionYear(
            year=1,
            revenue=1100.0,
            net_income=165.0,
            fcf=150.0,
            eps=1.65,
            shares_outstanding=100.0,
            net_margin=0.15,
            fcf_margin=0.1364,
        )
        d = p.to_dict()
        assert d["year"] == 1
        assert d["revenue"] == 1100.0
        assert d["eps"] == 1.65
        assert d["net_margin"] == 15.0
        assert d["fcf_margin"] == pytest.approx(13.64, rel=0.1)


class TestDcfResult:
    def test_to_dict_fields(self):
        result = DCFResult(
            method="dcf",
            horizon=5,
            scenario_name="base",
            enterprise_value=5000000000.0,
            equity_value=4800000000.0,
            fair_value_per_share=200.0,
            upside_percent=0.08,
            wacc=0.092,
            terminal_value=2500000000.0,
            terminal_growth_rate=2.5,
            projections=[],
            eps_cagr=0.08,
        )
        d = result.to_dict()
        assert d["method"] == "dcf"
        assert d["scenario"] == "base"
        assert d["horizon_years"] == 5
        assert d["enterprise_value"] == 5000000000.0
        assert d["fair_value_per_share"] == 200.0
        assert d["upside_percent"] == 8.0
        assert d["wacc_percent"] == 9.2
        assert d["terminal_growth_rate_percent"] == 2.5
        assert d["eps_cagr_percent"] == 8.0


class TestFetchBeta:
    def test_fetch_beta_returns_number(self):
        beta = _fetch_beta("AAPL")
        assert isinstance(beta, float)
        assert beta > 0

    def test_fetch_beta_nonexistent(self):
        # Should return default 1.0 for ticker that doesn't exist
        beta = _fetch_beta("ZZZZZZZZZZ")
        assert beta == 1.0
