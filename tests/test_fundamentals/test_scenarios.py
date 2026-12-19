"""Tests for scenario definitions and presets."""

import pytest

from src.fundamentals.dataclass import FinancialRaw, Profitability, Solvency, Efficiency, CashFlowQuality
from src.fundamentals.scenarios import Scenario, bear_scenario, base_scenario, bull_scenario, _calc_cagr


class TestCalcCagr:
    def test_positive_growth(self):
        assert _calc_cagr(150.0, 100.0, 5) == pytest.approx(0.08447, rel=1e-4)

    def test_no_growth(self):
        assert _calc_cagr(100.0, 100.0, 5) == 0.0

    def test_negative_growth(self):
        assert _calc_cagr(80.0, 100.0, 5) == pytest.approx(-0.04365, rel=1e-4)

    def test_none_current(self):
        assert _calc_cagr(None, 100.0, 5) is None

    def test_none_past(self):
        assert _calc_cagr(100.0, None, 5) is None

    def test_zero_past(self):
        assert _calc_cagr(100.0, 0.0, 5) is None

    def test_zero_years(self):
        assert _calc_cagr(100.0, 50.0, 0) is None


class TestScenarioDataclass:
    def test_minimal_scenario(self):
        s = Scenario(
            name="test",
            horizon=5,
            revenue_growth_rates=[0.05] * 5,
            share_count_growth_rates=[0.0] * 5,
        )
        assert s.name == "test"
        assert s.horizon == 5
        assert s.target_net_margin is None
        assert s.fcf_conversion_rate == 1.0

    def test_full_scenario(self):
        s = Scenario(
            name="custom",
            horizon=5,
            revenue_growth_rates=[0.10, 0.09, 0.08, 0.07, 0.06],
            share_count_growth_rates=[-0.03, -0.03, -0.02, -0.02, -0.01],
            target_net_margin=0.25,
            margin_transition_years=3,
            fcf_conversion_rate=1.10,
            capex_pct_revenue=0.05,
            tax_rate=0.25,
            risk_free_rate=4.0,
            market_risk_premium=5.0,
            beta=1.2,
            cost_of_debt=4.5,
            terminal_growth_rate=3.0,
            target_fcf_multiple=18.0,
        )
        assert s.name == "custom"
        assert s.horizon == 5
        assert s.target_net_margin == 0.25
        assert s.beta == 1.2

    def test_invalid_growth_rates_length(self):
        with pytest.raises(ValueError, match="revenue_growth_rates"):
            Scenario(
                name="bad",
                horizon=5,
                revenue_growth_rates=[0.05, 0.05],
                share_count_growth_rates=[0.0] * 5,
            )

    def test_invalid_share_count_length(self):
        with pytest.raises(ValueError, match="share_count_growth_rates"):
            Scenario(
                name="bad",
                horizon=5,
                revenue_growth_rates=[0.05] * 5,
                share_count_growth_rates=[0.0],
            )

    def test_terminal_growth_exceeds_risk_free(self):
        with pytest.raises(ValueError, match="terminal_growth_rate"):
            Scenario(
                name="bad",
                horizon=5,
                revenue_growth_rates=[0.05] * 5,
                share_count_growth_rates=[0.0] * 5,
                terminal_growth_rate=5.0,
                risk_free_rate=4.0,
            )

    def test_from_fundamental_defaults(self, sample_financials):
        mock_fund = _mock_fundamental(sample_financials)
        s = Scenario.from_fundamental(
            name="test",
            fundamental=mock_fund,
            horizon=5,
        )
        assert s.name == "test"
        assert s.horizon == 5
        assert len(s.revenue_growth_rates) == 5
        assert len(s.share_count_growth_rates) == 5
        assert s.fcf_conversion_rate == sample_financials.free_cash_flow / sample_financials.net_income


def _mock_fundamental(financials: FinancialRaw):
    from src.fundamentals.dataclass import Fundamental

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


class TestScenarioPresets:
    def test_bear_scenario_defaults(self, sample_financials):
        mock_fund = _mock_fundamental(sample_financials)
        s = bear_scenario(mock_fund, horizon=5)
        assert s.name == "bear"
        assert s.horizon == 5
        assert s.terminal_growth_rate == 1.5
        assert s.risk_free_rate == 4.5
        assert s.market_risk_premium == 6.0

    def test_base_scenario_defaults(self, sample_financials):
        mock_fund = _mock_fundamental(sample_financials)
        s = base_scenario(mock_fund, horizon=5)
        assert s.name == "base"
        assert s.horizon == 5
        assert s.terminal_growth_rate == 2.5
        assert s.market_risk_premium == 5.5

    def test_bull_scenario_defaults(self, sample_financials):
        mock_fund = _mock_fundamental(sample_financials)
        s = bull_scenario(mock_fund, horizon=5)
        assert s.name == "bull"
        assert s.horizon == 5
        assert s.terminal_growth_rate == 3.5
        assert s.risk_free_rate == 4.0
        assert s.market_risk_premium == 5.0
        # Bull should have negative share growth (buybacks)
        assert all(g < 0 for g in s.share_count_growth_rates)

    def test_bear_revenue_growth_lower_than_bull(self, sample_financials):
        mock_fund = _mock_fundamental(sample_financials)
        bear = bear_scenario(mock_fund, horizon=5)
        bull = bull_scenario(mock_fund, horizon=5)
        assert bear.revenue_growth_rates[0] <= bull.revenue_growth_rates[0]

    def test_bull_target_margin_higher(self, sample_financials):
        mock_fund = _mock_fundamental(sample_financials)
        bear = bear_scenario(mock_fund, horizon=5)
        bull = bull_scenario(mock_fund, horizon=5)
        if bear.target_net_margin is not None and bull.target_net_margin is not None:
            assert bull.target_net_margin > bear.target_net_margin

    def test_10_year_horizon(self, sample_financials):
        mock_fund = _mock_fundamental(sample_financials)
        s = base_scenario(mock_fund, horizon=10)
        assert s.horizon == 10
        assert len(s.revenue_growth_rates) == 10
        assert len(s.share_count_growth_rates) == 10
