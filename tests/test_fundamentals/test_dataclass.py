"""Tests for fundamental analysis dataclasses."""

import pytest
from src.fundamentals.dataclass import (
    FinancialRaw,
    Profitability,
    Solvency,
    Efficiency,
    CashFlowQuality,
    Fundamental,
)


class TestFinancialRaw:
    def test_from_financials_basic(self):
        """Test that FinancialRaw can be instantiated with basic data."""
        raw = FinancialRaw(
            revenue=1000,
            net_income=200,
            total_assets=5000,
        )
        assert raw.revenue == 1000
        assert raw.net_income == 200
        assert raw.total_assets == 5000

    def test_all_fields_optional(self):
        """Test that all fields are optional."""
        raw = FinancialRaw()
        assert raw.revenue is None
        assert raw.net_income is None
        assert raw.total_assets is None
        assert raw.stockholders_equity is None

    def test_from_raw_calculates_profitability(self):
        """Test Profitability.from_raw() creates correct metrics."""
        raw = FinancialRaw(
            revenue=1000,
            gross_profit=400,
            operating_income=200,
            net_income=150,
            total_assets=2000,
            stockholders_equity=1000,
        )
        prof = Profitability.from_raw(raw)
        assert prof.gross_margin == 0.4
        assert prof.operating_margin == 0.2
        assert prof.net_margin == 0.15
        assert prof.roa == 0.075
        assert prof.roe == 0.15


class TestSolvency:
    def test_from_raw_basic(self):
        """Test Solvency.from_raw() calculations."""
        raw = FinancialRaw(
            current_assets=500,
            current_liabilities=300,
            inventory=100,
            total_debt=400,
            stockholders_equity=1000,
            total_assets=2000,
        )
        sol = Solvency.from_raw(raw)
        assert sol.current_ratio == 500 / 300
        assert sol.quick_ratio == (500 - 100) / 300
        assert sol.debt_to_equity == 400 / 1000
        assert sol.debt_to_assets == 400 / 2000

    def test_from_raw_none_inputs(self):
        """Test that None inputs return None for all metrics."""
        raw = FinancialRaw()
        sol = Solvency.from_raw(raw)
        assert sol.current_ratio is None
        assert sol.quick_ratio is None
        assert sol.debt_to_equity is None
        assert sol.debt_to_assets is None


class TestEfficiency:
    def test_from_raw_basic(self):
        """Test Efficiency.from_raw() calculations."""
        raw = FinancialRaw(
            revenue=1000,
            cost_of_revenue=600,
            total_assets=2000,
            accounts_receivable=100,
            inventory=150,
            accounts_payable=80,
        )
        eff = Efficiency.from_raw(raw)
        assert eff.asset_turnover == 1000 / 2000
        assert eff.inventory_turnover == 600 / 150
        assert eff.receivables_turnover == 1000 / 100

    def test_cash_conversion_cycle(self):
        """Test CCC calculation."""
        raw = FinancialRaw(
            revenue=1000,
            cost_of_revenue=600,
            accounts_receivable=100,
            inventory=150,
            accounts_payable=80,
        )
        eff = Efficiency.from_raw(raw)
        assert eff.cash_conversion_cycle is not None


class TestCashFlowQuality:
    def test_from_raw_basic(self):
        """Test CashFlowQuality.from_raw() calculations."""
        raw = FinancialRaw(
            revenue=1000,
            free_cash_flow=150,
            net_income=120,
            capital_expenditures=50,
        )
        cfq = CashFlowQuality.from_raw(raw)
        assert cfq.fcf_margin == 150 / 1000
        assert cfq.fcf_conversion == 150 / 120
        assert cfq.capex_pct_revenue == 50 / 1000

    def test_from_raw_none_fcf(self):
        """Test None FCF returns None for related metrics."""
        raw = FinancialRaw(revenue=1000, free_cash_flow=None)
        cfq = CashFlowQuality.from_raw(raw)
        assert cfq.fcf_margin is None
        assert cfq.fcf_conversion is None


class TestFundamental:
    def test_complete_fundamental(self):
        """Test creating a complete Fundamental object."""
        raw = FinancialRaw(revenue=1000, net_income=200)
        fund = Fundamental(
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
        assert fund.ticker == "TEST"
        assert fund.company_name == "Test Co"
        assert fund.profitability.net_margin == 0.2

    def test_to_dict_returns_curated_summary(self):
        """Test that to_dict() returns a structured dict with all sections."""
        raw = FinancialRaw(
            revenue=1000,
            gross_profit=400,
            operating_income=200,
            net_income=150,
            free_cash_flow=120,
            total_debt=300,
            cash_and_cash_equivalents=50,
            total_assets=2000,
            stockholders_equity=1000,
            eps_diluted=3.0,
            current_assets=600,
            current_liabilities=400,
            inventory=100,
        )
        fund = Fundamental(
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

        d = fund.to_dict()

        # Check all top-level sections exist
        assert "ticker" in d
        assert "financials" in d
        assert "profitability" in d
        assert "solvency" in d
        assert "efficiency" in d
        assert "cash_flow_quality" in d
        assert "strategy" in d

        # Check financials section
        assert d["financials"]["revenue"] == 1000
        assert d["financials"]["net_income"] == 150
        assert d["financials"]["free_cash_flow"] == 120

        # Check profitability section
        assert d["profitability"]["gross_margin"] == 0.4
        assert d["profitability"]["net_margin"] == 0.15

        # Check solvency section
        assert d["solvency"]["current_ratio"] == 600 / 400
        assert d["solvency"]["debt_to_equity"] == 300 / 1000

        # Strategy is None when no NLP was applied
        assert d["strategy"] is None

    def test_to_dict_with_strategy(self):
        """Test that to_dict() includes strategy section when present."""
        from src.fundamentals.dataclass import StrategySummary

        raw = FinancialRaw(revenue=1000, net_income=150)
        strategy = StrategySummary(
            business_highlights="Strong growth",
            key_risks="Competitive pressure",
            capex_outlook="Expanding facilities",
            capital_allocation="Share buybacks",
            segment_highlights="Cloud segment leading",
        )
        fund = Fundamental(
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
            strategy=strategy,
        )

        d = fund.to_dict()
        assert d["strategy"] is not None
        assert d["strategy"]["business_highlights"] == "Strong growth"
        assert d["strategy"]["key_risks"] == "Competitive pressure"
        assert d["strategy"]["capex_outlook"] == "Expanding facilities"
        assert d["strategy"]["capital_allocation"] == "Share buybacks"
        assert d["strategy"]["segment_highlights"] == "Cloud segment leading"

    def test_to_dict_null_values(self):
        """Test that None values appear as null in the dict."""
        raw = FinancialRaw()
        fund = Fundamental(
            ticker="EMPTY",
            company_name="Empty Co",
            cik="000",
            fiscal_year_end="",
            filing_date="",
            period_end_date="",
            financials=raw,
            profitability=Profitability.from_raw(raw),
            solvency=Solvency.from_raw(raw),
            efficiency=Efficiency.from_raw(raw),
            cash_flow_quality=CashFlowQuality.from_raw(raw),
        )

        d = fund.to_dict()
        assert d["financials"]["revenue"] is None
        assert d["profitability"]["gross_margin"] is None
        assert d["solvency"]["current_ratio"] is None
        assert d["strategy"] is None
