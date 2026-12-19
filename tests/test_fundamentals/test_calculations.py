"""Unit tests for fundamental calculation functions."""

import pytest
from src.fundamentals.dataclass import FinancialRaw
from src.fundamentals import calculations as calc


class TestProfitabilityCalculations:
    def test_gross_margin(self):
        raw = FinancialRaw(revenue=100, gross_profit=45)
        assert calc.calc_gross_margin(raw) == 0.45

    def test_gross_margin_none_inputs(self):
        raw = FinancialRaw(revenue=None, gross_profit=45)
        assert calc.calc_gross_margin(raw) is None

    def test_gross_margin_zero_revenue(self):
        raw = FinancialRaw(revenue=0, gross_profit=45)
        assert calc.calc_gross_margin(raw) is None

    def test_operating_margin(self):
        raw = FinancialRaw(revenue=1000, operating_income=200)
        assert calc.calc_operating_margin(raw) == 0.2

    def test_net_margin(self):
        raw = FinancialRaw(revenue=1000, net_income=150)
        assert calc.calc_net_margin(raw) == 0.15

    def test_roa(self):
        raw = FinancialRaw(net_income=100, total_assets=1000)
        assert calc.calc_roa(raw) == 0.1

    def test_roe(self):
        raw = FinancialRaw(net_income=100, stockholders_equity=500)
        assert calc.calc_roe(raw) == 0.2

    def test_roic(self):
        raw = FinancialRaw(
            operating_income=20,
            effective_tax_rate=0.21,
            stockholders_equity=100,
            total_debt=50,
            cash_and_cash_equivalents=10,
        )
        # NOPAT = 20 * (1 - 0.21) = 15.8
        # Invested Capital = 100 + 50 - 10 = 140
        # ROIC = 15.8 / 140 = 0.1129
        result = calc.calc_roic(raw)
        assert result is not None
        assert abs(result - 0.1129) < 0.001

    def test_roic_no_operating_income(self):
        raw = FinancialRaw()
        assert calc.calc_roic(raw) is None

    def test_roic_zero_invested_capital(self):
        raw = FinancialRaw(
            operating_income=20,
            stockholders_equity=0,
            total_debt=0,
            cash_and_cash_equivalents=0,
        )
        assert calc.calc_roic(raw) is None


class TestSolvencyCalculations:
    def test_current_ratio(self):
        raw = FinancialRaw(current_assets=500, current_liabilities=300)
        assert calc.calc_current_ratio(raw) == 500 / 300

    def test_current_ratio_none(self):
        raw = FinancialRaw(current_assets=None, current_liabilities=300)
        assert calc.calc_current_ratio(raw) is None

    def test_quick_ratio(self):
        raw = FinancialRaw(
            current_assets=500,
            inventory=100,
            current_liabilities=300,
        )
        assert calc.calc_quick_ratio(raw) == (500 - 100) / 300

    def test_quick_ratio_missing_inventory(self):
        raw = FinancialRaw(current_assets=500, current_liabilities=300)
        assert calc.calc_quick_ratio(raw) is None

    def test_debt_to_equity(self):
        raw = FinancialRaw(total_debt=500, stockholders_equity=1000)
        assert calc.calc_debt_to_equity(raw) == 0.5

    def test_debt_to_assets(self):
        raw = FinancialRaw(total_debt=500, total_assets=2000)
        assert calc.calc_debt_to_assets(raw) == 0.25


class TestEfficiencyCalculations:
    def test_asset_turnover(self):
        raw = FinancialRaw(revenue=1000, total_assets=5000)
        assert calc.calc_asset_turnover(raw) == 0.2

    def test_inventory_turnover(self):
        raw = FinancialRaw(cost_of_revenue=600, inventory=150)
        assert calc.calc_inventory_turnover(raw) == 4.0

    def test_receivables_turnover(self):
        raw = FinancialRaw(revenue=1000, accounts_receivable=100)
        assert calc.calc_receivables_turnover(raw) == 10.0

    def test_dso(self):
        raw = FinancialRaw(revenue=1000, accounts_receivable=100)
        dso = calc.calc_dso(raw)
        assert dso == 36.5  # 365 / 10

    def test_dio(self):
        raw = FinancialRaw(cost_of_revenue=600, inventory=150)
        dio = calc.calc_dio(raw)
        assert abs(dio - 91.25) < 0.01  # 365 / 4

    def test_dpo(self):
        raw = FinancialRaw(cost_of_revenue=600, accounts_payable=80)
        dpo = calc.calc_dpo(raw)
        # Payables turnover = 600 / 80 = 7.5
        # DPO = 365 / 7.5 = 48.67
        assert abs(dpo - 48.67) < 0.01

    def test_cash_conversion_cycle(self):
        raw = FinancialRaw(
            revenue=1000,
            cost_of_revenue=600,
            accounts_receivable=100,
            inventory=150,
            accounts_payable=80,
        )
        # Receivables Turnover = 1000 / 100 = 10
        # DSO = 365 / 10 = 36.5
        # Inventory Turnover = 600 / 150 = 4
        # DIO = 365 / 4 = 91.25
        # DPO = 365 / (600 / 80) = 48.67
        # CCC = 36.5 + 91.25 - 48.67 = 79.08
        result = calc.calc_cash_conversion_cycle(raw)
        assert result is not None
        assert abs(result - 79.08) < 0.5


class TestCashFlowCalculations:
    def test_fcf_margin(self):
        raw = FinancialRaw(revenue=1000, free_cash_flow=150)
        assert calc.calc_fcf_margin(raw) == 0.15

    def test_fcf_conversion(self):
        raw = FinancialRaw(free_cash_flow=150, net_income=120)
        assert calc.calc_fcf_conversion(raw) == 150 / 120

    def test_capex_pct_revenue(self):
        raw = FinancialRaw(revenue=1000, capital_expenditures=50)
        assert calc.calc_capex_pct_revenue(raw) == 0.05

    def test_fcf_margin_none_inputs(self):
        raw = FinancialRaw(revenue=1000, free_cash_flow=None)
        assert calc.calc_fcf_margin(raw) is None

    def test_fcf_conversion_none_inputs(self):
        raw = FinancialRaw(free_cash_flow=None, net_income=100)
        assert calc.calc_fcf_conversion(raw) is None
