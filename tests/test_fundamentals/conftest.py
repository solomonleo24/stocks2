"""Test fixtures for fundamental analysis tests."""

import pytest
from src.fundamentals.dataclass import FinancialRaw


@pytest.fixture
def sample_financials() -> FinancialRaw:
    """Sample financial data for testing calculations."""
    return FinancialRaw(
        revenue=1000.0,
        cost_of_revenue=600.0,
        gross_profit=400.0,
        operating_expenses=200.0,
        operating_income=200.0,
        interest_expense=10.0,
        interest_income=5.0,
        pretax_income=195.0,
        income_tax_expense=41.0,
        effective_tax_rate=0.21,
        net_income=154.0,
        eps_diluted=1.54,
        weighted_average_shares_basic=100.0,
        total_assets=2000.0,
        current_assets=500.0,
        cash_and_cash_equivalents=200.0,
        accounts_receivable=100.0,
        inventory=150.0,
        total_liabilities=800.0,
        current_liabilities=300.0,
        accounts_payable=80.0,
        long_term_debt=400.0,
        total_debt=500.0,
        stockholders_equity=1200.0,
        operating_cash_flow=200.0,
        capital_expenditures=50.0,
        free_cash_flow=150.0,
        dividends_paid=30.0,
        stock_repurchased=20.0,
    )


@pytest.fixture
def partial_financials() -> FinancialRaw:
    """Financial data with some None values for edge case testing."""
    return FinancialRaw(
        revenue=100.0,
        net_income=20.0,
        total_assets=500.0,
        stockholders_equity=300.0,
        current_assets=200.0,
        current_liabilities=150.0,
    )


@pytest.fixture
def empty_financials() -> FinancialRaw:
    """Financial data with all None values."""
    return FinancialRaw()
