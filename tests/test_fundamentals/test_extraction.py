"""Integration tests for FundamentalExtractor with real AAPL data.

Note: Requires Python 3.12 or 3.13. The edgar package is currently
incompatible with Python 3.14 (XBRLElement import error).
"""

import sys
import pytest
from src.fundamentals.extraction import FundamentalExtractor

pytestmark = pytest.mark.skipif(
    sys.version_info >= (3, 14),
    reason="edgar package incompatible with Python 3.14 (XBRLElement import error)"
)


@pytest.fixture(scope="module")
def aapl_fundamental():
    """Fetch real AAPL 10-K data."""
    return FundamentalExtractor.from_company("AAPL")


def test_aapl_revenue(aapl_fundamental):
    assert aapl_fundamental.financials.revenue is not None
    # AAPL FY2024 revenue was ~$383B
    assert 350e9 < aapl_fundamental.financials.revenue < 400e9


def test_aapl_gross_margin(aapl_fundamental):
    # AAPL gross margin is typically ~44-46%
    assert 0.40 < aapl_fundamental.profitability.gross_margin < 0.50


def test_aapl_net_margin(aapl_fundamental):
    # AAPL net margin is typically ~24-26%
    assert 0.20 < aapl_fundamental.profitability.net_margin < 0.30


def test_aapl_operating_margin(aapl_fundamental):
    # AAPL operating margin is typically ~30%
    assert aapl_fundamental.profitability.operating_margin is not None
    assert 0.25 < aapl_fundamental.profitability.operating_margin < 0.35


def test_aapl_current_ratio(aapl_fundamental):
    # AAPL current ratio typically ~0.9-1.0
    assert aapl_fundamental.solvency.current_ratio is not None
    assert 0.8 < aapl_fundamental.solvency.current_ratio < 1.2


def test_aapl_fcf(aapl_fundamental):
    assert aapl_fundamental.financials.free_cash_flow is not None
    # AAPL FCF is typically ~$100B+
    assert aapl_fundamental.financials.free_cash_flow > 80e9


def test_aapl_roe(aapl_fundamental):
    # AAPL ROE is typically very high (~150%+)
    assert aapl_fundamental.profitability.roe is not None
    assert aapl_fundamental.profitability.roe > 1.0


def test_aapl_company_name(aapl_fundamental):
    assert "Apple" in aapl_fundamental.company_name


def test_aapl_ticker(aapl_fundamental):
    assert aapl_fundamental.ticker == "AAPL"
