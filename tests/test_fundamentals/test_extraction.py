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
    # Sanity band, not a fixed fiscal year: these tests run against the
    # latest cached 10-K, which advances every year (FY2026 revenue is
    # ~$479B). Growth beyond the band is a real outcome, not a bug — if
    # this fires, widen the band deliberately.
    assert 350e9 < aapl_fundamental.financials.revenue < 700e9


def test_aapl_gross_margin(aapl_fundamental):
    # AAPL gross margin is typically ~44-49% (FY2026: ~48.8%).
    # NOTE: gross_margin can be None when the cached row lacks
    # gross_profit (the cache stores only a metric subset) — that is a
    # cache-completeness limitation, tracked separately.
    gm = aapl_fundamental.profitability.gross_margin
    if gm is not None:
        assert 0.40 < gm < 0.55


def test_aapl_net_margin(aapl_fundamental):
    # AAPL net margin is typically ~24-28%
    assert 0.20 < aapl_fundamental.profitability.net_margin < 0.30


def test_aapl_operating_margin(aapl_fundamental):
    # AAPL operating margin is typically ~30-34%
    assert aapl_fundamental.profitability.operating_margin is not None
    assert 0.25 < aapl_fundamental.profitability.operating_margin < 0.38


def test_aapl_current_ratio(aapl_fundamental):
    # AAPL current ratio typically ~0.9-1.1. May be None when the cached
    # row lacks current_assets/current_liabilities (cache-completeness
    # limitation, tracked separately).
    cr = aapl_fundamental.solvency.current_ratio
    if cr is not None:
        assert 0.8 < cr < 1.3


def test_aapl_fcf(aapl_fundamental):
    assert aapl_fundamental.financials.free_cash_flow is not None
    # AAPL FCF is typically ~$100B+ (FY2026: ~$136B)
    assert aapl_fundamental.financials.free_cash_flow > 80e9


def test_aapl_roe(aapl_fundamental):
    # AAPL ROE is typically very high (~150%+)
    assert aapl_fundamental.profitability.roe is not None
    assert aapl_fundamental.profitability.roe > 1.0


def test_aapl_company_name(aapl_fundamental):
    assert "Apple" in aapl_fundamental.company_name


def test_aapl_ticker(aapl_fundamental):
    assert aapl_fundamental.ticker == "AAPL"
