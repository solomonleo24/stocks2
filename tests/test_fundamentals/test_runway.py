"""Tests for the cash runway hard gate."""

import pytest

from src.fundamentals.dataclass import (
    CashFlowQuality,
    Efficiency,
    FinancialRaw,
    Fundamental,
    Profitability,
    Solvency,
)
from src.fundamentals.runway import CashRunway, MIN_RUNWAY_YEARS, _classify_trend


def _fund(
    cash=500e6,
    st_investments=None,
    fcf=None,
    st_debt=None,
    dividends=None,
    ticker="TEST",
) -> Fundamental:
    """Build a minimal Fundamental with the fields runway reads."""
    raw = FinancialRaw(
        cash_and_cash_equivalents=cash,
        short_term_investments=st_investments,
        free_cash_flow=fcf,
        short_term_debt=st_debt,
        dividends_paid=dividends,
    )
    return Fundamental(
        ticker=ticker,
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


class TestGateMath:
    def test_positive_fcf_passes(self):
        rw = CashRunway.from_fundamental(_fund(fcf=100e6))
        assert rw.gate_passed is True
        assert rw.annual_burn == 0.0
        assert rw.runway_years is None

    def test_burn_with_sufficient_runway_passes(self):
        # Burn 100M/yr, liquid 500M → 5.0y runway
        rw = CashRunway.from_fundamental(_fund(cash=500e6, fcf=-100e6))
        assert rw.gate_passed is True
        assert rw.runway_years == pytest.approx(5.0)

    def test_burn_below_threshold_fails(self):
        # Burn 200M/yr, liquid 100M → 0.5y runway
        rw = CashRunway.from_fundamental(_fund(cash=100e6, fcf=-200e6))
        assert rw.gate_passed is False
        assert rw.runway_years == pytest.approx(0.5)
        assert any("runway" in r for r in rw.stress_reasons)

    def test_exactly_two_years_passes(self):
        # Boundary: runway == threshold passes
        rw = CashRunway.from_fundamental(_fund(cash=200e6, fcf=-100e6))
        assert rw.gate_passed is True
        assert rw.runway_years == pytest.approx(MIN_RUNWAY_YEARS)

    def test_zero_cash_and_burn_fails(self):
        rw = CashRunway.from_fundamental(_fund(cash=0, fcf=-50e6))
        assert rw.gate_passed is False
        assert rw.runway_years == pytest.approx(0.0)

    def test_ttm_fcf_preferred_over_10k(self):
        # 10-K FCF positive, but TTM FCF negative → burn from TTM
        rw = CashRunway.from_fundamental(
            _fund(cash=100e6, fcf=50e6), ttm_fcf=-100e6
        )
        assert rw.gate_passed is False
        assert rw.annual_burn == pytest.approx(100e6)

    def test_short_term_investments_count_as_liquid(self):
        rw = CashRunway.from_fundamental(
            _fund(cash=100e6, st_investments=300e6, fcf=-100e6)
        )
        assert rw.liquid_assets == pytest.approx(400e6)
        assert rw.runway_years == pytest.approx(4.0)
        assert rw.gate_passed is True


class TestDividendsInBurn:
    def test_dividends_added_when_fcf_negative(self):
        # FCF -100M + dividends 50M → burn 150M/yr
        rw = CashRunway.from_fundamental(
            _fund(cash=200e6, fcf=-100e6, dividends=50e6)
        )
        assert rw.annual_burn == pytest.approx(150e6)
        assert rw.runway_years == pytest.approx(200e6 / 150e6)

    def test_dividends_ignored_when_fcf_positive(self):
        rw = CashRunway.from_fundamental(
            _fund(cash=200e6, fcf=100e6, dividends=50e6)
        )
        assert rw.annual_burn == 0.0
        assert rw.gate_passed is True


class TestMissingData:
    def test_no_fcf_data_passes_with_note(self):
        rw = CashRunway.from_fundamental(_fund(fcf=None))
        assert rw.gate_passed is True
        assert rw.annual_burn is None
        assert any("gate not evaluated" in r for r in rw.stress_reasons)

    def test_no_liquid_data_still_gates_on_burn(self):
        # Burn known but cash fields missing → liquid treated as 0
        rw = CashRunway.from_fundamental(_fund(cash=None, fcf=-50e6))
        assert rw.liquid_assets is None
        assert rw.gate_passed is False


class TestContextMetrics:
    def test_st_debt_coverage_reported(self):
        rw = CashRunway.from_fundamental(
            _fund(cash=100e6, st_debt=200e6, fcf=-50e6)
        )
        assert rw.st_debt_coverage == pytest.approx(0.5)
        assert any("short-term debt" in r for r in rw.stress_reasons)

    def test_no_st_debt_no_coverage(self):
        rw = CashRunway.from_fundamental(_fund(cash=100e6, st_debt=None))
        assert rw.st_debt_coverage is None

    def test_worsening_trend_noted(self):
        rw = CashRunway.from_fundamental(
            _fund(cash=100e6, fcf=-50e6), history_fcf=[10e6, -20e6, -80e6]
        )
        assert rw.burn_trend == "WORSENING"
        assert any("accelerating" in r for r in rw.stress_reasons)

    def test_trend_unknown_without_burn(self):
        rw = CashRunway.from_fundamental(
            _fund(cash=100e6, fcf=50e6), history_fcf=[10e6, 20e6]
        )
        assert rw.burn_trend == "UNKNOWN"


class TestClassifyTrend:
    def test_short_history_unknown(self):
        assert _classify_trend(None) == "UNKNOWN"
        assert _classify_trend([5.0]) == "UNKNOWN"

    @pytest.mark.parametrize(
        "history, expected",
        [
            ([10.0, -20.0, -80.0], "WORSENING"),
            ([-80.0, -20.0, 10.0], "IMPROVING"),
            ([-50.0, -50.0], "STABLE"),
        ],
    )
    def test_directions(self, history, expected):
        assert _classify_trend(history) == expected


class TestToDict:
    def test_rounds_and_includes_all_fields(self):
        rw = CashRunway.from_fundamental(_fund(cash=100e6, fcf=-200e6))
        d = rw.to_dict()
        assert d["gate_passed"] is False
        assert d["runway_years"] == 0.5
        assert d["liquid_assets"] == 100e6
        assert isinstance(d["stress_reasons"], list)