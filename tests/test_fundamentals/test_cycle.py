"""Tests for the cyclical-trough vs distress classifier."""

from src.fundamentals.cycle import (
    PROFILE_CYCLICAL_TROUGH,
    PROFILE_DISTRESSED,
    PROFILE_STABLE,
    PROFILE_UNKNOWN,
    classify_cycle,
)
from src.fundamentals.runway import CashRunway


def _runway(gate_passed=True, burn_trend="STABLE", annual_burn=None):
    return CashRunway(
        ticker="TEST",
        liquid_assets=500e6,
        annual_burn=annual_burn,
        runway_years=5.0 if annual_burn else None,
        burn_trend=burn_trend,
        gate_passed=gate_passed,
    )


class TestDistressed:
    def test_gate_fail_is_distressed(self):
        p = classify_cycle("TEST", ttm_eps=-1.0, ttm_fcf=-50e6,
                           runway=_runway(gate_passed=False))
        assert p.profile == PROFILE_DISTRESSED
        assert any("runway gate FAILED" in r for r in p.reasons)

    def test_negative_eps_and_fcf_is_distressed(self):
        p = classify_cycle("TEST", ttm_eps=-1.5, ttm_fcf=-30e6,
                           eps_5y_avg=0.5, runway=_runway())
        assert p.profile == PROFILE_DISTRESSED
        assert any("both bases" in r for r in p.reasons)

    def test_negative_eps_positive_fcf_not_distressed(self):
        p = classify_cycle("TEST", ttm_eps=-0.2, ttm_fcf=10e6,
                           eps_5y_avg=1.0, runway=_runway())
        assert p.profile != PROFILE_DISTRESSED


class TestCyclicalTrough:
    def test_depressed_eps_positive_fcf(self):
        p = classify_cycle("TEST", ttm_eps=0.4, eps_5y_avg=1.7,
                           peak_indicator="LOW", ttm_fcf=40e6,
                           runway=_runway())
        assert p.profile == PROFILE_CYCLICAL_TROUGH
        assert any("depressed" in r for r in p.reasons)
        assert any("FCF positive" in r for r in p.reasons)

    def test_ratio_below_threshold_without_peak_flag(self):
        # TTM/avg = 0.18 < 0.6 → trough even if peak_indicator missing
        p = classify_cycle("TEST", ttm_eps=0.3, eps_5y_avg=1.7,
                           ttm_fcf=None, runway=_runway())
        assert p.profile == PROFILE_CYCLICAL_TROUGH

    def test_misleading_pe_flagged(self):
        p = classify_cycle("TEST", ttm_eps=0.4, eps_5y_avg=1.7,
                           ttm_fcf=40e6, runway=_runway(), pe_ratio=65.0)
        assert p.profile == PROFILE_CYCLICAL_TROUGH
        assert p.misleading_trailing_pe
        assert "normalized earnings" in p.normalized_note

    def test_low_pe_no_misleading_flag(self):
        p = classify_cycle("TEST", ttm_eps=0.4, eps_5y_avg=1.7,
                           ttm_fcf=40e6, runway=_runway(), pe_ratio=12.0)
        assert not p.misleading_trailing_pe


class TestStableAndUnknown:
    def test_normal_earnings_stable(self):
        p = classify_cycle("TEST", ttm_eps=2.0, eps_5y_avg=2.1,
                           peak_indicator="NORMAL", ttm_fcf=100e6,
                           runway=_runway())
        assert p.profile == PROFILE_STABLE

    def test_missing_data_unknown(self):
        p = classify_cycle("TEST")
        assert p.profile == PROFILE_UNKNOWN
        assert any("insufficient" in r for r in p.reasons)

    def test_worsening_burn_caveat(self):
        p = classify_cycle("TEST", ttm_eps=2.0, eps_5y_avg=2.1,
                           ttm_fcf=-20e6,
                           runway=_runway(burn_trend="WORSENING",
                                          annual_burn=20e6))
        assert p.profile == PROFILE_STABLE
        assert any("WORSENING" in r for r in p.reasons)


class TestSummaryLine:
    def test_summary_contains_profile_and_note(self):
        p = classify_cycle("TEST", ttm_eps=0.4, eps_5y_avg=1.7,
                           ttm_fcf=40e6, runway=_runway(), pe_ratio=65.0)
        line = p.to_summary_line()
        assert "Cycle profile: CYCLICAL_TROUGH" in line
        assert "Note:" in line