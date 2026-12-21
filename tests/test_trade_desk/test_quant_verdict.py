"""Tests for the quant node pure logic and verdict guards."""

import pytest

from src.agents.trade_desk.nodes import (
    apply_verdict,
    build_quant_case,
    normalize_decline_cause,
    pick_actionable,
    snap_features,
)
from src.agents.trade_desk.state import FundamentalAssessment, QuantCase
from src.agents.trade_desk.tools import parse_llm_json, realized_vol_annual
from src.signals.base import Action, BaseRateStats, SetupSnapshot


def _snap(action=Action.BUY, z=-2.8, price=80.0, sensor_id="log_regression_bands"):
    """Build a synthetic SetupSnapshot for tests."""
    return SetupSnapshot(
        sensor_id=sensor_id,
        ticker="TEST",
        as_of_date="2024-06-01",
        price=price,
        action=action,
        z_score=z,
        sigma=0.3,
        slope=0.0004,
        ema_state="below",
        line=100.0,
        lower_buy=76.0,
        upper_sell=130.0,
        targets={"+1σ": 110.0, "+2σ": 125.0},
        distance_to_trigger_pct=(price - 76.0) / price,
    )


def _fund(cause="FLOW", dcf=None, advisory=False):
    return FundamentalAssessment(
        ticker="TEST",
        decline_cause=cause,
        evidence=["gross margin: 60.0%"],
        dcf_fair_value=dcf,
        advisory=advisory,
    )


class TestPickActionable:
    def test_empty_returns_none(self):
        assert pick_actionable([]) is None

    def test_buy_preferred(self):
        snaps = [
            _snap(action=Action.HOLD, z=-1.0),
            _snap(action=Action.BUY, z=-2.8),
            _snap(action=Action.SELL, z=1.5),
        ]
        assert pick_actionable(snaps).action == Action.BUY

    def test_tie_broken_by_z(self):
        shallow = _snap(action=Action.BUY, z=-2.6)
        deep = _snap(action=Action.BUY, z=-3.5)
        assert pick_actionable([shallow, deep]) is deep


class TestBuildQuantCase:
    def test_insufficient_base_rates_uses_50pct_prior_with_caveat(self):
        qc = build_quant_case(
            "TEST", _snap(), _fund(),
            BaseRateStats(status="insufficient_data"), vol=0.3,
        )
        # Untested 50% prior; downside proxied by band σ (0.3 → 30%).
        assert qc.p_success == 0.5
        snap = _snap()  # +1σ target 110 vs price 80 → +37.5% upside
        expected_ev = 0.5 * 37.5 - 0.5 * 30.0
        assert qc.ev == pytest.approx(expected_ev)
        # Vol-target sizing still applies.
        assert qc.size_hint_pct == pytest.approx(50.0)
        assert any("50% prior" in c for c in qc.caveats)
        assert not qc.distress_blocked

    def test_insufficient_base_rates_no_targets_gives_ev_none(self):
        snap = _snap()
        snap.targets = {}
        qc = build_quant_case(
            "TEST", snap, _fund(),
            BaseRateStats(status="insufficient_data"), vol=0.3,
        )
        assert qc.p_success == 0.5
        assert qc.ev is None

    def test_ok_base_rates_compute_ev(self):
        br = BaseRateStats(
            status="ok", n=120, p_target=0.6, horizon_days=180,
            median_mfe_pct=15.0, median_mae_pct=-10.0,
        )
        snap = _snap(price=80.0)
        snap.targets = {"+1σ": 100.0, "+2σ": 115.0}
        qc = build_quant_case("TEST", snap, _fund(), br, vol=0.30)
        # Upside to +1σ: (100/80 − 1) = +25%; MAE downside 10%.
        expected_ev = 0.6 * 25.0 - 0.4 * 10.0
        assert qc.ev == pytest.approx(expected_ev)
        assert qc.p_success == 0.6
        # Vol-target sizing: 0.15/0.30 = 50%.
        assert qc.size_hint_pct == pytest.approx(50.0)

    def test_distress_blocks_entry(self):
        br = BaseRateStats(status="ok", n=120, p_target=0.6, median_mae_pct=-10.0)
        qc = build_quant_case("TEST", _snap(), _fund(cause="DISTRESS"), br, vol=0.3)
        assert qc.distress_blocked
        assert qc.ev is None
        assert qc.size_hint_pct == 0.0
        assert any("DISTRESS" in c for c in qc.caveats)

    def test_dcf_added_to_targets(self):
        qc = build_quant_case(
            "TEST", _snap(), _fund(dcf=95.0),
            BaseRateStats(status="insufficient_data"), vol=None,
        )
        assert qc.upside_targets["dcf"] == 95.0

    def test_vol_capped_at_100(self):
        br = BaseRateStats(status="ok", n=120, p_target=0.6, median_mae_pct=-10.0)
        snap = _snap(price=80.0)
        snap.targets = {"+1σ": 100.0}
        qc = build_quant_case("TEST", snap, _fund(), br, vol=0.10)
        assert qc.size_hint_pct == 100.0


class TestSnapFeatures:
    def test_features_shape(self):
        f = snap_features(_snap(z=-2.8))
        assert f["z_bucket"] == int(-2.8 // 0.5)
        assert f["slope_negative"] is False
        assert f["action"] == "BUY"


class TestApplyVerdict:
    def test_none_response_is_hold_fallback(self):
        v = apply_verdict("TEST", None, _fund(), _fund_dummies()[0])
        assert v.action == "HOLD"
        assert v.parse_failed

    def test_invalid_action_is_hold_fallback(self):
        v = apply_verdict(
            "TEST", {"action": "YOLO", "conviction": 0.9},
            _fund(), _fund_dummies()[0],
        )
        assert v.action == "HOLD"
        assert v.parse_failed

    def test_distress_gate_blocks_buy(self):
        v = apply_verdict(
            "TEST", {"action": "BUY", "conviction": 0.8, "cited_inputs": ["z=-2.8", "$80"]},
            _fund(cause="DISTRESS"), _fund_dummies()[0],
        )
        assert v.action == "HOLD"
        assert "DISTRESS gate" in v.rationale
        assert not v.parse_failed

    def test_distress_allows_hold(self):
        v = apply_verdict(
            "TEST", {"action": "HOLD", "conviction": 0.5, "cited_inputs": ["a", "b"]},
            _fund(cause="DISTRESS"), _fund_dummies()[0],
        )
        assert v.action == "HOLD"
        assert not v.parse_failed

    def test_normal_buy_passes(self):
        v = apply_verdict(
            "TEST",
            {"action": "buy", "conviction": 1.5, "target_price": "110",
             "cited_inputs": ["z=-2.8", "$80"]},
            _fund(), _fund_dummies()[0],
        )
        assert v.action == "BUY"          # lowercased action normalized
        assert v.conviction == 1.0        # clamped to [0, 1]
        assert v.target == 110.0          # string coerced to float


def _fund_dummies():
    """Minimal QuantCase pair for apply_verdict (quant unused except context)."""
    from src.agents.trade_desk.state import QuantCase as QC

    return [QC(ticker="TEST", price=80.0, sensor_id="log_regression_bands")]


class TestNormalizeDeclineCause:
    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("FLOW", "FLOW"),
            ("flow", "FLOW"),
            (" DISTRESS ", "DISTRESS"),
            ("UNCLEAR", "UNCLEAR"),
            ("maybe", "UNCLEAR"),
            (None, "UNCLEAR"),
            ("", "UNCLEAR"),
        ],
    )
    def test_normalization(self, raw, expected):
        assert normalize_decline_cause(raw) == expected


class TestParseLlmJson:
    def test_pure_json(self):
        assert parse_llm_json('{"a": 1}') == {"a": 1}

    def test_code_block(self):
        text = 'Here you go:\n```json\n{"a": 1}\n```\nDone.'
        assert parse_llm_json(text) == {"a": 1}

    def test_embedded_object(self):
        assert parse_llm_json('prefix {"a": 1} suffix') == {"a": 1}

    def test_garbage_returns_none(self):
        assert parse_llm_json("no json here at all") is None


class TestRealizedVol:
    def test_constant_series_is_zero_vol(self):
        assert realized_vol_annual([100.0] * 100) == pytest.approx(0.0, abs=1e-12)

    def test_insufficient_data_returns_none(self):
        assert realized_vol_annual([100.0] * 5) is None

    def test_vol_scales_with_noise(self):
        import random

        random.seed(42)
        calm = [100.0]
        noisy = [100.0]
        for _ in range(200):
            calm.append(calm[-1] * (1 + random.gauss(0, 0.002)))
            noisy.append(noisy[-1] * (1 + random.gauss(0, 0.02)))
        assert realized_vol_annual(noisy) > 5 * realized_vol_annual(calm)