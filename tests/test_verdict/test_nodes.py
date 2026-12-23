"""Tests for verdict nodes (no live LLM or network calls).

LLM interaction is tested via mocking; data nodes are tested for their
pure-Python behavior (signal derivation, JSON parsing, fallbacks).
"""

from __future__ import annotations

from unittest.mock import patch

from src.agents.verdict import nodes
from src.agents.verdict.nodes import (
    _derive_signal,
    _parse_llm_json,
    verdict_node,
)
from src.agents.verdict.state import (
    FundamentalResult,
    NewsResult,
    TechnicalResult,
    VerdictResult,
)
from src.fundamentals.cycle import CycleProfile
from src.fundamentals.runway import CashRunway


class TestParseLlmJson:
    def test_pure_json(self):
        assert _parse_llm_json('{"verdict": "INVEST"}') == {"verdict": "INVEST"}

    def test_code_block(self):
        content = '```json\n{"verdict": "WATCH"}\n```'
        assert _parse_llm_json(content) == {"verdict": "WATCH"}

    def test_embedded_json(self):
        content = 'Sure! Here is the result: {"verdict": "DISTRESSED"} done.'
        assert _parse_llm_json(content) == {"verdict": "DISTRESSED"}

    def test_no_json(self):
        assert _parse_llm_json("no json here") is None


class TestDeriveSignal:
    class _MA:
        def __init__(self, sma20, sma50, sma200):
            self.sma_20 = sma20
            self.sma_50 = sma50
            self.sma_200 = sma200

    class _ADX:
        def __init__(self, adx):
            self.adx_14 = adx

    class _Tech:
        def __init__(self, ma, adx):
            self.moving_averages = ma
            self.adx = adx

    def test_bullish_above_all_mas(self):
        tech = self._Tech(self._MA(100, 90, 80), self._ADX(25))
        signal, strength = _derive_signal(tech, 110)
        assert signal == "bullish"
        assert strength > 0.5

    def test_bearish_below_all_mas(self):
        tech = self._Tech(self._MA(100, 90, 80), self._ADX(25))
        signal, strength = _derive_signal(tech, 70)
        assert signal == "bearish"
        assert strength > 0.5

    def test_neutral_mixed(self):
        tech = self._Tech(self._MA(100, 90, 80), self._ADX(25))
        signal, _ = _derive_signal(tech, 95)
        assert signal == "neutral"

    def test_no_price_is_neutral(self):
        tech = self._Tech(self._MA(100, 90, 80), self._ADX(25))
        signal, strength = _derive_signal(tech, None)
        assert signal == "neutral"
        assert strength == 0.5

    def test_low_adx_discounts_strength(self):
        tech = self._Tech(self._MA(100, 90, 80), self._ADX(10))
        _, strength = _derive_signal(tech, 110)
        assert strength < 1.0


class TestVerdictNode:
    def _state(self):
        return {
            "tickers": ["AAPL"],
            "technical": {
                "AAPL": TechnicalResult(
                    ticker="AAPL", signal="bullish", strength=0.67,
                    key_levels=[], current_price=195.0,
                    raw_summary="[AAPL] Price: $195.00",
                ),
            },
            "fundamentals": {
                "AAPL": FundamentalResult(
                    ticker="AAPL", pe_ratio=28.5,
                    raw_summary="[AAPL] P/E=28.5",
                ),
            },
            "news": {
                "AAPL": NewsResult(ticker="AAPL", news_text="Good news"),
            },
            "base_url": "http://localhost:8081/v1",
            "model_name": "test-model",
            "errors": [],
        }

    def test_parses_valid_verdict(self):
        with patch.object(nodes, "_llm_with_retry", return_value={
            "verdict": "invest",
            "confidence": 0.7,
            "analysis": "Solid.",
            "key_risks": ["risk1"],
            "rationale": "Good.",
        }):
            result = verdict_node(self._state())
        v: VerdictResult = result["verdicts"]["AAPL"]
        assert v.verdict == "INVEST"  # normalized to uppercase
        assert v.confidence == 0.7
        assert v.analysis == "Solid."

    def test_invalid_verdict_defaults_to_watch(self):
        with patch.object(nodes, "_llm_with_retry", return_value={
            "verdict": "MAYBE",
            "confidence": 0.5,
        }):
            result = verdict_node(self._state())
        assert result["verdicts"]["AAPL"].verdict == "WATCH"

    def test_confidence_clamped(self):
        with patch.object(nodes, "_llm_with_retry", return_value={
            "verdict": "INVEST",
            "confidence": 5.0,
        }):
            result = verdict_node(self._state())
        assert result["verdicts"]["AAPL"].confidence == 1.0

    def test_missing_data_defaults_to_watch(self):
        state = self._state()
        state["fundamentals"] = {}
        result = verdict_node(state)
        v = result["verdicts"]["AAPL"]
        assert v.verdict == "WATCH"
        assert v.confidence == 0.3


class TestRunwayGate:
    """Hard gate: zero-growth runway < 2y dismisses without the LLM."""

    def _state_with_runway(self, runway):
        state = TestVerdictNode._state(self)
        state["fundamentals"]["AAPL"].runway = runway
        return state

    def test_gate_fail_forces_distressed_without_llm(self):
        runway = CashRunway(
            ticker="AAPL",
            liquid_assets=50e6,
            annual_burn=200e6,
            runway_years=0.25,
            burn_trend="WORSENING",
            stress_reasons=["zero-growth runway 0.2y < 2y"],
            gate_passed=False,
        )
        with patch.object(nodes, "_llm_with_retry") as mock_llm:
            result = verdict_node(self._state_with_runway(runway))
        v = result["verdicts"]["AAPL"]
        assert v.verdict == "DISTRESSED"
        assert v.confidence == 0.9
        assert "runway" in v.analysis.lower()
        mock_llm.assert_not_called()

    def test_gate_pass_reaches_llm(self):
        runway = CashRunway(
            ticker="AAPL",
            liquid_assets=9e9,
            annual_burn=0.0,
            gate_passed=True,
        )
        with patch.object(nodes, "_llm_with_retry", return_value={
            "verdict": "INVEST",
            "confidence": 0.7,
        }) as mock_llm:
            result = verdict_node(self._state_with_runway(runway))
        assert result["verdicts"]["AAPL"].verdict == "INVEST"
        mock_llm.assert_called_once()

    def test_no_runway_reaches_llm(self):
        with patch.object(nodes, "_llm_with_retry", return_value={
            "verdict": "WATCH",
            "confidence": 0.4,
        }) as mock_llm:
            result = verdict_node(TestVerdictNode._state(self))
        assert result["verdicts"]["AAPL"].verdict == "WATCH"
        mock_llm.assert_called_once()

    def test_gate_fail_bucket_is_distressed(self):
        runway = CashRunway(
            ticker="AAPL",
            liquid_assets=50e6,
            annual_burn=200e6,
            runway_years=0.25,
            gate_passed=False,
        )
        with patch.object(nodes, "_llm_with_retry"):
            result = verdict_node(TestRunwayGate._state_with_runway(self, runway))
        assert result["verdicts"]["AAPL"].bucket == "DISTRESSED"


class TestBucketAndChecklistFields:
    """Bucket derivation + bear_case / cycle_call / margin_of_safety."""

    def _state(self):
        return TestVerdictNode._state(TestVerdictNode())

    def test_invest_bucket(self):
        with patch.object(nodes, "_llm_with_retry", return_value={
            "verdict": "INVEST", "confidence": 0.7,
        }):
            result = verdict_node(self._state())
        assert result["verdicts"]["AAPL"].bucket == "INVEST"

    def test_watch_on_cyclical_trough_bucket(self):
        state = self._state()
        state["fundamentals"]["AAPL"].cycle = CycleProfile(
            ticker="AAPL", profile="CYCLICAL_TROUGH", reasons=["depressed"]
        )
        with patch.object(nodes, "_llm_with_retry", return_value={
            "verdict": "WATCH", "confidence": 0.5,
        }):
            result = verdict_node(state)
        assert result["verdicts"]["AAPL"].bucket == "CYCLICAL_TROUGH"

    def test_distressed_bucket_wins_over_profile(self):
        state = self._state()
        state["fundamentals"]["AAPL"].cycle = CycleProfile(
            ticker="AAPL", profile="CYCLICAL_TROUGH"
        )
        with patch.object(nodes, "_llm_with_retry", return_value={
            "verdict": "DISTRESSED", "confidence": 0.8,
        }):
            result = verdict_node(state)
        assert result["verdicts"]["AAPL"].bucket == "DISTRESSED"

    def test_parses_checklist_fields(self):
        with patch.object(nodes, "_llm_with_retry", return_value={
            "verdict": "WATCH",
            "confidence": 0.5,
            "bear_case": "End-market recovery never comes.",
            "cycle_call": "Cyclical",
            "margin_of_safety": "EV/Sales at 5y low.",
        }):
            result = verdict_node(self._state())
        v = result["verdicts"]["AAPL"]
        assert v.bear_case == "End-market recovery never comes."
        assert v.cycle_call == "cyclical"  # normalized lowercase
        assert v.margin_of_safety == "EV/Sales at 5y low."

    def test_invalid_cycle_call_defaults_unknown(self):
        with patch.object(nodes, "_llm_with_retry", return_value={
            "verdict": "WATCH", "confidence": 0.5, "cycle_call": "maybe",
        }):
            result = verdict_node(self._state())
        assert result["verdicts"]["AAPL"].cycle_call == "unknown"

    def test_missing_checklist_fields_default(self):
        with patch.object(nodes, "_llm_with_retry", return_value={
            "verdict": "INVEST", "confidence": 0.7,
        }):
            result = verdict_node(self._state())
        v = result["verdicts"]["AAPL"]
        assert v.bear_case == ""
        assert v.cycle_call == "unknown"
        assert v.margin_of_safety == ""