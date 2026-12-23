"""Tests for src.analysis.expected_value — hand-computed EV/R values."""

from __future__ import annotations

import pytest

from src.analysis.expected_value import EVResult, Scenario, expected_value


def test_ev_hand_computed() -> None:
    # EV% = 0.25*(-0.30) + 0.50*(0.10) + 0.25*(0.60) = -0.075 + 0.05 + 0.15 = 0.125
    res = expected_value(
        100.0,
        [
            Scenario("bear", 70.0, 0.25),
            Scenario("base", 110.0, 0.50),
            Scenario("bull", 160.0, 0.25),
        ],
    )
    assert res.ev_percent == pytest.approx(0.125)
    assert res.ev_dollar_per_share == pytest.approx(12.5)
    assert res.ev_r is None
    assert res.contributions["bear"] == pytest.approx(-0.075)


def test_ev_r_multiples() -> None:
    # Entry 100, stop 90 → risk 10. R: bear -3.0, base +1.0, bull +6.0
    # EV_R = 0.25*(-3) + 0.5*(1) + 0.25*(6) = -0.75 + 0.5 + 1.5 = 1.25
    res = expected_value(
        100.0,
        [
            Scenario("bear", 70.0, 0.25),
            Scenario("base", 110.0, 0.50),
            Scenario("bull", 160.0, 0.25),
        ],
        stop_price=90.0,
    )
    assert res.ev_r == pytest.approx(1.25)
    assert res.risk_per_share == pytest.approx(10.0)
    assert res.r_contributions["bull"] == pytest.approx(1.5)


def test_probabilities_must_sum_to_one() -> None:
    with pytest.raises(ValueError, match="sum to 1"):
        expected_value(100.0, [Scenario("bear", 80.0, 0.5), Scenario("bull", 120.0, 0.4)])


def test_invalid_inputs() -> None:
    sc = [Scenario("base", 100.0, 1.0)]
    with pytest.raises(ValueError, match="entry_price"):
        expected_value(0.0, sc)
    with pytest.raises(ValueError, match="target_price"):
        expected_value(100.0, [Scenario("base", -5.0, 1.0)])
    with pytest.raises(ValueError, match="stop_price"):
        expected_value(100.0, sc, stop_price=100.0)
    with pytest.raises(ValueError, match="at least one"):
        expected_value(100.0, [])


def test_ev_negative_when_bear_dominates() -> None:
    res = expected_value(
        100.0,
        [
            Scenario("bear", 50.0, 0.6),
            Scenario("base", 100.0, 0.3),
            Scenario("bull", 120.0, 0.1),
        ],
    )
    assert res.ev_percent < 0
    assert isinstance(res, EVResult)
    assert "EV" in res.summary()

def test_scenarios_from_probs() -> None:
    from src.analysis.expected_value import scenarios_from_probs

    sc = scenarios_from_probs(
        {"bear": 0.2, "base": 0.5, "bull": 0.3},
        {"bear": 70.0, "base": 110.0, "bull": 160.0},
    )
    assert [(s.name, s.target_price, s.probability) for s in sc] == [
        ("bear", 70.0, 0.2),
        ("base", 110.0, 0.5),
        ("bull", 160.0, 0.3),
    ]
    with pytest.raises(ValueError, match="missing"):
        scenarios_from_probs({"bear": 1.0}, {"bear": 1.0, "bull": 2.0})


def test_parse_scenario_probs() -> None:
    from src.agents.verdict.nodes import _parse_scenario_probs
    from src.agents.verdict.prompts import DEFAULT_SCENARIO_PROBS

    # Valid + renormalized.
    assert _parse_scenario_probs({"bear": 2, "base": 4, "bull": 2}, "X") == {
        "bear": 0.25, "base": 0.5, "bull": 0.25,
    }
    # Malformed → prior.
    assert _parse_scenario_probs(None, "X") == DEFAULT_SCENARIO_PROBS
    assert _parse_scenario_probs("nope", "X") == DEFAULT_SCENARIO_PROBS
    assert _parse_scenario_probs({"bear": -1, "base": 1, "bull": 1}, "X") == DEFAULT_SCENARIO_PROBS
    assert _parse_scenario_probs({"bear": 0, "base": 0, "bull": 0}, "X") == DEFAULT_SCENARIO_PROBS
    assert _parse_scenario_probs({"bear": 0.5}, "X") == DEFAULT_SCENARIO_PROBS
