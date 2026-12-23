"""Tests for verdict state and result types."""

from __future__ import annotations

from src.agents.verdict.state import (
    VALID_VERDICTS,
    VerdictResult,
    _merge_errors,
)


class TestMergeErrors:
    def test_appends_right_to_left(self):
        left = [("AAPL", "err1")]
        right = [("MCD", "err2")]
        result = _merge_errors(left, right)
        assert ("AAPL", "err1") in result
        assert ("MCD", "err2") in result

    def test_empty_right(self):
        left = [("AAPL", "err1")]
        assert _merge_errors(left, []) == left


class TestVerdictResult:
    def test_valid_verdicts(self):
        assert set(VALID_VERDICTS) == {"INVEST", "DISTRESSED", "WATCH"}

    def test_defaults(self):
        result = VerdictResult(ticker="AAPL", verdict="WATCH", confidence=0.3)
        assert result.key_risks == []
        assert result.analysis == ""
        assert result.rationale == ""