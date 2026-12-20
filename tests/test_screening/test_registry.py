"""Tests for the screener registry — discovery and dispatch."""

from __future__ import annotations

import pytest

from src.screening import base


def test_drawdown_3m_discovered() -> None:
    registry = base.list_screeners()
    assert "drawdown_3m" in registry


def test_get_unknown_screener_raises() -> None:
    with pytest.raises(KeyError, match="Unknown screener"):
        base.get_screener("nope")


def test_run_screener_dispatches() -> None:
    from src.screening.models import Candidate, PriceWindow, UniverseEntry

    n = 80
    candidate = Candidate(
        entry=UniverseEntry(ticker="TEST"),
        prices=PriceWindow(
            ticker="TEST",
            dates=["2025-01-01"] * n,
            closes=[100.0] * n,
            highs=[101.0] * n,
            lows=[99.0] * n,
            volumes=[2_000_000] * n,
        ),
    )
    results = base.run_screener("drawdown_3m", [candidate])
    assert len(results) == 1
    assert results[0].ticker == "TEST"
    assert results[0].passed