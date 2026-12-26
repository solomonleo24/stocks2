"""Core type invariants: frozen, hashable, signed quantities."""

from __future__ import annotations

from datetime import date

import pytest

from src.sandbox.core.types import Fill, Leg, Option, Order, Quote, Right, Stock


def test_instruments_frozen_and_hashable() -> None:
    """Stock and Option can key dicts (frozen, hashable)."""
    s = Stock("SPY")
    o = Option("SPY", date(2024, 6, 21), 500.0, Right.CALL)
    positions = {s: 100, o: -1}
    assert positions[Stock("SPY")] == 100
    with pytest.raises(Exception):
        s.symbol = "QQQ"  # type: ignore[misc]


def test_option_multiplier_is_100() -> None:
    """Options trade 100 shares per contract; stocks 1:1."""
    assert Option("SPY", date(2024, 6, 21), 500.0, Right.PUT).multiplier == 100
    assert Stock("SPY").multiplier == 1


def test_leg_rejects_zero_qty() -> None:
    """A zero-quantity leg is a bug, not an order."""
    with pytest.raises(ValueError):
        Leg(Stock("SPY"), 0)


def test_order_requires_legs() -> None:
    """Empty orders are rejected at construction."""
    with pytest.raises(ValueError):
        Order(legs=(), tag="x")


def test_fill_cashflow_signs() -> None:
    """Buys debit cash (negative), sells credit it (positive)."""
    buy = Fill(date(2024, 1, 2), Stock("SPY"), 100, 100.0, 0.0, "t")
    sell = Fill(date(2024, 1, 2), Stock("SPY"), -100, 100.0, 0.0, "t")
    assert buy.cashflow == pytest.approx(-10_000.0)
    assert sell.cashflow == pytest.approx(10_000.0)


def test_option_fill_cashflow_includes_commission() -> None:
    """Commission reduces the credit on a sale."""
    o = Option("SPY", date(2024, 6, 21), 500.0, Right.PUT)
    f = Fill(date(2024, 1, 2), o, -1, 2.50, 0.65, "t")
    assert f.cashflow == pytest.approx(250.0 - 0.65)