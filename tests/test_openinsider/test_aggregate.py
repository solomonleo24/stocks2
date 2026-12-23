"""Tests for OpenInsider purchase aggregation into cluster stats."""

from __future__ import annotations

from datetime import date

import pytest

from src.openinsider.aggregate import aggregate_purchases
from src.openinsider.models import InsiderTrade


def _trade(ticker="AAA", insider="Doe", title="Dir", value=10_000.0,
           trade_date=date(2025, 2, 1), is_purchase=True) -> InsiderTrade:
    return InsiderTrade(
        trade_date=trade_date,
        ticker=ticker,
        insider_name=insider,
        title=title,
        trade_type="P - Purchase" if is_purchase else "S - Sale",
        is_purchase=is_purchase,
        price=10.0,
        quantity=int(value / 10) if value is not None else None,
        value=value,
    )


def test_aggregate_groups_by_ticker() -> None:
    trades = [
        _trade(insider="A", value=50_000),
        _trade(insider="B", value=30_000),
        _trade(ticker="BBB", insider="C", value=1_000),
    ]
    stats = aggregate_purchases(trades, today=date(2025, 2, 15))
    assert set(stats) == {"AAA", "BBB"}
    assert stats["AAA"].buyer_count == 2
    assert stats["AAA"].aggregate_usd == pytest.approx(80_000)
    assert stats["BBB"].buyer_count == 1


def test_same_insider_counted_once() -> None:
    trades = [
        _trade(insider="A", value=10_000),
        _trade(insider="A", value=20_000),
    ]
    stats = aggregate_purchases(trades, today=date(2025, 2, 15))
    assert stats["AAA"].buyer_count == 1
    assert stats["AAA"].trade_count == 2
    assert stats["AAA"].aggregate_usd == pytest.approx(30_000)


def test_window_excludes_old_trades() -> None:
    trades = [
        _trade(trade_date=date(2025, 1, 1), value=100_000),  # 45d before cutoff
        _trade(trade_date=date(2025, 2, 1), value=50_000),
    ]
    stats = aggregate_purchases(trades, window_days=30, today=date(2025, 2, 15))
    assert stats["AAA"].aggregate_usd == pytest.approx(50_000)
    assert stats["AAA"].first_buy == date(2025, 2, 1)


def test_sales_and_undated_dropped() -> None:
    trades = [
        _trade(is_purchase=False),
        _trade(trade_date=None),
    ]
    assert aggregate_purchases(trades, today=date(2025, 2, 15)) == {}


def test_exec_titles_detected() -> None:
    trades = [
        _trade(insider="A", title="CEO"),
        _trade(insider="B", title="CFO"),
        _trade(insider="C", title="Director"),
        _trade(insider="D", title="10% Owner"),
    ]
    stats = aggregate_purchases(trades, today=date(2025, 2, 15))
    assert stats["AAA"].exec_buy_count == 2


def test_cluster_flag_at_five_buyers() -> None:
    trades = [_trade(insider=f"I{i}") for i in range(5)]
    stats = aggregate_purchases(trades, today=date(2025, 2, 15))
    assert stats["AAA"].cluster is True
    assert stats["AAA"].buyer_count == 5


def test_missing_values_count_as_zero() -> None:
    trades = [_trade(value=None)]
    stats = aggregate_purchases(trades, today=date(2025, 2, 15))
    assert stats["AAA"].aggregate_usd == 0.0
    assert stats["AAA"].trade_count == 1