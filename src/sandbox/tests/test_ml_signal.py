"""MlSignalStrategy acceptance tests — signal-map replay, vol sizing, warmup, SELL_ALL."""

from __future__ import annotations

from datetime import date as dt_date

import numpy as np
import pytest

from src.sandbox.core.types import Leg, Order, Stock
from src.sandbox.engine.broker import BrokerConfig
from src.sandbox.engine.harness import SandboxConfig, run_sandbox
from src.sandbox.strategies.ml_signal import MlSignalStrategy
from src.sandbox.tests.conftest import business_days, make_market


def _market(prices: list[float], start_d: dt_date | None = None):
    """Flat-cost synthetic market over consecutive business days."""
    days = business_days(start_d or dt_date(2024, 1, 1), len(prices))
    market = make_market([(d, p) for d, p in zip(days, prices)], start=days[0], end=days[-1])
    return market, days


def _run(params: dict, prices: list[float]):
    market, days = _market(prices)
    cfg = SandboxConfig(symbol="TEST", start=days[0], end=days[-1], initial_cash=10_000.0,
                        market=market, broker=BrokerConfig())      # zero friction => hand math exact
    res = run_sandbox(cfg, MlSignalStrategy(params))
    return res, days


def test_buy_on_map_date_sizes_by_inverse_vol_and_fills_next_close() -> None:
    """Calmer name (rv < target) gets full cash; fill lands at NEXT close per engine contract."""
    day_enter = business_days(dt_date(2024, 1, 1), 5)[3]           # 4th bar has >=63? no — rv needs history!
    # Use rv_window small enough that warmup is satisfiable inside a short series.
    prices = [100.0, 98.0, 97.0, 96.0, 95.0, 94.0]                  # steadily falling => low realized vol
    params = {"signals": [[day_enter.isoformat(), 1]], "rv_window": 3, "target_vol": 0.20}
    res, days = _run(params, prices)

    buys = [f for f in res.fills if f.qty > 0]
    assert len(buys) == 1
    buy_day = days.index(day_enter)
    assert buys[0].price == pytest.approx(prices[buy_day + 1])      # fills next close
    # rv over last 3 bars of the declining path: log returns ~ -0.5..-1%, annualized sigma << 20%
    # => scale=min(target/rv,1)=1 => notional ≈ cash, sized off decision-day spot × (1+fill_buffer)
    # so a modest gap-up into next-close cannot reject for lack of funds.
    buffer = params.get("fill_buffer", 0.02)
    expected_shares = int(10_000 * 1.0 / (prices[buy_day] * (1.0 + buffer)))
    assert buys[0].qty == pytest.approx(expected_shares, rel=0.02)


def test_no_orders_when_map_empty_or_non_buy() -> None:
    """HOLD/AVOID dates and unmapped days emit nothing (long-only stand-aside default)."""
    prices = [100.0, 99.0, 97.0, 95.0, 93.0, 91.0]
    params = {"signals": [[business_days(dt_date(2024, 1, 1), 6)[2].isoformat(), 0],   # HOLD
                          [business_days(dt_date(2024, 1, 1), 6)[4].isoformat(), -2]],  # SELL_ALL w/o position
            "rv_window": 3}
    res, _ = _run(params, prices)
    assert len(res.fills) == 0 or all(f.qty >= 0 for f in res.fills if hasattr(f, 'qty')) is False
    # Simpler invariant: no positive-size entry ever fired.
    assert not any(getattr(f, "qty", 0) > 0 for f in res.fills)


def test_vol_sizing_reduces_notional_for_high_realized_vol() -> None:
    """Violent swings push rv above target => scale=target/rv<1 => fewer shares than calm case."""
    calm = [round(v, 2) for v in np.linspace(100.0, 101.4, 8)]                    # nearly flat
    val = 100.0
    wild: list[float] = []
    for i in range(8):                                                            # +/-5% alternating
        val *= 1.05 if i % 2 else 0.95
        wild.append(round(val, 2))

    def run_case(prices: list[float]):
        mkt, dys = _market(prices)
        return run_sandbox(SandboxConfig(symbol="TEST", start=dys[0], end=dys[-1],
                                         initial_cash=10_000.0, market=mkt, broker=BrokerConfig()),
                           MlSignalStrategy({"signals": [[dys[4].isoformat(), 1]], "rv_window": 3}))

    r_calm = run_case(calm)
    r_wild = run_case(wild)

    q_calm = sum(f.qty for f in r_calm.fills if f.qty > 0)
    q_wild = sum(f.qty for f in r_wild.fills if f.qty > 0)
    assert q_calm > q_wild >= 0                                                    # inverse-vol ordering


def test_sell_all_exits_existing_position_only() -> None:
    """ENTER then SELL_ALL closes the whole lot; second SELL_ALL is a no-op."""
    enter_d = business_days(dt_date(2024, 1, 1), 8)[2]
    exit_d = business_days(dt_date(2024, 1, 1), 8)[5]
    prices = [100.0, 99.0, 101.0, 103.0, 106.0, 104.0, 107.0, 110.0]               # rising after entry
    params = {"signals": [[enter_d.isoformat(), 1], [exit_d.isoformat(), -2],
                          [business_days(dt_date(2024, 1, 1), 8)[7].isoformat(), -2]],
              "rv_window": 3}
    res, days = _run(params, prices)

    buys = [f for f in res.fills if f.qty > 0]; sells = [f for f in res.fills if f.qty < 0]
    assert len(buys) == 1 and len(sells) == 1                                       # duplicate SELL_ALL ignored
    assert sells[0].qty == -buys[0].qty                                              # full lot out
    final_tagged_positions = {i.symbol: q for i, q in getattr(res, 'final_positions', {}).items()} \
        if hasattr(res, 'final_positions') else None


def test_params_accept_plain_values_only() -> None:
    """Strategy constructor stores JSON-round-trippable state (no file I/O at init)."""
    s = MlSignalStrategy({"signals": [["2024-01-05", 1]], "rv_window": 63, "target_vol": 0.15})
    assert s.signals == {"2024-01-05": 1}
    assert s.rv_window == 63 and s.target_vol == 0.15