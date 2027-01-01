"""DualConvictionStrategy acceptance tests — conviction sizing, lot bookkeeping, half-TP, determinism."""

from __future__ import annotations

from datetime import date as dt_date

import pytest

from src.sandbox.engine.broker import BrokerConfig
from src.sandbox.engine.harness import SandboxConfig, run_sandbox
from src.sandbox.strategies.dual_conviction import DualConvictionStrategy
from src.sandbox.tests.conftest import business_days, make_market


def _run(params: dict, prices: list[float], cash: float = 10_000.0):
    days = business_days(dt_date(2024, 1, 1), len(prices))
    market = make_market([(d, p) for d, p in zip(days, prices)], start=days[0], end=days[-1])
    cfg = SandboxConfig(symbol="TEST", start=days[0], end=days[-1], initial_cash=cash,
                        market=market, broker=BrokerConfig())      # zero friction => hand math exact
    return run_sandbox(cfg, DualConvictionStrategy(params)), days


def test_empty_map_emits_nothing() -> None:
    res, _ = _run({"signals": [], "rv_window": 3}, [100.0] * 6)
    assert not any(getattr(f, "qty", 0) != 0 for f in res.fills)


def test_entry_fills_next_close() -> None:
    """Buy decision on signal day fills at the NEXT close per engine contract."""
    calm = [round(v, 2) for v in (100.0, 99.8, 99.6, 99.4, 99.2, 99.0)]   # low rv => scale capped at 1
    enter_iso = business_days(dt_date(2024, 1, 1), 6)[3].isoformat()
    params = {"signals": [[enter_iso, 1.0]], "kinds": ["rev"], "rv_window": 3}
    res, days = _run(params, calm)
    buys = [f for f in res.fills if getattr(f, "qty", 0) > 0]
    assert len(buys) == 1
    assert buys[0].price == pytest.approx(calm[days.index(_d(days, enter_iso)) + 1])


def test_conviction_weight_scales_size_when_headroom_exists() -> None:
    """With vol-headroom (scale<1) the 1.25x multiplier produces ~1.25x shares on the SAME path.

    On a fully-deployed single entry both weights cap to cash (long-only honesty); the multiplier's
    real mechanism is allocation across overlapping signals — this isolates the per-order effect."""
    val, wild = 100.0, []                                   # +/-5% swings => ann rv >> target => scale<1
    for i in range(8):
        val *= 1.05 if i % 2 else 0.95
        wild.append(round(val, 2))
    enter_iso = business_days(dt_date(2024, 1, 1), 8)[3].isoformat()

    def qty_for(weight: float) -> int:
        params = {"signals": [[enter_iso, weight]], "kinds": ["rev"], "rv_window": 3}
        res, _ = _run(params, wild)
        buys = [f for f in res.fills if getattr(f, "qty", 0) > 0]
        assert len(buys) == 1
        return buys[0].qty

    q_flat, q_conv = qty_for(1.0), qty_for(1.25)
    assert q_conv > q_flat                                  # conviction bites when cash allows
    assert abs(q_conv / q_flat - 1.25) < 0.06               # ~exact ratio modulo integer rounding


def _d(days, iso):
    from datetime import date as dd
    target = dd.fromisoformat(iso)
    return next(d for d in days if d == target)


def test_overlapping_signals_stack_as_multiple_lots() -> None:
    """Two consecutive signal days => two entry fills accumulate (multi-position semantics)."""
    rising = [round(v, 2) for v in (100.0, 99.5, 100.0, 100.5, 101.0, 101.5, 102.0)]
    dys = business_days(dt_date(2024, 1, 1), len(rising))
    params = {"signals": [[dys[2].isoformat(), 1.0], [dys[3].isoformat(), 1.25]],
              "kinds": ["mom", "rev"], "rv_window": 3}
    res, _ = _run(params, rising)
    buys = [f for f in res.fills if getattr(f, "qty", 0) > 0]
    assert len(buys) == 2                                   # both signals filled; engine stacked them


def test_rev_lot_sells_half_at_tp_then_trails_out() -> None:
    """Hand-built path: rev lot opens, +8% triggers a HALF sale, later -10% off peak exits the rest."""
    prices = [100.0, 99.0, 98.0,                          # warmup decline (lot not open yet)
              98.0, 100.0, 103.0, 106.0, 108.5,           # signal day idx3 fills idx4 @100; run to +8.5%
              107.0, 105.0, 102.0, 97.0,                  # trail from ~108.5 peak => exit remainder
              96.0, 96.0]
    dys = business_days(dt_date(2024, 1, 1), len(prices))
    params = {"signals": [[dys[3].isoformat(), 1.0]], "kinds": ["rev"], "rv_window": 3,
              "tp_pct": 0.08, "tp_frac": 0.5, "trail_pct": 0.10, "timeout_bars": 60}
    res, _ = _run(params, prices)
    tags = [getattr(f, "tag", "") for f in res.fills]
    tp_fills = [f for f in res.fills if getattr(f, "qty", 0) < 0 and "tp-half" in str(getattr(f, "tag", ""))]
    assert tp_fills, f"no half-TP sale fired; tags={tags}"
    buys = [f for f in res.fills if getattr(f, "qty", 0) > 0]
    first_buy_qty = buys[0].qty
    assert abs(tp_fills[0].qty) * 2 >= first_buy_qty       # sold ~half of the opened lot
    assert any(q < 0 and ("trail" in str(getattr(f, "tag", "")) or "timeout" in str(getattr(f, "tag", "")))
               for f in res.fills for q in [getattr(f, "qty", 0)])


def test_mom_lot_has_no_take_profit() -> None:
    """Momentum geometry ignores TP even when price runs through +8%."""
    prices = [100.0, 99.5, 99.0, 99.0, 101.0, 104.0, 108.5, 113.0, 118.0, 117.0, 116.0, 115.0]
    dys = business_days(dt_date(2024, 1, 1), len(prices))
    params = {"signals": [[dys[3].isoformat(), 1.0]], "kinds": ["mom"], "rv_window": 3,
              "tp_pct": 0.08, "tp_frac": 0.5, "trail_pct": 0.10, "timeout_bars": 60}
    res, _ = _run(params, prices)
    assert not any("tp-half" in str(getattr(f, "tag", "")) for f in res.fills)


def test_determinism_same_params_same_fills() -> None:
    rising = [round(v, 2) for v in (100.0, 99.0, 98.0, 99.0, 100.0, 101.0, 102.0)]
    dys = business_days(dt_date(2024, 1, 1), len(rising))
    params = {"signals": [[dys[2].isoformat(), 1.25], [dys[4].isoformat(), 1.0]],
              "kinds": ["rev", "mom"], "rv_window": 3}
    r1, _ = _run(params, rising)
    r2, _ = _run(params, rising)
    assert [(f.qty, getattr(f, "price", None)) for f in r1.fills] == \
           [(f.qty, getattr(f, "price", None)) for f in r2.fills]


def test_no_margin_events_on_long_only_replay() -> None:
    prices = [100.0, 99.0, 98.0, 97.0, 99.0, 101.0, 103.0, 106.0, 108.5, 105.0, 102.0]
    dys = business_days(dt_date(2024, 1, 1), len(prices))
    params = {"signals": [[dys[2].isoformat(), 1.25], [dys[5].isoformat(), 1.0]],
              "kinds": ["rev", "mom"], "rv_window": 3}
    res, _ = _run(params, prices, cash=5_000.0)            # tight cash: engine must never over-commit
    assert not any(getattr(e, "breached", False) for e in res.margin_events)
