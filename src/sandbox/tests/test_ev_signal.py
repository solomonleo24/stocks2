"""EvSignalStrategy acceptance tests — EV-map replay, threshold sizing, determinism, warmup."""

from __future__ import annotations

from datetime import date as dt_date

import pytest

from src.sandbox.engine.broker import BrokerConfig
from src.sandbox.engine.harness import SandboxConfig, run_sandbox
from src.sandbox.strategies.ev_signal import EvSignalStrategy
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
    res = run_sandbox(cfg, EvSignalStrategy(params))
    return res, days


def test_positive_ev_row_fires_next_close_at_base_size() -> None:
    """A row above threshold buys at vol-scaled base size; fills land NEXT close per engine contract."""
    day_enter = business_days(dt_date(2024, 1, 1), 6)[3]
    prices = [100.0, 98.0, 97.0, 96.0, 95.0, 94.0]                  # falling path => low realized vol
    params = {"signals": [[day_enter.isoformat(), 0.03]], "rv_window": 3, "target_vol": 0.20}
    res, days = _run(params, prices)

    buys = [f for f in res.fills if getattr(f, "qty", 0) > 0]
    assert len(buys) == 1
    buy_day = days.index(day_enter)
    assert buys[0].price == pytest.approx(prices[buy_day + 1])       # next-close fill
    buffer = params.get("fill_buffer", 0.02)
    expected_shares = int(10_000 * 1.0 / (prices[buy_day] * (1.0 + buffer)))   # rv << target => scale=1
    assert buys[0].qty == pytest.approx(expected_shares, rel=0.02)


def test_negative_ev_row_tags_distinctly_and_respects_collateralized_budget() -> None:
    """pred<=0 rows enter under the holdsize tag; base_fraction reserves room so both signal days buy."""
    day_hi, day_lo = business_days(dt_date(2024, 1, 1), 8)[2], business_days(dt_date(2024, 1, 1), 8)[5]
    prices = [100.0] * 8
    params = {"signals": [[day_hi.isoformat(), 0.02], [day_lo.isoformat(), -0.01]],
              "rv_window": 3, "size_mult_pos": 1.25, "size_mult_neg": 0.75,
              "base_fraction": 0.6}          # without this reservation a full-budget fire starves later adds
    res, _ = _run(params, prices)

    buys = [(getattr(f, "tag", "?"), getattr(f, "qty", 0)) for f in res.fills if getattr(f, "qty", 0) > 0]
    assert len(buys) == 2                                       # BOTH signal dates executed — no starvation
    assert not res.rejected                                     # fully collateralized by design
    tags = sorted(t for t, _q in buys)
    assert tags == ["ev-signal-fire", "ev-signal-holdsize"]     # positive/negative rows land on distinct tags


def test_threshold_mode_zero_ignores_fire_threshold() -> None:
    """threshold_mode='zero' fires at pred>0 regardless of a nonzero fire_threshold param."""
    day_enter = business_days(dt_date(2024, 1, 1), 6)[3]
    params = {"signals": [[day_enter.isoformat(), -0.05]],          # pred<=0 under BOTH readings (< threshold AND < 0)
              "fire_threshold": 0.10, "rv_window": 3}
    res, days = _run(params, [100.0, 99.0, 98.0, 97.0, 96.0, 95.0])
    fires = [f for f in res.fills if getattr(f, "tag", "") == "ev-signal-fire" and getattr(f, "qty", 0) > 0]
    assert len(fires) == 0                                          # never a fire-tagged entry; only final-bar liquidation may show negative qty

    params["signals"] = [[day_enter.isoformat(), 0.05]]             # 0.05 > 0 but < threshold... yet mode=zero ignores it
    res, _ = _run(params, [100.0, 99.0, 98.0, 97.0, 96.0, 95.0])
    fired = [f for f in res.fills if getattr(f, "tag", "") == "ev-signal-fire" and getattr(f, "qty", 0) > 0]
    assert len(fired) == 1                                          # threshold_mode defaults to "zero" => pred>0 wins


def test_warmup_short_history_still_emits_with_degraded_vol_estimate() -> None:
    """With insufficient bars realized_vol degrades gracefully (scale defaults to 1) and orders fire normally.

    Warmup protection here comes from the SIGNAL MAP itself (dates only exist where a prediction was made),
    not from history-length guards — same contract as MlSignalStrategy."""
    day0 = business_days(dt_date(2024, 1, 1), 3)[0]
    params = {"signals": [[day0.isoformat(), 0.05]], "rv_window": 3}
    res, days = _run(params, [100.0, 99.5, 99.0])
    buys = [f for f in res.fills if getattr(f, "qty", 0) > 0]
    assert len(buys) == 1                                          # entry still executes despite short history
    assert buys[0].price == pytest.approx([100.0, 99.5, 99.0][1])  # next-close fill holds regardless


def test_determinism_same_map_same_order_log() -> None:
    """Identical params + identical prices => byte-identical fill sequence (no hidden state/RNG)."""
    days = business_days(dt_date(2024, 1, 1), 8)
    prices = [100.0, 99.0, 97.0, 95.0, 93.0, 91.0, 90.0, 89.0]
    sigs = [[days[2].isoformat(), 0.03], [days[5].isoformat(), -0.01]]
    params = {"signals": sigs, "rv_window": 3, "size_mult_pos": 1.25, "size_mult_neg": 0.75}

    r1, _ = _run(dict(params), prices)
    r2, _ = _run(dict(params), prices)
    q1 = [(round(getattr(f, "price", float("nan")), 6), getattr(f, "qty", None)) for f in r1.fills]
    q2 = [(round(getattr(f, "price", float("nan")), 6), getattr(f, "qty", None)) for f in r2.fills]
    assert q1 == q2 and len(q1) >= 2


def test_params_accept_plain_values_only() -> None:
    """All knobs are plain JSON values; nothing exotic sneaks into state."""
    s = EvSignalStrategy({"signals": [["2024-01-02", 0.01]], "fire_threshold": -0.01,
                          "size_mult_pos": 1.25, "size_mult_neg": 0.75})
    assert isinstance(s.fire_threshold, float)
    assert isinstance(s.size_mult_pos, float) and isinstance(s.size_mult_neg, float)
    assert set(s.signals) == {"2024-01-02"}
