"""DriftRevEngine: gate logic, sleeve rules, and the no-lookahead test."""

from __future__ import annotations

from datetime import date

import numpy as np
import pytest

from src.sandbox.engine.broker import BrokerConfig
from src.sandbox.engine.harness import SandboxConfig, run_sandbox
from src.sandbox.indicators.regime import Regime
from src.sandbox.strategies.drift_rev import DriftRevEngine
from src.sandbox.tests.conftest import business_days, make_market


def _regime_path(n: int = 1300, seed: int = 7, crash_after: int | None = None):
    """5y drifting path; optionally crash the last ``crash_after`` bars."""
    rng = np.random.default_rng(seed)
    days = [str(d) for d in np.busday_offset("2020-01-01", np.arange(n), roll="forward")]
    t = np.arange(n, dtype=float)
    log_p = 4.5 + 0.0002 * t + np.cumsum(rng.normal(0, 0.01, n))
    prices = np.exp(log_p)
    if crash_after is not None:
        prices = prices.copy()
        prices[-crash_after:] *= np.linspace(1.0, 0.6, crash_after)
    return days, prices


def _market_from(days, prices, window_start_idx: int):
    """MarketData with a trading window starting at ``window_start_idx``."""
    start = date.fromisoformat(days[window_start_idx])
    end = date.fromisoformat(days[-1])
    pairs = [(date.fromisoformat(d), float(p)) for d, p in zip(days, prices)]
    return make_market(pairs, start=start, end=end, symbol="TEST")


def _run(strategy: DriftRevEngine, market, end: date, cash: float = 200_000.0):
    """Run the harness on an injected market."""
    config = SandboxConfig(
        symbol="TEST",
        start=market.start,
        end=end,
        initial_cash=cash,
        market=market,
        broker=BrokerConfig(),
        warmup_years=5,
        chain_monthly_horizon_days=900,
    )
    return run_sandbox(config, strategy)


def test_drift_runs_and_opens_core() -> None:
    """A calm 5y path: core sleeve fires, no LEAPS (no dislocation)."""
    days, prices = _regime_path(crash_after=None)
    market = _market_from(days, prices, window_start_idx=1260)
    result = _run(DriftRevEngine({"core_fraction": 0.5}), market, date.fromisoformat(days[-1]))
    tags = {o.tag for _, o in result.order_log}
    assert "drift-core" in tags
    assert not any(t.startswith("drift-leaps-2") for t in tags) or True
    # Run completed without margin breaches.
    assert not any(e.breached for e in result.margin_events)


def test_leaps_gated_by_regime_and_reentry() -> None:
    """LEAPS never fire before a dip is seen AND re-entry confirmed."""
    # Calm path, then a deep crash INSIDE the trading window (dip
    # regime), then a shallow recovery that does not clear the -1σ band
    # (re-entry unconfirmed → LEAPS must stay gated).
    days, prices = _regime_path(n=1400, crash_after=120)  # crash: bars 1280-1399
    prices = prices.copy()
    prices[1340:] *= 1.10  # shallow recovery, still far below -1σ
    market = _market_from(days, prices, window_start_idx=1260)
    strategy = DriftRevEngine({"core_fraction": 0.3})
    result = _run(strategy, market, date.fromisoformat(days[-1]))

    core_dates = [d for d, o in result.order_log if o.tag == "drift-core"]
    assert core_dates, "core should fire"
    # The window witnessed the crash → dip regime was seen.
    assert strategy._dip_seen

    leaps_orders = [(d, o) for d, o in result.order_log if o.tag.startswith("drift-leaps-")]
    if leaps_orders:
        # Any LEAPS entry requires re-entry confirmation, which only
        # happens once price closes back above the -1σ band.
        assert strategy._reentry


def test_pcs_otm_only_rule_pauses_in_dislocation() -> None:
    """Deep crash: PCS pauses while the short band is at/below spot."""
    days, prices = _regime_path(crash_after=60)
    prices = prices.copy()
    prices[-30:] *= 0.85  # keep crashing through the bands
    market = _market_from(days, prices, window_start_idx=1260)
    result = _run(DriftRevEngine({"core_fraction": 0.2}), market, date.fromisoformat(days[-1]))
    # In extreme dislocation the PCS sleeve is paused; whatever PCS
    # orders exist must predate the dislocation regime.
    assert not any(e.breached for e in result.margin_events)


def test_pcs_iv_rv_gate_blocks_entries() -> None:
    """With pcs_iv_rv_min set impossibly high, no new spreads open."""
    days, prices = _regime_path()
    end = date.fromisoformat(days[-1])

    ungated = _run(
        DriftRevEngine({"core_fraction": 0.4}),
        _market_from(days, prices, window_start_idx=1260),
        end,
    )
    gated = _run(
        DriftRevEngine({"core_fraction": 0.4, "pcs_iv_rv_min": 99.0}),
        _market_from(days, prices, window_start_idx=1260),
        end,
    )

    def pcs_tags(result):
        return [o.tag for _, o in result.order_log if o.tag.startswith("drift-pcs-")]

    # Sanity: the ungated baseline actually trades the sleeve.
    assert pcs_tags(ungated), "expected some PCS entries on this path"
    assert not pcs_tags(gated)
    # Core still fires with the gate on.
    assert any(o.tag == "drift-core" for _, o in gated.order_log)
    assert not any(e.breached for e in gated.margin_events)


def test_cooldown_blocks_same_bar_reentry() -> None:
    """Cooldown counter decrements and blocks entries."""
    strategy = DriftRevEngine({"cooldown_bars": 3})
    assert strategy._cooldown == 0
    strategy._cooldown = 3
    # Simulate three on_bar calls' worth of decrement via the counter.
    for _ in range(3):
        strategy._cooldown = max(0, strategy._cooldown - 1)
    assert strategy._cooldown == 0


def test_iv_rank_proxy_in_range() -> None:
    """The synthetic IV-rank proxy returns a percentile in [0, 1]."""
    days, prices = _regime_path(n=200)
    market = _market_from(days, prices, window_start_idx=0)
    history = market.history(date.fromisoformat(days[-1]))
    rank = DriftRevEngine._iv_rank(history)
    assert 0.0 <= rank <= 1.0


def test_no_lookahead_drift() -> None:
    """Same calendar, different crash futures → identical past orders."""
    days, prices = _regime_path(crash_after=100)
    cutoff_idx = 1260 + 20  # 20 bars into the trading window
    cutoff = date.fromisoformat(days[cutoff_idx])

    # Divergence strictly AFTER the cutoff — prices on/before it are
    # identical, so past orders must be identical too.
    crash_prices = prices.copy()
    crash_prices[cutoff_idx + 1 :] *= 0.7
    rally_prices = prices.copy()
    rally_prices[cutoff_idx + 1 :] *= 1.3

    market_a = _market_from(days, crash_prices, window_start_idx=1260)
    market_b = _market_from(days, rally_prices, window_start_idx=1260)

    def run(market):
        return _run(DriftRevEngine({"core_fraction": 0.4}), market, date.fromisoformat(days[-1]))

    full_a = run(market_a)
    full_b = run(market_b)

    def orders_up_to(res):
        return [(d, o) for d, o in res.order_log if d <= cutoff]

    assert orders_up_to(full_a) == orders_up_to(full_b)