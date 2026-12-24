"""Tests for the Turtle advisory planner (indicators, regime machine,
System-1 filter, sizing) and the EMA-gated backtest strategy."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.strategy.turtle.indicators import (
    adx_series,
    donchian_channels,
    log_slope,
    log_slope_series,
    wilder_atr,
)
from src.signals.utils import ema_series
from src.strategy.turtle.planner import (
    REGIME_CHOP,
    REGIME_NEUTRAL,
    REGIME_TREND,
    TRADE_BREAKOUT,
    TRADE_CHANNEL,
    TurtleConfig,
    TurtlePlanner,
    classify_regime,
    replay_signals,
)

# ---------------------------------------------------------------------------
# Fixture builders
# ---------------------------------------------------------------------------


def _mkrows(closes, spread=0.5, start_year=2015):
    """Build aligned OHLCV dicts: high/low = close ± spread."""
    rows = []
    for i, c in enumerate(closes):
        rows.append(
            {
                "date": f"{start_year}-{1 + (i % 12)}-{1 + (i % 28):02d}",
                "open": c,
                "high": c + spread,
                "low": c - spread,
                "close": c,
            }
        )
    return rows


def _trend_closes(n=230, start=100.0, step=0.5):
    """Steady rise: ADX -> 100 (TREND), EMA50 > EMA200 (gate OK)."""
    return [start + step * i for i in range(n)]


def _choppy_closes(n=222, drift=0.02, amp=1.0, half=3, phase=0):
    """Triangle-wave oscillation with slight drift: ADX < 20 (CHOP),
    EMA50 > EMA200 (gate OK), and a trade-free prefix (validated via
    fixture search, 2026-12)."""
    closes = []
    p = 100.0
    for i in range(n):
        p += drift + (amp if (i + phase) % (2 * half) < half else -amp)
        closes.append(p)
    return closes


def _declining_closes(n=230, start=300.0, drop=0.65):
    """Steady decline: ADX -> 100 (TREND), EMA50 < EMA200 (gate FAILS)."""
    return [start - drop * i for i in range(n)]


def _propose(closes, *, system=1, trend_gate=False, equity=100_000.0,
            ema_gate=True, config_kwargs=None):
    kwargs = dict(system=system, trend_gate=trend_gate, ema_gate=ema_gate)
    if config_kwargs:
        kwargs.update(config_kwargs)
    config = TurtleConfig(**kwargs)
    planner = TurtlePlanner(config, equity=equity)
    return planner.propose("TEST", _mkrows(closes))


# ---------------------------------------------------------------------------
# indicators
# ---------------------------------------------------------------------------


def test_donchian_boundaries_and_no_lookahead():
    closes = np.arange(1.0, 26.0)  # 1..25
    entry_hi, exit_lo = donchian_channels(closes, entry_window=20, exit_window=10)
    # Channels use closes strictly before the evaluated bar (closes[:-1] = 1..24):
    # entry = max(5..24) = 24, exit = min(15..24) = 15.
    assert entry_hi == 24.0
    assert exit_lo == 15.0
    # Changing the evaluated bar's close must not move the channels.
    closes2 = closes.copy()
    closes2[-1] = 999.0
    assert donchian_channels(closes2, 20, 10) == (entry_hi, exit_lo)


def test_donchian_short_history_raises():
    with pytest.raises(ValueError):
        donchian_channels(np.arange(1.0, 10.0), 20, 10)


def test_wilder_atr_hand_computed():
    # 22 bars: bars 0..20 constant range (high 11, low 9, close 10) -> TR = 2.
    # Bar 21: high 13, low 9, close 12 -> TR = max(4, |13-10|, |9-10|) = 4.
    # ATR(20): seed = mean(tr[:20]) = 2; then (2*19 + 4)/20 = 2.1.
    highs = [11.0] * 21 + [13.0]
    lows = [9.0] * 22
    closes = [10.0] * 21 + [12.0]
    assert wilder_atr(highs, lows, closes, window=20) == pytest.approx(2.1)


def test_wilder_atr_too_short_raises():
    with pytest.raises(ValueError):
        wilder_atr([11.0] * 10, [9.0] * 10, [10.0] * 10, window=20)


def test_ema_series_hand_computed():
    # span=2: seed = mean(10, 20) = 15; alpha = 2/3;
    # ema[2] = (2/3)*30 + (1/3)*15 = 25.
    out = ema_series(np.array([10.0, 20.0, 30.0]), span=2)
    assert math.isnan(out[0])
    assert out[1] == pytest.approx(15.0)
    assert out[2] == pytest.approx(25.0)


def test_ema_series_short_raises():
    with pytest.raises(ValueError):
        ema_series(np.array([10.0, 20.0]), span=50)


def test_adx_series_flat_and_trending():
    n = 60
    # Flat: no movement -> ADX 0 (defined bars).
    highs = [10.5] * n
    lows = [9.5] * n
    closes = [10.0] * n
    adx_flat = adx_series(highs, lows, closes, window=14)
    assert math.isnan(adx_flat[0])  # warmup
    assert adx_flat[2 * 14 - 1:] == pytest.approx(0.0)

    # Steady rise, constant range: +DM dominant, -DM = 0 -> ADX 100.
    closes = [100.0 + 0.5 * i for i in range(n)]
    highs = [c + 0.5 for c in closes]
    lows = [c - 0.5 for c in closes]
    adx_trend = adx_series(highs, lows, closes, window=14)
    assert adx_trend[-1] == pytest.approx(100.0)


def test_adx_series_too_short_raises():
    with pytest.raises(ValueError):
        adx_series([1.0] * 10, [0.5] * 10, [0.8] * 10, window=14)


def test_log_slope_series_matches_scalar():
    closes = 100.0 * (1.001 ** np.arange(300))
    series = log_slope_series(closes, lookback=252)
    assert math.isnan(series[0])
    assert series[-1] == pytest.approx(log_slope(closes, lookback=252))
    assert series[252 - 1] == pytest.approx(
        log_slope(closes[:252], lookback=252)
    )


def test_log_slope_short_raises():
    with pytest.raises(ValueError):
        log_slope(np.arange(1.0, 100.0), lookback=252)


# ---------------------------------------------------------------------------
# regime classification
# ---------------------------------------------------------------------------


def test_classify_regime_boundaries():
    cfg = TurtleConfig()
    assert classify_regime(19.9, cfg) == REGIME_CHOP
    assert classify_regime(20.0, cfg) == REGIME_NEUTRAL
    assert classify_regime(40.0, cfg) == REGIME_NEUTRAL
    assert classify_regime(40.1, cfg) == REGIME_TREND
    assert classify_regime(float("nan"), cfg) == REGIME_NEUTRAL
    assert classify_regime(None, cfg) == REGIME_NEUTRAL


# ---------------------------------------------------------------------------
# config validation
# ---------------------------------------------------------------------------


def test_config_validation():
    with pytest.raises(ValueError):
        TurtleConfig(system=3)
    with pytest.raises(ValueError):
        TurtleConfig(risk_pct=0.0)
    with pytest.raises(ValueError):
        TurtleConfig(entry_window=0)
    with pytest.raises(ValueError):
        TurtleConfig(adx_window=1)
    with pytest.raises(ValueError):
        TurtleConfig(adx_chop=40, adx_trend=20)
    with pytest.raises(ValueError):
        TurtleConfig(ema_fast=200, ema_slow=50)


def test_planner_short_history_raises():
    planner = TurtlePlanner(TurtleConfig())
    with pytest.raises(ValueError):
        planner.propose("TEST", _mkrows([100.0] * 10))


def test_planner_empty_rows_raises():
    with pytest.raises(ValueError):
        TurtlePlanner(TurtleConfig()).propose("TEST", [])


def test_planner_rejects_nonpositive_equity():
    with pytest.raises(ValueError):
        TurtlePlanner(TurtleConfig(), equity=0)


# ---------------------------------------------------------------------------
# regime machine: trend-regime breakouts
# ---------------------------------------------------------------------------


def test_trend_breakout_entry_system2():
    # Steady rise: trade opens early (bar ~20) and rides; the eval bar is
    # a further breakout while long -> HOLD riding. Use system=2 on a
    # fresh-breakout fixture instead: rise, pullback (exits the first
    # trade), then the eval bar breaks out again.
    closes = _trend_closes(230)
    p = closes[-1]
    for _ in range(12):
        p -= 3.0
        closes.append(p)
    for _ in range(9):
        p += 4.4
        closes.append(p)
    # Eval bar (last) is a fresh breakout; prefix holds a WON breakout.
    prop = _propose(closes, system=2)
    assert prop.regime == REGIME_TREND
    assert prop.state == "ENTRY"
    assert prop.trade_type == TRADE_BREAKOUT
    assert prop.system_filter == "N/A"
    assert prop.long is False  # state as of the START of the eval bar


def test_system1_skips_after_winning_breakout():
    # Same fixture as above under System 1: previous breakout WON -> SKIP.
    closes = _trend_closes(230)
    p = closes[-1]
    for _ in range(12):
        p -= 3.0
        closes.append(p)
    for _ in range(9):
        p += 4.4
        closes.append(p)
    prop = _propose(closes, system=1)
    assert prop.state == "HOLD"
    assert prop.system_filter == "SKIP"
    assert "WON" in prop.reason
    assert prop.last_trade is not None and prop.last_trade.won is True


def test_trend_breakdown_exit_on_eval_bar():
    # Rise, then a two-bar pullback whose SECOND bar (the eval bar) is the
    # first close below the 10d low -> EXIT [breakdown] while long.
    closes = _trend_closes(230)
    closes += [closes[-1] - 3.0, closes[-1] - 6.0]
    prop = _propose(closes)
    assert prop.long is True
    assert prop.state == "EXIT"
    assert prop.trade_type == TRADE_BREAKOUT
    assert "breakdown" in prop.reason


def test_breakout_while_long_is_hold_no_pyramiding():
    # Rise plus two more rising bars: the trade rides; a further breakout
    # while long is ignored (no pyramiding).
    closes = _trend_closes(230) + [100.0 + 0.5 * 230 + 0.5, 100.0 + 0.5 * 231 + 0.5]
    prop = _propose(closes)
    assert prop.long is True
    assert prop.state == "HOLD"
    assert "riding" in prop.reason


# ---------------------------------------------------------------------------
# regime machine: chop-regime channel trades
# ---------------------------------------------------------------------------


def test_chop_entry_at_lower_band():
    closes = _choppy_closes()
    lo10 = min(closes[-10:])
    closes = closes[:-1] + [lo10 - 0.5]  # eval bar touches below the 10d low
    prop = _propose(closes)
    assert prop.regime == REGIME_CHOP
    assert prop.ema_ok is True
    assert prop.state == "ENTRY"
    assert prop.trade_type == TRADE_CHANNEL
    assert prop.system_filter == "N/A (channel trade)"
    assert prop.long is False


def test_chop_exit_at_upper_band():
    # Channel entry on a dip just below the 10d low, then two gentle
    # rising bars reach the 20d high while ADX stays < 20 -> upper-band
    # exit.
    closes = _choppy_closes()
    lo10 = min(closes[-10:])
    closes = closes[:-1] + [lo10 - 0.5]
    top20 = max(closes[:-1][-20:])
    closes += [lo10 + 1.5, top20 + 0.5]
    prop = _propose(closes)
    assert prop.long is True
    assert prop.trade_type == TRADE_CHANNEL
    assert prop.state == "EXIT"
    assert "upper-band" in prop.reason


def test_chop_exit_on_regime_flip():
    # A dip well below the 10d low opens a channel trade; a gentle grind
    # up pushes ADX across the chop threshold before price reaches the
    # 20d high -> regime-flip exit (fixture validated end-to-end).
    closes = _choppy_closes(half=4, phase=1)
    lo10 = min(closes[-10:])
    closes = closes[:-1] + [lo10 - 10.0]  # dip: channel entry
    p = lo10 - 10.0
    for _ in range(6):  # grind up: ADX crosses 20 before the upper band
        p += 0.5
        closes.append(p)
    prop = _propose(closes)
    assert prop.long is True
    assert prop.trade_type == TRADE_CHANNEL
    assert prop.state == "EXIT"
    assert "regime flip" in prop.reason


def test_chop_upper_touch_is_sell_signal_not_entry():
    # In chop, a close above the 20d high is a SELL signal — flat means
    # no entry (the upper band is the exit side, not the entry side).
    closes = _choppy_closes()
    hi20 = max(closes[-20:])
    closes = closes[:-1] + [hi20 + 2.0]
    prop = _propose(closes)
    assert prop.regime == REGIME_CHOP
    assert prop.state == "HOLD"
    assert "SELL signal" in prop.reason


def test_channel_trades_do_not_feed_breakout_filter():
    # Replay a choppy series: trades are tagged channel; no breakout
    # records exist, so the filter basis stays empty.
    closes = _choppy_closes(n=240)
    config = TurtleConfig()
    records = replay_signals(
        np.asarray(closes),
        [c + 0.5 for c in closes],
        [c - 0.5 for c in closes],
        [f"d{i}" for i in range(len(closes))],
        config,
    )
    assert records, "expected channel trades in a zigzag"
    assert all(r.trade_type == TRADE_CHANNEL for r in records)


# ---------------------------------------------------------------------------
# EMA gate
# ---------------------------------------------------------------------------


def test_ema_gate_suppresses_breakout_in_declining_name():
    closes = _declining_closes()
    hi20 = max(closes[-21:-1])
    closes = closes[:-1] + [hi20 + 2.0]  # fresh breakout at the eval bar
    prop = _propose(closes, ema_gate=True)
    assert prop.regime == REGIME_TREND
    assert prop.ema_ok is False
    assert prop.state == "HOLD"
    assert "ema gate" in prop.reason


def test_ema_gate_off_takes_the_breakout():
    closes = _declining_closes()
    hi20 = max(closes[-20:])
    closes = closes[:-1] + [hi20 + 2.0]
    prop = _propose(closes, ema_gate=False)
    assert prop.state == "ENTRY"
    assert prop.trade_type == TRADE_BREAKOUT
    # Declining prefix never broke out -> no breakout history for the
    # filter: the reachable "PASS (no history)" path.
    assert prop.system_filter == "PASS (no history)"
    assert prop.last_trade is None


# ---------------------------------------------------------------------------
# sizing
# ---------------------------------------------------------------------------


def test_sizing_formula_on_flat_series():
    # Constant range (high = close+1, low = close-1) -> TR = 2 -> ATR = 2.
    # Gentle rise keeps the EMA gate passing; flat would make EMA50 == EMA200.
    closes = [100.0 + 0.02 * i for i in range(220)]
    rows = _mkrows(closes, spread=1.0)
    planner = TurtlePlanner(TurtleConfig(), equity=100_000.0)
    prop = planner.propose("TEST", rows)
    assert prop.atr_n == pytest.approx(2.0)
    # unit = floor(1% * 100k / (2*2)) = floor(1000/4) = 250
    assert prop.unit_shares == 250
    assert prop.risk_dollars == pytest.approx(250 * 4.0)


def test_sizing_on_entry_proposal():
    closes = _trend_closes(230)
    p = closes[-1]
    for _ in range(12):
        p -= 3.0
        closes.append(p)
    for _ in range(9):
        p += 4.4
        closes.append(p)
    prop = _propose(closes, system=2)
    assert prop.state == "ENTRY"
    expected = int(math.floor(100_000.0 * 0.01 / (2.0 * prop.atr_n)))
    assert prop.unit_shares == expected
    assert prop.stop == pytest.approx(closes[-1] - 2 * prop.atr_n)
    assert prop.risk_dollars == pytest.approx(prop.unit_shares * 2 * prop.atr_n)


# ---------------------------------------------------------------------------
# replay bookkeeping
# ---------------------------------------------------------------------------


def test_replay_tags_breakout_and_channel_types():
    # Trend fixture: the early rise opens a breakout trade; the pullback
    # exits it. All records are breakout-type.
    closes = _trend_closes(230)
    p = closes[-1]
    for _ in range(12):
        p -= 3.0
        closes.append(p)
    config = TurtleConfig()
    records = replay_signals(
        np.asarray(closes),
        [c + 0.5 for c in closes],
        [c - 0.5 for c in closes],
        [f"d{i}" for i in range(len(closes))],
        config,
    )
    assert records and records[0].trade_type == TRADE_BREAKOUT
    assert not records[0].is_open
    assert records[0].won is True  # exited near the peak, above the early entry