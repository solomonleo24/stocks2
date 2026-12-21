"""Contract + boundary tests for the sandbox strategy batch.

Covers the strategy-creator contract for all six new strategies:
warmup ValueError, pre-fit RuntimeError, hand-computed boundary
signals, no-lookahead, and determinism.
"""

import numpy as np
import pytest

from src.backtest.engine import technical_from_bars
from src.signals.base import Action, BaseStrategy
from src.signals.crash_reversal import CrashReversalStrategy
from src.signals.high52 import High52ProximityStrategy
from src.signals.pullback_in_strength import PullbackInStrengthStrategy
from src.signals.rsi2_pullback import Rsi2PullbackStrategy
from src.signals.turtle import TurtleLongOnlyStrategy
from src.signals.turtle_trend import TurtleTrendGateStrategy

ALL_CLASSES = [
    TurtleLongOnlyStrategy,
    Rsi2PullbackStrategy,
    CrashReversalStrategy,
    High52ProximityStrategy,
    PullbackInStrengthStrategy,
    TurtleTrendGateStrategy,
]


def _tech(close):
    """Build a Technical from a close array (dummy dates)."""
    close = np.asarray(close, dtype=float)
    dates = np.array([f"2020-01-{i + 1:02d}" for i in range(len(close))],
                     dtype=object)
    return technical_from_bars("TEST", dates, close)


def _ramp_up(n=300, start=10.0, drift=1.02):
    """Monotonically rising close series."""
    return start * drift ** np.arange(n)


class TestContract:
    @pytest.mark.parametrize("cls", ALL_CLASSES)
    def test_predict_before_fit_raises(self, cls):
        with pytest.raises(RuntimeError):
            cls().predict(100.0)

    @pytest.mark.parametrize("cls", ALL_CLASSES)
    def test_short_history_raises_value_error(self, cls):
        with pytest.raises(ValueError):
            cls().fit(_tech(np.arange(3, dtype=float) + 10.0))

    @pytest.mark.parametrize("cls", ALL_CLASSES)
    def test_determinism(self, cls):
        closes = _ramp_up(400)
        a, b = cls(), cls()
        a.fit(_tech(closes))
        b.fit(_tech(closes))
        for price in (closes[-1] * 1.01, closes[-1], closes[-1] * 0.9):
            assert a.predict(price) == b.predict(price)

    @pytest.mark.parametrize("cls", ALL_CLASSES)
    def test_no_lookahead(self, cls):
        """Signals at bar t must not change when future bars change."""
        closes = _ramp_up(400)
        s1, s2 = cls(), cls()
        s1.fit(_tech(closes))
        alt = closes.copy()
        alt[350:] *= 3.0  # corrupt the future
        s2.fit(_tech(alt))
        # Evaluate at the close of bar 300 (price == closes[300] means the
        # strategy must ignore everything after it).
        assert s1.predict(closes[300]) == s2.predict(alt[300])


class TestTurtle:
    def test_breakout_above_channel_buys(self):
        # Flat 300 bars at 100, then a close above the 20-day high.
        closes = np.full(300, 100.0)
        s = TurtleLongOnlyStrategy(entry_window=20, exit_window=10)
        s.fit(_tech(closes))
        assert s.predict(100.5) == Action.BUY   # new high vs prior 20
        assert s.predict(100.0) == Action.HOLD  # not above the channel

    def test_breakdown_below_channel_sells(self):
        closes = np.full(300, 100.0)
        s = TurtleLongOnlyStrategy(entry_window=20, exit_window=10)
        s.fit(_tech(closes))
        assert s.predict(99.5) == Action.SELL

    def test_breakout_blocked_by_trend_sma(self):
        # Rising then dipping below the 200-SMA: breakout must be blocked.
        closes = np.concatenate([np.full(150, 100.0),
                                 np.linspace(100.0, 130.0, 150)])
        s = TurtleLongOnlyStrategy(entry_window=20, exit_window=10,
                                   trend_sma=200)
        s.fit(_tech(closes))
        # Price just above the 20d high but below the 200d SMA.
        assert s.predict(129.0) == Action.HOLD

    def test_channel_excludes_current_bar(self):
        # If the current bar were inside the channel, a new high could
        # never fire. Verify the boundary: price exactly at the prior
        # max → HOLD; one tick above → BUY.
        closes = np.full(300, 100.0)
        s = TurtleLongOnlyStrategy(entry_window=20, exit_window=10)
        s.fit(_tech(closes))
        assert s.predict(100.0) == Action.HOLD
        assert s.predict(100.0 + 1e-9) == Action.BUY


class TestRsi2:
    def test_two_down_days_oversold_buys(self):
        # Steady uptrend then TWO consecutive down days → RSI(2) = 0.
        closes = _ramp_up(300)
        d1 = closes[-1] * 0.97
        d2 = d1 * 0.97
        closes = np.append(closes, [d1, d2])
        s = Rsi2PullbackStrategy(trend_sma=200)
        s.fit(_tech(closes[:-1]))
        # Evaluate the second down day's close.
        assert s.predict(closes[-1]) == Action.BUY

    def test_midrange_rsi_holds(self):
        # Alternating +0.5%/-0.3% days → RSI(2) ≈ 62: no signal.
        closes = [100.0]
        for i in range(300):
            closes.append(closes[-1] * (1.005 if i % 2 == 0 else 0.997))
        s = Rsi2PullbackStrategy(trend_sma=None)
        s.fit(_tech(closes))
        assert s.predict(closes[-1] * 1.001) == Action.HOLD

    def test_pure_uptrend_fires_exit_not_entry(self):
        # RSI(2) = 100 in a monotonic ramp → SELL (exit) side, never BUY.
        closes = _ramp_up(300)
        s = Rsi2PullbackStrategy(trend_sma=None)
        s.fit(_tech(closes))
        assert s.predict(closes[-1] * 1.001) == Action.SELL

    def test_below_trend_sma_no_buy(self):
        closes = _ramp_up(300)
        s = Rsi2PullbackStrategy(trend_sma=200)
        s.fit(_tech(closes))
        # A -10% day: very oversold but far below the 200-SMA.
        assert s.predict(closes[-1] * 0.90) != Action.BUY


def _uptrend_with_noise(n=300, seed=7):
    """Drifting-up random walk that stays above its own 200-SMA."""
    rng = np.random.default_rng(seed)
    return 100 * np.cumprod(1 + rng.normal(0.002, 0.01, n))


class TestCrashReversal:
    def test_three_sigma_flush_buys(self):
        # Uptrending base, then a flush beyond 3σ of recent vol.
        base = _uptrend_with_noise()
        sigma_bar = float(np.std(np.diff(base) / base[:-1], ddof=1))
        s = CrashReversalStrategy(crash_sigma=3.0, vol_window=60,
                                  trend_sma=200)
        s.fit(_tech(base))
        crash_price = base[-1] * (1 - 4 * sigma_bar)
        assert s.predict(crash_price) == Action.BUY

    def test_mild_down_day_never_buys(self):
        # -0.5% day is not a crash. (Above the 20-SMA it emits the
        # reclaim SELL — a no-op when flat; below it, HOLD.)
        base = _uptrend_with_noise()
        s = CrashReversalStrategy(crash_sigma=3.0, vol_window=60,
                                  trend_sma=200)
        s.fit(_tech(base))
        assert s.predict(base[-1] * 0.995) != Action.BUY

    def test_below_reclaim_sma_holds(self):
        # Constructed regime: flat base, run up, mild pullback. Price
        # sits above the 200-SMA (trend intact), below the 20-SMA
        # (no reclaim exit), and the day is not a 3σ crash → HOLD.
        flat = np.full(250, 100.0)
        up = 100 * np.cumprod(np.r_[1, np.full(29, 1.003)])
        down = up[-1] * np.cumprod(np.r_[1, np.full(19, 0.9985)])
        base = np.concatenate([flat, up, down])
        s = CrashReversalStrategy(crash_sigma=3.0, vol_window=60,
                                  trend_sma=200)
        s.fit(_tech(base))
        assert s.predict(base[-1] * 0.996) == Action.HOLD

    def test_flush_in_downtrend_no_buy(self):
        # Mirror image: declining base → trend filter blocks the buy.
        base = 200 * np.cumprod(1 - np.abs(
            np.random.default_rng(3).normal(0.002, 0.01, 300)))
        sigma_bar = float(np.std(np.diff(base) / base[:-1], ddof=1))
        s = CrashReversalStrategy(crash_sigma=3.0, vol_window=60,
                                  trend_sma=200)
        s.fit(_tech(base))
        assert s.predict(base[-1] * (1 - 4 * sigma_bar)) != Action.BUY


class TestHigh52:
    def test_near_high_buys(self):
        closes = np.concatenate([np.linspace(50.0, 100.0, 252),
                                 np.full(48, 100.0)])
        s = High52ProximityStrategy(window=252, buy_ratio=0.95,
                                    exit_ratio=0.80)
        s.fit(_tech(closes))
        assert s.predict(96.0) == Action.BUY    # 0.96 ratio
        assert s.predict(90.0) == Action.HOLD   # between bands

    def test_breakdown_sells(self):
        closes = np.concatenate([np.linspace(50.0, 100.0, 252),
                                 np.full(48, 100.0)])
        s = High52ProximityStrategy(window=252, buy_ratio=0.95,
                                    exit_ratio=0.80)
        s.fit(_tech(closes))
        assert s.predict(79.0) == Action.SELL   # < 0.80 ratio

    def test_trend_gate_blocks_bear_rally_entry(self):
        # Flat 100, decline to 80, spike back to 92: ratio 0.92 of the
        # high (buy zone) but price sits below the 200-SMA (~94) → the
        # gate must block the BUY (bear-rally re-entry filter).
        flat = np.full(200, 100.0)
        down = np.linspace(100.0, 80.0, 60)[1:]
        spike = np.linspace(80.0, 92.0, 40)[1:]
        closes = np.concatenate([flat, down, spike])
        s_gated = High52ProximityStrategy(window=252, buy_ratio=0.90,
                                          exit_ratio=0.75, trend_sma=200)
        s_gated.fit(_tech(closes))
        assert s_gated.predict(closes[-1]) == Action.HOLD

        # Sanity: without the gate the same price is a BUY.
        s_plain = High52ProximityStrategy(window=252, buy_ratio=0.90,
                                          exit_ratio=0.75)
        s_plain.fit(_tech(closes))
        assert s_plain.predict(closes[-1]) == Action.BUY


class TestPullbackInStrength:
    def test_oversold_near_high_buys(self):
        closes = np.concatenate([np.linspace(50.0, 100.0, 252),
                                 np.full(46, 100.0), [97.0, 92.0]])
        s = PullbackInStrengthStrategy(high_window=252, min_ratio=0.85)
        s.fit(_tech(closes[:-1]))
        # Two down days (RSI ~0) at 0.92 of the high → buy.
        assert s.predict(closes[-1]) == Action.BUY

    def test_oversold_far_from_high_no_buy(self):
        # Deep drawdown name: oversold but only 60% of its high.
        closes = np.concatenate([np.linspace(50.0, 100.0, 252),
                                 np.linspace(100.0, 60.0, 46),
                                 [58.0, 55.0]])
        s = PullbackInStrengthStrategy(high_window=252, min_ratio=0.85)
        s.fit(_tech(closes[:-1]))
        assert s.predict(closes[-1]) != Action.BUY


class _Stub(BaseStrategy):
    """Fixed-action stub for ensemble tests."""

    def __init__(self, action: int = 0, need: int = 5) -> None:
        self._action = Action(action)
        self._need = need

    @property
    def strategy_id(self) -> str:
        return f"stub_{int(self._action)}"

    def fit(self, technical):
        if len(technical.raw.close) < self._need:
            raise ValueError("warmup")

    def predict(self, price: float) -> Action:
        return self._action


class TestEnsemble:
    def test_predict_before_fit_raises(self):
        from src.signals.ensemble import EnsembleStrategy

        with pytest.raises(RuntimeError):
            EnsembleStrategy([(_Stub, {"action": 1})]).predict(10.0)

    def test_all_short_history_raises(self):
        from src.signals.ensemble import EnsembleStrategy

        with pytest.raises(ValueError):
            EnsembleStrategy([(_Stub, {"action": 1, "need": 50})]).fit(
                _tech(np.arange(10, dtype=float) + 100.0)
            )

    def test_majority_buys(self):
        from src.signals.ensemble import EnsembleStrategy

        ens = EnsembleStrategy(
            [(_Stub, {"action": 1}), (_Stub, {"action": 1}),
             (_Stub, {"action": 0})],
            buy_threshold=0.5, sell_threshold=-0.5,
        )
        ens.fit(_tech(np.arange(10, dtype=float) + 100.0))
        assert ens.predict(100.0) == Action.BUY

    def test_opposing_views_hold(self):
        from src.signals.ensemble import EnsembleStrategy

        ens = EnsembleStrategy(
            [(_Stub, {"action": 1}), (_Stub, {"action": -1})],
            buy_threshold=0.5, sell_threshold=-0.5,
        )
        ens.fit(_tech(np.arange(10, dtype=float) + 100.0))
        assert ens.predict(100.0) == Action.HOLD

    def test_warming_member_excluded_from_vote(self):
        from src.signals.ensemble import EnsembleStrategy

        ens = EnsembleStrategy(
            [(_Stub, {"action": 1, "need": 5}),
             (_Stub, {"action": -1, "need": 500})],
            buy_threshold=0.5, sell_threshold=-0.5,
        )
        ens.fit(_tech(np.arange(10, dtype=float) + 100.0))
        # Only the BUY member is fitted → unanimous BUY.
        assert ens.predict(100.0) == Action.BUY


class TestTurtleTrendGate:
    def test_breakout_with_positive_slope_buys(self):
        closes = _ramp_up(400)
        s = TurtleTrendGateStrategy(slope_lookback=252)
        s.fit(_tech(closes))
        assert s.predict(closes[-1] * 1.01) == Action.BUY

    def test_breakout_with_negative_slope_blocked(self):
        # Long decline then a small bounce above the 20d high.
        closes = 200 * 0.995 ** np.arange(350)
        closes = np.append(closes, closes[-1] * np.array([1.01, 1.02, 1.03]))
        s = TurtleTrendGateStrategy(slope_lookback=252)
        s.fit(_tech(closes[:-1]))
        assert s.predict(closes[-1]) != Action.BUY

    def test_negative_slope_exit(self):
        closes = 200 * 0.995 ** np.arange(350)
        s = TurtleTrendGateStrategy(slope_lookback=252)
        s.fit(_tech(closes))
        # Price inside the channel but slope negative → regime exit.
        assert s.predict(closes[-1]) == Action.SELL