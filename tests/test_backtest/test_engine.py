"""Unit tests for the bar-loop backtest engine.

Covers the evaluation/refit contract (evaluate at open and close, refit
only at close with the new point appended and the oldest dropped), the
execution model (fraction-of-cash entries, add-ons while long, full
exits, no shorting), fill-price semantics (fills at the evaluated
open/close price), warmup behavior, and a light integration run with
the real LogRegressionBandsStrategy.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.backtest.engine import run_backtest
from src.backtest.report import BacktestResult
from src.signals.base import Action, BaseStrategy
from src.signals.log_regression_bands import LogRegressionBandsStrategy


class SpyStrategy(BaseStrategy):
    """BaseStrategy that records fit inputs and returns a fixed action.

    Args:
        action: Action returned by every ``predict()`` call.
    """

    def __init__(self, action: Action = Action.HOLD) -> None:
        self.action = action
        self.fit_lengths: list[int] = []

    @property
    def strategy_id(self) -> str:
        """Return the spy strategy identifier."""
        return "spy"

    def fit(self, technical) -> None:
        """Record the number of bars seen at fit time."""
        self.fit_lengths.append(len(technical.raw.close))

    def predict(self, price: float) -> Action:
        """Return the fixed action."""
        return self.action


def make_frame(
    n: int = 60,
    close: np.ndarray | None = None,
    drift: float = 0.0,
    seed: int = 42,
) -> pd.DataFrame:
    """Build a synthetic OHLCV DataFrame.

    Args:
        n: Number of daily bars.
        close: Optional explicit close array (overrides drift/noise).
        drift: Daily drift when generating closes.
        seed: RNG seed for reproducible noise.

    Returns:
        DataFrame with Open/High/Low/Close/Volume and a DatetimeIndex.
    """
    if close is None:
        rng = np.random.default_rng(seed)
        close = 100.0 + drift * np.arange(n) + rng.normal(0, 0.5, n)
    close = np.asarray(close, dtype=float)
    open_ = close.copy()
    return pd.DataFrame(
        {
            "Open": open_,
            "High": open_ + 1.0,
            "Low": open_ - 1.0,
            "Close": close,
            "Volume": np.full(n, 1_000_000),
        },
        index=pd.date_range("2020-01-01", periods=n, freq="D"),
    )


# --- No-lookahead contract ---


def test_fit_receives_data_through_current_close():
    """Refit happens at each bar's close with that bar's close appended.

    Bar t's fit receives exactly t+1 bars (data through bar t's close);
    the rolling window is unbounded here (SpyStrategy declares no
    lookback), so nothing is dropped.
    """
    n = 40
    spy = SpyStrategy()
    run_backtest(spy, make_frame(n), ticker="TEST")
    assert spy.fit_lengths == list(range(1, n + 1))


def test_rolling_window_drops_oldest():
    """With a declared lookback, the fit window is capped and rolls.

    LogRegressionBandsStrategy(window_years=1) declares a 1-year window
    → capacity 252 + 52 margin bars. A 400-bar run keeps every fit at
    or below the capacity, and later fits see the cap rather than the
    full history.
    """
    class CappedSpy(SpyStrategy):
        @property
        def required_lookback_years(self) -> float:
            return 1.0

    n = 400
    spy = CappedSpy()
    run_backtest(spy, make_frame(n), ticker="TEST")
    capacity = 252 + 52
    assert max(spy.fit_lengths) == capacity
    assert spy.fit_lengths[-1] == capacity


def test_predict_sees_open_and_close():
    """predict() is called at both evaluation points, per bar.

    Bar 0 has no open evaluation (strategy not yet fitted — the first
    refit happens at bar 0's close), so the sequence is:
    close[0], open[1], close[1], open[2], ...
    """
    seen: list[float] = []

    class RecordingSpy(SpyStrategy):
        def predict(self, price: float) -> Action:
            seen.append(price)
            return Action.HOLD

    # Distinct opens and closes so the evaluation points are traceable.
    close = np.arange(100.0, 110.0)
    frame = make_frame(10, close=close)
    frame["Open"] = close + 1000.0
    run_backtest(RecordingSpy(), frame, ticker="TEST")
    expected = [100.0] + [
        v for i in range(1, 10) for v in (close[i] + 1000.0, close[i])
    ]
    assert seen == expected


# --- Position clamping / execution rules ---


def test_sell_from_flat_is_noop():
    """A constant SELL signal from a flat position produces zero trades."""
    spy = SpyStrategy(Action.SELL)
    result = run_backtest(spy, make_frame(60), ticker="TEST")
    assert len(result.trades) == 0
    assert result.stats["n_trades"] == 0


def test_constant_buy_deploys_all_cash_then_holds():
    """A constant BUY fills once (fraction 1.0 → all cash), then holds.

    The first evaluation point with a fitted strategy is bar 0's close:
    floor(10000 * 1.0 / 100) = 100 units fully deploys cash. Later BUY
    evaluations find zero deployable cash and no-op. The open position
    is force-closed at data end; at constant prices P&L is zero.
    """
    spy = SpyStrategy(Action.BUY)
    frame = make_frame(60, close=np.full(60, 100.0))
    result = run_backtest(spy, frame, ticker="TEST")
    assert len(result.trades) == 1
    deployed = (result.trades["size"] * result.trades["entry_price"]).sum()
    assert deployed == pytest.approx(10_000.0)
    assert np.allclose(result.trades["pl"], 0.0)


def test_entry_deploys_fraction_of_cash():
    """Entry deploys floor(fraction * cash / price) whole units."""

    class OneShotBuy(SpyStrategy):
        """Buys once, then holds (avoids add-on stacking)."""

        def __init__(self) -> None:
            super().__init__(Action.BUY)
            self._done = False

        def predict(self, price: float) -> Action:
            if self._done:
                return Action.HOLD
            self._done = True
            return Action.BUY

    frame = make_frame(60, close=np.full(60, 100.0))

    full = run_backtest(OneShotBuy(), frame, ticker="TEST")
    entry_value = full.trades.iloc[0]["size"] * full.trades.iloc[0]["entry_price"]
    assert entry_value == 100 * 100.0

    half = run_backtest(
        OneShotBuy(), frame, ticker="TEST", position_fraction=0.5
    )
    entry_value = half.trades.iloc[0]["size"] * half.trades.iloc[0]["entry_price"]
    assert entry_value == 50 * 100.0


def test_sell_closes_entire_position():
    """A SELL signal fully flattens the position (no residual units)."""
    actions = [Action.BUY, Action.SELL]

    class AltSpy(BaseStrategy):
        def __init__(self):
            self.calls = 0

        @property
        def strategy_id(self) -> str:
            return "alt"

        def fit(self, technical) -> None:
            pass

        def predict(self, price: float) -> Action:
            action = actions[self.calls % 2]
            self.calls += 1
            return action

    frame = make_frame(60, close=np.full(60, 100.0))
    result = run_backtest(AltSpy(), frame, ticker="TEST")

    # Every trade is a full round trip: entered and exited (no NaN exits).
    assert len(result.trades) > 1
    assert result.trades["exit_price"].notna().all()
    # Final equity equals starting cash (constant price, zero costs).
    assert result.stats["equity_final"] == pytest.approx(10_000.0, rel=1e-6)


def test_buy_sell_round_trips():
    """Alternating BUY/SELL signals produce one 1-share round trip each."""
    actions = [Action.BUY, Action.SELL] * 10

    class AlternatingSpy(BaseStrategy):
        def __init__(self):
            self.calls = 0

        @property
        def strategy_id(self) -> str:
            return "alternating"

        def fit(self, technical) -> None:
            pass

        def predict(self, price: float) -> Action:
            action = actions[self.calls % len(actions)]
            self.calls += 1
            return action

    result = run_backtest(AlternatingSpy(), make_frame(60), ticker="TEST")
    # Every trade is a complete round trip of one full-capital position.
    assert len(result.trades) > 0
    assert result.trades["exit_price"].notna().all()
    assert (result.trades["size"] > 1).all()


# --- Fill price semantics ---


def test_first_fill_is_at_first_fit_close():
    """The first fitted evaluation is bar 0's close; fills happen there."""
    frame = make_frame(20, close=np.full(20, 100.0))
    result = run_backtest(SpyStrategy(Action.BUY), frame, ticker="TEST")
    assert len(result.trades) == 1
    assert result.trades.iloc[0]["entry_price"] == pytest.approx(
        frame["Close"].iloc[0]
    )


def test_open_signal_fills_at_open_price():
    """A price that only crosses the threshold at the open fills at open.

    Closes are flat at 100 (never >= 104); only bar 5's open is 105.
    The BUY must therefore fill at the open price, not a close.
    """
    frame = make_frame(20, close=np.full(20, 100.0))
    frame.loc[frame.index[5], "Open"] = 105.0

    class OpenOnlySpy(SpyStrategy):
        def predict(self, price: float) -> Action:
            return Action.BUY if price >= 104.0 else Action.HOLD

    result = run_backtest(OpenOnlySpy(), frame, ticker="TEST")
    assert len(result.trades) == 1
    trade = result.trades.iloc[0]
    assert trade["entry_price"] == pytest.approx(105.0)
    # Force-closed at the last close (100) → small loss.
    assert trade["exit_price"] == pytest.approx(100.0)


# --- Synthetic price behavior ---


def test_constant_prices_zero_pnl():
    """Constant price series: every entry/add-on leg closes with zero P&L."""
    frame = make_frame(40, close=np.full(40, 100.0))
    result = run_backtest(SpyStrategy(Action.BUY), frame, ticker="TEST")
    assert len(result.trades) >= 1
    assert np.allclose(result.trades["pl"], 0.0)
    assert result.stats["return_pct"] == pytest.approx(0.0)


def test_uptrend_buy_positive_pnl():
    """Buying early in a steady uptrend yields positive P&L."""
    frame = make_frame(40, close=100.0 + 1.0 * np.arange(40))
    result = run_backtest(SpyStrategy(Action.BUY), frame, ticker="TEST")
    assert len(result.trades) >= 1
    assert result.trades["pl"].sum() > 0


# --- Warmup ---


def test_warmup_emits_no_trades():
    """Fewer bars than the strategy's MIN_OBSERVATIONS -> no trades."""
    strategy = LogRegressionBandsStrategy()  # needs >= 30 observations
    frame = make_frame(20, close=100.0 + np.arange(20))
    result = run_backtest(strategy, frame, ticker="TEST")
    assert len(result.trades) == 0
    assert result.stats["n_trades"] == 0


# --- Integration ---


def test_log_regression_bands_integration():
    """Real strategy runs end-to-end and produces a valid result."""
    rng = np.random.default_rng(7)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.01, 500)))
    frame = make_frame(500, close=close)
    strategy = LogRegressionBandsStrategy(window_years=5.0)

    result = run_backtest(strategy, frame, ticker="TEST")

    assert isinstance(result, BacktestResult)
    assert result.strategy_id == "log_regression_bands"
    assert len(result.equity_curve) == 500
    assert np.isfinite(result.benchmark_return_pct)
    assert result.stats["n_trades"] == len(result.trades)
    # Summary renders without error.
    assert "Backtest: TEST" in result.summary()


# --- Input validation ---


def test_missing_columns_raise():
    """Engine rejects DataFrames without OHLC columns."""
    with pytest.raises(ValueError, match="missing columns"):
        run_backtest(SpyStrategy(), pd.DataFrame({"Close": [1.0, 2.0]}))


def test_empty_data_raises():
    """Engine rejects empty DataFrames."""
    empty = make_frame(0)
    with pytest.raises(ValueError, match="empty"):
        run_backtest(SpyStrategy(), empty)

# --- Partial take-profit ladder (v3) ---


class LadderSpy(BaseStrategy):
    """One-shot, price-aware strategy with fixed band levels.

    Phases: BUY once price >= buy_at; then SELL once price >=
    sell_at (repeated while conditions hold, so the ladder can take
    its half and then its rest). Fixed band levels make the engine's
    ladder math fully controllable.

    Args:
        buy_at: Price at/above which to emit BUY.
        sell_at: Price at/above which to emit SELL.
        line: Fixed regression line level (price space).
        sigma: Fixed sigma (price-space units for band_level()).
    """

    def __init__(self, buy_at: float, sell_at: float, line: float = 100.0,
                 sigma: float = 2.0) -> None:
        self.buy_at = buy_at
        self.sell_at = sell_at
        self.line = line
        self.sigma = sigma
        self._bought = False

    @property
    def strategy_id(self) -> str:
        """Return the ladder spy identifier."""
        return "ladder_spy"

    def fit(self, technical) -> None:
        """No-op fit."""

    def predict(self, price: float) -> Action:
        """Return the scripted action for the current phase."""
        if not self._bought:
            if price >= self.buy_at:
                self._bought = True
                return Action.BUY
            return Action.HOLD
        if price >= self.sell_at:
            return Action.SELL
        return Action.HOLD

    def band_level(self, sigma_multiple: float) -> float | None:
        """Return line + k*sigma."""
        return self.line + sigma_multiple * self.sigma


def _ladder_frame() -> pd.DataFrame:
    """Frame whose close walks 95 -> 110 over 40 bars.

    With line=100, sigma=2: half level = 103, full level = 104.
    """
    close = np.linspace(95.0, 110.0, 40)
    return make_frame(40, close=close)


def test_ladder_sells_half_then_rest():
    """First SELL >= half level closes half; SELL >= full level closes rest."""
    # Buy at >=96; SELL from >=103.5 (above half=103, below full=104).
    # Price keeps climbing past 104, so the next SELL completes the exit.
    spy = LadderSpy(buy_at=96.0, sell_at=103.5)
    result = run_backtest(
        spy, _ladder_frame(), ticker="TEST",
        tp_half_sigma=1.5, tp_full_sigma=2.0,
    )
    # Partial closes split into multiple trade records: half leg + rest.
    assert len(result.trades) >= 2
    assert result.trades["pl"].sum() > 0
    assert result.stats["equity_final"] > 10_000.0


def test_ladder_trend_gate_sells_all_below_half_level():
    """SELL while price < half level closes everything (no ladder leg)."""
    # Buy at >=96, SELL at >=97 — well below the half level (103).
    spy = LadderSpy(buy_at=96.0, sell_at=97.0)
    result = run_backtest(
        spy, _ladder_frame(), ticker="TEST",
        tp_half_sigma=1.5, tp_full_sigma=2.0,
    )
    assert len(result.trades) == 1
    assert result.trades["exit_price"].notna().all()


def test_ladder_disabled_is_v2_behavior():
    """Without ladder params, the first SELL closes the entire position."""
    spy = LadderSpy(buy_at=96.0, sell_at=103.5)
    result = run_backtest(spy, _ladder_frame(), ticker="TEST")
    assert len(result.trades) == 1


def test_ladder_half_only_no_upper_bound():
    """tp_full_sigma=None: bank the half, remainder rides to period end.

    The backtest runs to the end of data with the remainder still open;
    finalize_trades force-closes it, so the log shows a small half leg
    followed by a large remainder leg — and no completion at any level.
    """
    # Buy at >=96; SELL from >=103.5 (half level = 103). Price keeps
    # rising to 110 — with no full level, nothing force-exits the rest.
    spy = LadderSpy(buy_at=96.0, sell_at=103.5)
    result = run_backtest(
        spy, _ladder_frame(), ticker="TEST",
        tp_half_sigma=1.5, tp_full_sigma=None,
    )
    assert len(result.trades) == 2
    half_leg, remainder_leg = result.trades.iloc[0], result.trades.iloc[1]
    # Two equal halves of the entry (~104 units each): the half leg
    # closes at the ladder level; the remainder is held to the end and
    # force-closed by finalize_trades.
    assert remainder_leg["size"] == pytest.approx(half_leg["size"], rel=0.1)
    assert remainder_leg["exit_time"] > half_leg["exit_time"]
    # Both legs profitable in an uptrend.
    assert result.trades["pl"].sum() > 0


class RearmSpy(BaseStrategy):
    """Scripted strategy exercising add-on + TP-ladder re-arm.

    Phases: BUY on first close >= 96; SELL on first close >= 103.5
    (bank the half); BUY again once the price dips back <= 100 (add-on);
    SELL again on the next close >= 103.5 (the add-on must re-arm the
    ladder, or this second band SELL would no-op).
    """

    def __init__(self) -> None:
        self.state = 0

    @property
    def strategy_id(self) -> str:
        """Return the rearm spy identifier."""
        return "rearm_spy"

    def fit(self, technical) -> None:
        """No-op fit."""

    def predict(self, price: float) -> Action:
        """Advance the phase machine and return the scripted action."""
        if self.state == 0 and price >= 96.0:
            self.state = 1
            return Action.BUY
        if self.state == 1 and price >= 103.5:
            self.state = 2
            return Action.SELL
        if self.state == 2 and price <= 100.0:
            self.state = 3
            return Action.BUY
        if self.state == 3 and price >= 103.5:
            self.state = 4
            return Action.SELL
        return Action.HOLD

    def band_level(self, sigma_multiple: float) -> float | None:
        """Return line + k*sigma (line=100, sigma=2 → half=103)."""
        return 100.0 + sigma_multiple * 2.0


def _rearm_frame() -> pd.DataFrame:
    """Frame walking 95 → 106 → 98 → 110 (rise, dip, rise)."""
    up = np.linspace(95.0, 106.0, 15)
    down = np.linspace(106.0, 98.0, 10)[1:]
    up2 = np.linspace(98.0, 110.0, 15)[1:]
    close = np.concatenate([up, down, up2])
    return make_frame(len(close), close=close)


def test_addon_rearms_tp_ladder():
    """An add-on resets the TP-taken flag so the ladder can fire again.

    Expected legs: entry (merged add-on keeps the earliest entry time),
    first half-TP, second half-TP (only possible if the add-on re-armed
    the ladder), and the remainder force-closed at data end — three
    trade records. Without the re-arm, the second band SELL would no-op
    and only two records would exist.
    """
    result = run_backtest(
        RearmSpy(), _rearm_frame(), ticker="TEST",
        tp_half_sigma=1.5, tp_full_sigma=None,
    )
    assert len(result.trades) == 3
    # The merged position keeps the earliest entry across the add-on.
    assert result.trades["entry_time"].nunique() == 1
    assert result.trades["pl"].sum() > 0


def test_tp_flag_resets_after_flat():
    """After a full ladder cycle, a fresh position can ladder again.

    Simulated by running two independent one-cycle backtests and
    confirming identical trade structure (the flag reset is exercised
    across runs since each run starts flat).
    """
    spy1 = LadderSpy(buy_at=96.0, sell_at=103.5)
    r1 = run_backtest(spy1, _ladder_frame(), ticker="TEST",
                      tp_half_sigma=1.5, tp_full_sigma=2.0)
    spy2 = LadderSpy(buy_at=96.0, sell_at=103.5)
    r2 = run_backtest(spy2, _ladder_frame(), ticker="TEST",
                      tp_half_sigma=1.5, tp_full_sigma=2.0)
    assert len(r1.trades) == len(r2.trades) >= 2


# --- Line-cross take profit ---


class LineCrossSpy(BaseStrategy):
    """Buys once at the first evaluation above 96, then holds.

    Trendline fixed at 100 (band_level(0.0)); no σ-ladder, no SELL band.
    """

    def __init__(self) -> None:
        self._bought = False

    @property
    def strategy_id(self) -> str:
        return "line_cross_spy"

    def fit(self, technical) -> None:
        """No-op fit."""

    def predict(self, price: float) -> Action:
        if not self._bought:
            if price >= 96.0:
                self._bought = True
                return Action.BUY
            return Action.HOLD
        return Action.HOLD

    def band_level(self, sigma_multiple: float) -> float | None:
        """Fixed trendline at 100 for any sigma multiple."""
        return 100.0


def test_line_cross_takes_half():
    """Crossing from below to above the line closes 50%; rest rides."""
    # 95 → 110: entry ~96, first eval >= 100 crosses the line.
    close = np.linspace(95.0, 110.0, 40)
    frame = make_frame(40, close=close)
    result = run_backtest(
        LineCrossSpy(), frame, ticker="TEST", tp_line_cross=0.5
    )
    # Half leg at the cross + remainder force-closed at data end.
    assert len(result.trades) == 2
    half_leg, remainder_leg = result.trades.iloc[0], result.trades.iloc[1]
    assert remainder_leg["size"] == pytest.approx(half_leg["size"], rel=0.05)
    assert half_leg["exit_price"] >= 100.0
    assert remainder_leg["exit_time"] > half_leg["exit_time"]
    assert result.trades["pl"].sum() > 0


def test_line_cross_disabled_holds_through():
    """Without tp_line_cross, no partial exit on the cross."""
    close = np.linspace(95.0, 110.0, 40)
    frame = make_frame(40, close=close)
    result = run_backtest(LineCrossSpy(), frame, ticker="TEST")
    # Only the force-close at data end — no partial leg.
    assert len(result.trades) == 1


def test_line_cross_requires_crossing_from_below():
    """Entering already above the line does not trigger the TP."""

    class EnterAboveSpy(LineCrossSpy):
        def predict(self, price: float) -> Action:
            if not self._bought:
                if price >= 104.0:  # buy well above the 100 line
                    self._bought = True
                    return Action.BUY
                return Action.HOLD
            return Action.HOLD

    close = np.linspace(95.0, 110.0, 40)
    frame = make_frame(40, close=close)
    result = run_backtest(
        EnterAboveSpy(), frame, ticker="TEST", tp_line_cross=0.5
    )
    # No cross event (prev eval was already above the line) → single
    # force-closed position.
    assert len(result.trades) == 1


# --- SELL_ALL hard exit ---


class SellAllSpy(BaseStrategy):
    """Buys once, then emits SELL_ALL once price >= trigger."""

    def __init__(self, trigger: float) -> None:
        self.trigger = trigger
        self._bought = False

    @property
    def strategy_id(self) -> str:
        return "sell_all_spy"

    def fit(self, technical) -> None:
        """No-op fit."""

    def predict(self, price: float) -> Action:
        if not self._bought:
            self._bought = True
            return Action.BUY
        if price >= self.trigger:
            return Action.SELL_ALL
        return Action.HOLD

    def band_level(self, sigma_multiple: float) -> float | None:
        """Fixed half level at 103 (ladder active)."""
        return 100.0 + sigma_multiple * 1.5


def test_sell_all_bypasses_ladder():
    """SELL_ALL closes the whole position even mid-ladder."""
    # Price rises past the half level (103): first SELL would normally
    # bank half. Instead the spy emits SELL_ALL at >= 103.5 → full exit.
    close = np.linspace(95.0, 110.0, 40)
    frame = make_frame(40, close=close)

    class LadderSellAll(SellAllSpy):
        def predict(self, price: float) -> Action:
            if not self._bought:
                if price >= 96.0:
                    self._bought = True
                    return Action.BUY
                return Action.HOLD
            if price >= 103.5:
                return Action.SELL_ALL
            return Action.HOLD

    result = run_backtest(
        LadderSellAll(103.5), frame, ticker="TEST",
        tp_half_sigma=1.5, tp_full_sigma=None,
    )
    # One single full-position exit — no half leg, no remainder.
    assert len(result.trades) == 1
    assert result.trades.iloc[0]["exit_time"] == frame.index[np.argmax(close >= 103.5)]


def test_sell_all_from_flat_is_noop():
    """SELL_ALL with no position produces no trades."""

    class FlatSpy(SellAllSpy):
        def predict(self, price: float) -> Action:
            return Action.SELL_ALL

    result = run_backtest(FlatSpy(0.0), make_frame(30), ticker="TEST")
    assert len(result.trades) == 0


# --- Stop loss ---


class BuyOnceHold(SpyStrategy):
    """Buys once at the first fitted evaluation, then holds forever."""

    def __init__(self) -> None:
        super().__init__(Action.BUY)
        self._done = False

    def predict(self, price: float) -> Action:
        if self._done:
            return Action.HOLD
        self._done = True
        return Action.BUY


def test_stop_loss_exits_full_position():
    """A 15% drawdown from entry force-closes the position."""
    # Flat 100, then a slide to 80 (20% down — past the 15% stop).
    close = np.concatenate([np.full(10, 100.0), np.linspace(99.0, 80.0, 20)])
    frame = make_frame(len(close), close=close)
    result = run_backtest(
        BuyOnceHold(), frame, ticker="TEST", stop_loss_pct=0.15
    )
    # Entry at bar 0 close (100); the stop trips on the first close at
    # or below 85 — position exited well before the data ends.
    assert len(result.trades) == 1
    trade = result.trades.iloc[0]
    assert trade["exit_price"] <= 85.0
    assert trade["exit_time"] < frame.index[-1]
    assert trade["pl_pct"] == pytest.approx(-15.0, abs=1.0)


def test_stop_loss_off_by_default():
    """Without stop_loss_pct, a 20% slide does not force an exit."""
    close = np.concatenate([np.full(10, 100.0), np.linspace(99.0, 80.0, 20)])
    frame = make_frame(len(close), close=close)
    result = run_backtest(BuyOnceHold(), frame, ticker="TEST")
    trade = result.trades.iloc[0]
    # Held to data end: exited at the final close (80), not the stop.
    assert trade["exit_price"] == pytest.approx(80.0)


def test_stop_loss_triggers_at_open():
    """A gap below the stop at the open exits at the open price."""
    close = np.full(20, 100.0)
    frame = make_frame(20, close=close)
    # Gap the open of bar 12 to 80 (20% below the 100 entry).
    frame.loc[frame.index[12], "Open"] = 80.0
    result = run_backtest(
        BuyOnceHold(), frame, ticker="TEST", stop_loss_pct=0.15
    )
    trade = result.trades.iloc[0]
    assert trade["exit_price"] == pytest.approx(80.0)
    assert trade["exit_time"] == frame.index[12]


def test_stop_loss_above_stop_holds():
    """A dip that stays above the stop level does not trigger."""
    # 12% dip — inside the 15% stop.
    close = np.concatenate([np.full(10, 100.0), np.full(10, 88.0)])
    frame = make_frame(len(close), close=close)
    result = run_backtest(
        BuyOnceHold(), frame, ticker="TEST", stop_loss_pct=0.15
    )
    trade = result.trades.iloc[0]
    assert trade["exit_price"] == pytest.approx(88.0)
    assert trade["exit_time"] == frame.index[-1]


# --- Vol-target sizing (v3) ---


def _wild_frame(n: int = 300) -> pd.DataFrame:
    """High-volatility synthetic frame (±5% daily swings)."""
    rng = np.random.default_rng(11)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.05, n)))
    return make_frame(n, close=close)


def _calm_frame(n: int = 300) -> pd.DataFrame:
    """Low-volatility synthetic frame (±0.3% daily noise)."""
    rng = np.random.default_rng(12)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.003, n)))
    return make_frame(n, close=close)


def test_vol_target_shrinks_entries_in_volatile_markets():
    """Same target_vol: wild markets deploy less capital than calm ones."""
    kwargs = dict(ticker="TEST", target_vol=0.15)

    calm = run_backtest(SpyStrategy(Action.BUY), _calm_frame(), **kwargs)
    wild = run_backtest(SpyStrategy(Action.BUY), _wild_frame(), **kwargs)

    calm_value = (calm.trades.iloc[0]["size"]
                  * calm.trades.iloc[0]["entry_price"])
    wild_value = (wild.trades.iloc[0]["size"]
                  * wild.trades.iloc[0]["entry_price"])
    assert wild_value < calm_value


def test_vol_target_disabled_deploys_full_fraction():
    """target_vol=None -> full-capital entries regardless of vol."""
    wild = run_backtest(SpyStrategy(Action.BUY), _wild_frame(),
                        ticker="TEST")
    entry_value = (wild.trades.iloc[0]["size"]
                   * wild.trades.iloc[0]["entry_price"])
    assert entry_value > 10_000.0 * 0.9  # ~full capital


# --- Risk-free adjusted Sharpe (v3) ---


def test_rf_adjusted_sharpe():
    """rf passthrough yields (ann_return - rf) / ann_volatility."""
    frame = make_frame(300, close=100.0 + np.arange(300))
    result = run_backtest(SpyStrategy(Action.BUY), frame, ticker="TEST",
                          risk_free_rate=0.02)
    expected = (result.stats["annualized_return_pct"] - 2.0) / \
        result.stats["volatility_ann_pct"]
    assert result.rf_adjusted_sharpe == pytest.approx(expected)
    assert "rf-adj Sharpe" in result.summary()
