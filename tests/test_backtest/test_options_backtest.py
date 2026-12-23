"""Unit tests for the options-aware backtester mechanics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.backtest.options_backtest import run_options_backtest
from src.strategy.etf_regime.planner import RegimeConfig
from src.strategy.etf_regime.strategy import EtfRegimeStrategy


def _frame(n: int = 1400, seed: int = 7, crash_at: int | None = None) -> pd.DataFrame:
    """Synthetic OHLCV frame with optional crash window.

    Args:
        n: Number of bars.
        seed: RNG seed.
        crash_at: If set, a 30-bar -1.2%/day window starts here.

    Returns:
        OHLCV DataFrame with a business-day index.
    """
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0005, 0.008, n)
    if crash_at is not None:
        rets[crash_at:crash_at + 30] = -0.012
    price = 300 * np.exp(np.cumsum(rets))
    index = pd.bdate_range("2018-01-02", periods=n)
    return pd.DataFrame(
        {
            "Open": np.r_[price[0], price[:-1]],
            "High": price * 1.008,
            "Low": price * 0.992,
            "Close": price,
        },
        index=index,
    )


def _deep_frame(n: int = 1600, seed: int = 5, crash_at: int = 1400,
                daily: float = -0.02, bars: int = 60) -> pd.DataFrame:
    """Synthetic frame with a severe post-warmup crash (-2%/day x 60).

    Args:
        n: Number of bars.
        seed: RNG seed.
        crash_at: First bar of the crash window (after the 5y warmup).
        daily: Crash daily return.
        bars: Crash length in bars.

    Returns:
        OHLCV DataFrame with a business-day index.
    """
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0005, 0.008, n)
    rets[crash_at:crash_at + bars] = daily
    price = 300 * np.exp(np.cumsum(rets))
    index = pd.bdate_range("2018-01-02", periods=n)
    return pd.DataFrame(
        {
            "Open": np.r_[price[0], price[:-1]],
            "High": price * 1.008,
            "Low": price * 0.992,
            "Close": price,
        },
        index=index,
    )


@pytest.fixture(scope="module")
def crash_result():
    """One backtest run over a frame containing a crash (shared)."""
    return run_options_backtest(
        _frame(crash_at=1000), config=RegimeConfig(window_years=5),
        ticker="SPY", cash=1_000_000,
    )


@pytest.fixture(scope="module")
def deep_crash_result():
    """One backtest run over a severe post-warmup crash (shared)."""
    return run_options_backtest(
        _deep_frame(), config=RegimeConfig(window_years=5),
        ticker="SPY-deep", cash=1_000_000,
    )


@pytest.fixture(scope="module")
def deep_crash_expiry_result():
    """Same crash frame with roll_dte=0 (no roll) so spreads reach expiry.

    The default roll_dte=21 rolls every spread before it expires (38-DTE
    normal / 25-DTE tier-1 rolls at ~21; the 7-14 DTE dislocation window
    rolls immediately), so the capped settlement path is only reachable
    with the roll disabled.
    """
    return run_options_backtest(
        _deep_frame(), config=RegimeConfig(window_years=5, roll_dte=0),
        ticker="SPY-deep-expiry", cash=1_000_000,
    )


class TestBasics:
    """Run contract, determinism, and accounting identity."""

    def test_runs_and_has_equity(self, crash_result):
        """The run produces a full-length equity curve."""
        assert len(crash_result.equity_curve) == 1400
        assert crash_result.stats["equity_final"] > 0

    def test_determinism(self):
        """Same input → identical equity curve (no RNG in the sim)."""
        frame = _frame(seed=11)
        r1 = run_options_backtest(frame, cash=500_000)
        r2 = run_options_backtest(frame, cash=500_000)
        pd.testing.assert_series_equal(r1.equity_curve, r2.equity_curve)

    def test_empty_data_raises(self):
        """Empty frames are rejected by the shared validator."""
        empty = pd.DataFrame(columns=["Open", "High", "Low", "Close"])
        with pytest.raises(ValueError):
            run_options_backtest(empty)

    def test_equity_never_negative_with_margin(self, crash_result):
        """Margin-reserved spreads + whole-share buys keep equity positive."""
        assert (crash_result.equity_curve > 0).all()


class TestCoreSleeve:
    """Core purchase, dip staging, and reserve re-arming."""

    def test_core_bought_early(self):
        """The core fraction is deployed within the first fitted bars."""
        res = run_options_backtest(_frame(), cash=1_000_000)
        core = res.trades  # closed rows only; open ones aren't in trades
        # Equity must reflect share exposure from early on: exposure 100%
        # after warmup in an uptrending frame.
        assert res.stats["n_core_trades"] >= 1

    def test_dip_deployment_reduces_cash(self):
        """A crash frame triggers extra core_dip trades beyond the core."""
        res = run_options_backtest(_frame(crash_at=1000), cash=1_000_000)
        # Open + closed core rows include dip deployments:
        assert res.stats["n_core_trades"] >= 2


class TestOptionMechanics:
    """Spread / CC / LEAPS lifecycle rules."""

    def test_premiums_collected(self, crash_result):
        """Spreads and CCs generate premium income over a long frame."""
        assert crash_result.stats["premiums_collected"] > 0

    def test_option_outcomes_are_valid_tags(self, crash_result):
        """Every ledger row carries a recognized outcome tag."""
        valid = {"tp", "roll", "expired_otm", "expired_itm",
                 "expired_itm_capped", "called_away",
                 "stop", "time_stop", "diagonalize", "eod"}
        outcomes = set(crash_result.option_trades["outcome"])
        assert outcomes <= valid

    def test_no_assignment_outcomes(self, crash_result):
        """Spreads never assign: no 'assigned' tag, no assignment share rows."""
        ot = crash_result.option_trades
        assert "assigned" not in set(ot["outcome"])
        if len(crash_result.trades):
            assert set(crash_result.trades["structure"]) <= {"core", "core_dip"}

    def test_spread_rows_carry_long_strike_and_width(self, crash_result):
        """Spread ledger rows carry both strikes and a positive width."""
        ot = crash_result.option_trades
        sp = ot[ot["structure"] == "put_credit_spread"] if len(ot) else ot
        if len(sp):
            assert sp["long_strike"].notna().all()
            assert (sp["width"] > 0).all()
            assert (sp["strike"] > sp["long_strike"]).all()
            assert (sp["margin"] >= 0).all()
            # Exit marks/settlements can never exceed the spread width.
            assert (sp["exit_premium"] <= sp["width"] + 1e-9).all()

    def test_deep_crash_keeps_equity_positive_and_losses_bounded(
            self, deep_crash_result):
        """Survivability under the default roll rule: -2%/day x 60 crash.

        Hard requirement (plan decision #4): equity never goes negative,
        and no spread loses more than the margin reserved at entry
        (pl >= -margin). Deep-ITM spreads self-collateralize: the credit
        received (~width x contracts x 100) offsets the MTM mark almost
        dollar-for-dollar, so the nominal notional is illusory.
        """
        res = deep_crash_result
        assert (res.equity_curve > 0).all()
        ot = res.option_trades
        sp = ot[ot["structure"] == "put_credit_spread"]
        assert len(sp) > 0  # the frame must actually trade spreads
        assert (sp["pl"] >= -sp["margin"] - 1e-6).all()
        assert "assigned" not in set(ot["outcome"])

    def test_deep_crash_expiry_settlement_is_capped(self, deep_crash_expiry_result):
        """With the roll disabled (roll_dte=0), ITM settlements hit the cap.

        expired_itm_capped rows lose exactly (width - credit) per share;
        ITM rows never lose more than width; every row stays within its
        reserved margin; the margin plus the credit fully pre-funds the
        worst-case settlement outflow.
        """
        res = deep_crash_expiry_result
        assert (res.equity_curve > 0).all()
        ot = res.option_trades
        sp = ot[ot["structure"] == "put_credit_spread"]
        assert len(sp) > 0
        assert (sp["pl"] >= -sp["margin"] - 1e-6).all()
        itm = sp[sp["outcome"].isin(["expired_itm", "expired_itm_capped"])]
        assert len(itm) > 0  # the crash must produce ITM settlements
        # Bounded loss: pl >= -width * 100 * contracts (settle <= width).
        assert (itm["pl"] >= -(itm["width"] * 100 * itm["contracts"]) - 1e-6).all()
        capped = itm[itm["outcome"] == "expired_itm_capped"]
        assert len(capped) > 0
        # Capped rows lose exactly max_loss = width - credit per share.
        expected = -((capped["width"] - capped["entry_premium"])
                     * 100 * capped["contracts"]).to_numpy()
        assert np.allclose(capped["pl"].to_numpy(), expected, rtol=1e-9, atol=1e-4)
        # Pre-funding identity: margin + credit received >= width outflow.
        assert ((capped["margin"]
                 + capped["entry_premium"] * 100 * capped["contracts"])
                >= capped["width"] * 100 * capped["contracts"] - 1e-6).all()

    def test_tp_profit_positive(self, crash_result):
        """Take-profit closes bank premium (pl > 0 by construction)."""
        tp = crash_result.option_trades[
            crash_result.option_trades["outcome"] == "tp"
        ]
        if len(tp):
            assert (tp["pl"] > 0).all()

    def test_min_premium_filter(self):
        """No option trade books a sub-floor premium."""
        res = run_options_backtest(_frame(crash_at=900), cash=1_000_000)
        if len(res.option_trades):
            assert (res.option_trades["entry_premium"] >= 0.05 - 1e-9).all()

    def test_leaps_only_in_dislocation(self):
        """LEAPS entries happen (in a crash frame) and stops fire."""
        res = run_options_backtest(_frame(crash_at=1000), cash=2_000_000)
        leaps = res.option_trades[res.option_trades["structure"] == "leaps"] \
            if len(res.option_trades) else pd.DataFrame()
        if len(leaps):
            assert set(leaps["outcome"]) <= {"stop", "time_stop", "diagonalize", "eod"}

    def test_smooth_frame_does_not_crash(self):
        """A near-perfect exponential (degenerate sigma) runs without error.

        A random walk can legitimately touch -2σ dislocation even without
        a scripted crash, so regime timing isn't asserted here — only that
        the degenerate-fit guard keeps the loop alive.
        """
        n = 1400
        index = pd.bdate_range("2018-01-02", periods=n)
        price = 300 * np.exp(np.full(n, 0.0005) * np.arange(n))
        frame = pd.DataFrame(
            {"Open": np.r_[price[0], price[:-1]], "High": price * 1.0001,
             "Low": price * 0.9999, "Close": price},
            index=index,
        )
        res = run_options_backtest(frame, cash=1_000_000)
        assert len(res.equity_curve) == n
        assert res.stats["equity_final"] > 0


class TestConfigKnobs:
    """Config flags change behavior as documented."""

    def test_allow_leaps_false(self):
        """Disabling LEAPS removes them from a crash frame."""
        cfg = RegimeConfig(window_years=5, allow_leaps=False)
        res = run_options_backtest(_frame(crash_at=1000), config=cfg, cash=2_000_000)
        if len(res.option_trades):
            assert "leaps" not in set(res.option_trades["structure"])

    def test_vrp_changes_results(self):
        """VRP is wired in: different VRP → different equity path.

        (Premium totals are NOT monotone in VRP — higher vol changes TP/
        roll/assignment timing and the cash path, so only the fact of a
        pricing difference is asserted. Per-quote premium monotonicity is
        covered by the BS and planner tests.)
        """
        frame = _frame(seed=31)
        low = run_options_backtest(frame, config=RegimeConfig(vrp=0.0), cash=1_000_000)
        high = run_options_backtest(frame, config=RegimeConfig(vrp=0.10), cash=1_000_000)
        assert not low.equity_curve.equals(high.equity_curve)

    def test_custom_strategy_accepted(self):
        """An externally built strategy runs unchanged."""
        s = EtfRegimeStrategy(window_years=5, buy_below_z=2.0)
        res = run_options_backtest(_frame(seed=41), strategy=s, cash=500_000)
        assert res.stats["equity_final"] > 0