"""Tests for the turtle breakout hybrid (src.strategy.turtle_rev).

Covers:

- Feature builder: output columns, warmup NaNs, breakout trigger logic,
  no-lookahead at each bar.
- Backtest runner: returns (trades_df, equity_series), trades are
  closed by TP/SL/expiry/band re-entry, equity is non-negative,
  deterministic across runs.
- Permutation hook: passing close_ov / adx_ov overrides work.
- Feature determinism: same input → same features.

(The burst / range mean-reversion sleeve was removed 2026-06-26 — it did
not survive realistic pricing.)
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.strategy.turtle_rev.backtest import run_osc_backtest
from src.strategy.turtle_rev.features import (
    BREAKOUT_N,
    BOUND_MULT,
    compute_adx,
    compute_oscillator_features,
)

CAPITAL = 100_000.0


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_close(n: int = 500, start: float = 100.0, drift: float = 0.0001,
                vol: float = 0.001, seed: int = 42) -> pd.Series:
    """Synthetic 5m close series: geometric random walk with drift."""
    rng = np.random.default_rng(seed)
    rets = drift + rng.normal(0.0, vol, n)
    closes = start * np.exp(np.cumsum(rets))
    idx = pd.date_range("2024-01-01", periods=n, freq="5min", tz="America/New_York")
    return pd.Series(closes, index=idx)


def _rising_adx(close: pd.Series, base: float = 45.0,
                step: float = 0.25) -> pd.Series:
    """Per-bar ADX series: constant within a session, +step per session.

    Passes the breakout gate (ADX >= 35 AND rising vs the prior session)
    from the second session on; the first session fails closed (no prior
    session exists) — oscillator warmup keeps trades out of it anyway.
    """
    sess = close.index.normalize()
    uniq = pd.Index(sess.unique())
    day_no = pd.Series(np.arange(len(uniq)), index=uniq)
    vals = base + step * day_no.reindex(sess).to_numpy()
    return pd.Series(vals, index=close.index)


def _make_ohlcv(n: int = 252, start: float = 100.0, drift: float = 0.0003,
                vol: float = 0.015, seed: int = 7) -> dict[str, pd.Series]:
    """Daily OHLC for ADX tests: trend + noise."""
    rng = np.random.default_rng(seed)
    rets = drift + rng.normal(0.0, vol, n)
    closes = start * np.exp(np.cumsum(rets))
    highs = closes * (1 + rng.uniform(0.001, 0.02, n))
    lows = closes * (1 - rng.uniform(0.001, 0.02, n))
    idx = pd.date_range("2023-01-01", periods=n, freq="1D")
    return {"high": pd.Series(highs, index=idx),
            "low": pd.Series(lows, index=idx),
            "close": pd.Series(closes, index=idx)}


# ---------------------------------------------------------------------------
# Feature tests
# ---------------------------------------------------------------------------


def test_compute_oscillator_features_columns():
    """All expected feature columns are present and aligned."""
    close = _make_close(n=300)
    feats = compute_oscillator_features(close)
    expected = {
        "s", "rest", "y", "v", "yo", "sigma_yo", "bound",
        "outside", "consec_outside", "breakout", "sig_v",
        "upper_20d", "lower_10d",
    }
    assert set(feats.columns) == expected, set(feats.columns) ^ expected
    assert len(feats) == len(close)
    assert feats.index.equals(close.index)


def test_compute_oscillator_features_warmup_nans():
    """Warmup bars produce NaN for not-yet-valid indicators."""
    close = _make_close(n=300)
    feats = compute_oscillator_features(close)
    # SMA 200 needs 200 bars → rest/y/v/yo/sigma_yo NaN at the start.
    assert feats["rest"].isna().any()
    assert feats["y"].isna().any()
    assert feats["v"].isna().any()
    # After warmup everything is finite.
    tail = feats.iloc[300:]
    for col in feats.columns:
        if col in ("outside", "consec_outside", "breakout"):
            continue  # boolean / int columns
        assert tail[col].notna().all(), f"{col} has NaN after warmup"


def test_compute_oscillator_features_breakout_logic():
    """Breakout requires >= BREAKOUT_N consecutive closes outside the bound."""
    close = _make_close(n=300)
    feats = compute_oscillator_features(close)
    outside = feats["outside"].to_numpy(bool)
    consec = feats["consec_outside"].to_numpy(int)
    bo = feats["breakout"].to_numpy(bool)

    # Recompute consecutive count independently.
    outside_s = pd.Series(outside)
    grp = (~outside_s).cumsum()
    expected_consec = outside_s.groupby(grp).cumsum().to_numpy()
    np.testing.assert_array_equal(consec, expected_consec)

    # Breakout = consec >= BREAKOUT_N.
    np.testing.assert_array_equal(bo, consec >= BREAKOUT_N)
    # No breakout before enough consecutive outsides.
    assert not bo[:BREAKOUT_N].any()


def test_compute_oscillator_features_deterministic():
    """Same input → same output (deterministic, no RNG)."""
    close = _make_close(n=300, seed=123)
    f1 = compute_oscillator_features(close)
    f2 = compute_oscillator_features(close)
    pd.testing.assert_frame_equal(f1, f2)


def test_compute_oscillator_features_insufficient_data():
    """Raises ValueError when too few closes for the windows."""
    close = _make_close(n=50)
    with pytest.raises(ValueError, match="need at least"):
        compute_oscillator_features(close)


def test_compute_adx_range_and_warmup():
    """ADX values are in [0, 100] and NaN during warmup."""
    data = _make_ohlcv(n=100)
    adx = compute_adx(data["high"], data["low"], data["close"])
    valid = adx.dropna()
    assert (valid >= 0).all() and (valid <= 100).all()
    assert adx.isna().any()  # warmup NaNs


def test_compute_adx_deterministic():
    data = _make_ohlcv(n=100)
    a1 = compute_adx(data["high"], data["low"], data["close"])
    a2 = compute_adx(data["high"], data["low"], data["close"])
    pd.testing.assert_series_equal(a1, a2)


# ---------------------------------------------------------------------------
# Backtest tests
# ---------------------------------------------------------------------------


def test_run_osc_backtest_returns_types():
    """run_osc_backtest returns (DataFrame, Series)."""
    close = _make_close(n=400, vol=0.003)
    trades_df, equity = run_osc_backtest(close)
    assert isinstance(trades_df, pd.DataFrame)
    assert isinstance(equity, pd.Series)
    assert len(equity) == len(close)


def test_run_osc_backtest_equity_non_negative():
    """Equity never goes below zero (cash can't be negative after exits)."""
    close = _make_close(n=400, vol=0.003)
    _, equity = run_osc_backtest(close)
    assert (equity >= 0).all()


def test_run_osc_backtest_deterministic():
    """Same input → same trades and equity."""
    close = _make_close(n=400, vol=0.003, seed=99)
    t1, e1 = run_osc_backtest(close)
    t2, e2 = run_osc_backtest(close)
    pd.testing.assert_frame_equal(t1, t2)
    pd.testing.assert_series_equal(e1, e2)


def test_run_osc_backtest_trade_columns():
    """Trade ledger has the expected columns."""
    close = _make_close(n=400, vol=0.003)
    trades_df, _ = run_osc_backtest(close)
    if len(trades_df):
        expected = {
            "mode", "instrument", "type", "strike", "contracts", "shares",
            "entry_premium", "entry_premium_mid", "spread_frac",
            "sigma_entry", "dte", "adx_entry", "dir",
            "entry_ts", "entry_i", "peak_mark", "exit_ts", "exit_value",
            "exit_mark", "pnl", "bars_held", "exit_reason",
        }
        assert set(trades_df.columns) == expected, set(trades_df.columns) ^ expected


def test_run_osc_backtest_modes_subset():
    """Only known modes appear (breakout, hedge, underlying_breakout, put_breakout)."""
    close = _make_close(n=400, vol=0.003)
    trades_df, _ = run_osc_backtest(close)
    if len(trades_df):
        valid_modes = {
            "breakout", "hedge",
            "underlying_breakout", "put_breakout",
        }
        assert set(trades_df["mode"].unique()).issubset(valid_modes)


def test_run_osc_backtest_close_ov_override():
    """passing close_ov substitutes the price path (permutation hook)."""
    close = _make_close(n=400, vol=0.008)
    adx_hi = _rising_adx(close)  # breakouts enabled (rising, >= 35)
    synthetic = close * np.exp(np.linspace(-0.05, 0.05, len(close)))
    synthetic.index = close.index
    t1, e1 = run_osc_backtest(close, adx_ov=adx_hi)
    t2, e2 = run_osc_backtest(close, adx_ov=adx_hi, close_ov=synthetic)
    # Different paths → different results (not identical).
    assert not e1.equals(e2) or not t1.equals(t2)


def test_run_osc_backtest_adx_ov_override():
    """passing adx_ov substitutes the ADX path (low ADX blocks breakouts)."""
    close = _make_close(n=400, vol=0.003)
    # Rising but below breakout_adx_min → the level gate blocks.
    adx_low = _rising_adx(close, base=20.0)
    t_lo, _ = run_osc_backtest(close, adx_ov=adx_low)
    n_bo_lo = int((t_lo["mode"] == "breakout").sum()) if len(t_lo) else 0
    assert n_bo_lo == 0, f"low ADX should suppress breakouts, got {n_bo_lo}"


def test_run_osc_backtest_no_trades_on_flat_path():
    """A perfectly flat close produces no trades (no vol → no signals)."""
    n = 400
    flat = pd.Series(100.0, index=pd.date_range("2024-01-01", periods=n, freq="5min"))
    trades_df, equity = run_osc_backtest(flat)
    assert len(trades_df) == 0
    assert (equity == CAPITAL).all()


def test_run_osc_backtest_insufficient_data():
    """Raises ValueError when too few bars for feature warmup."""
    close = _make_close(n=50)
    with pytest.raises(ValueError, match="need at least"):
        run_osc_backtest(close)


def test_run_osc_backtest_exits_have_valid_reasons():
    """Every closed trade has a recognized exit reason."""
    close = _make_close(n=400, vol=0.003)
    trades_df, _ = run_osc_backtest(close)
    if len(trades_df):
        valid_reasons = {"tp", "trail_sl", "hard_sl", "bo_failed", "expiry", "cap", "eod"}
        assert set(trades_df["exit_reason"].unique()).issubset(valid_reasons)


def test_run_osc_backtest_underlying_breakout_entry():
    """Upside oscillator breakout above 20d high buys underlying shares."""
    close = _make_close(n=400, vol=0.008, seed=42)
    trades_df, _ = run_osc_backtest(close)
    underlying = (
        trades_df[trades_df["mode"] == "underlying_breakout"]
        if len(trades_df) else trades_df
    )
    if len(underlying):
        assert (underlying["instrument"] == "stock").all()
        assert (underlying["dir"] == 1).all()
        assert (underlying["shares"] > 0).all()
        assert (underlying["dte"] == 0).all()


def test_run_osc_backtest_put_breakout_entry():
    """Downside oscillator breakout below 10d low buys a put option."""
    close = _make_close(n=400, vol=0.008, seed=42)
    trades_df, _ = run_osc_backtest(close)
    puts = (
        trades_df[trades_df["mode"] == "put_breakout"]
        if len(trades_df) else trades_df
    )
    if len(puts):
        assert (puts["instrument"] == "option").all()
        assert (puts["type"] == "put").all()
        assert (puts["dir"] == -1).all()
        assert (puts["contracts"] > 0).all()
        assert (puts["dte"] == 30).all()


def test_channel_levels_present():
    """Channel levels are computed and present after warmup."""
    # Need enough bars for 20 daily highs (~30 calendar days * 288 bars/day = 8640+).
    close = _make_close(n=10000)
    feats = compute_oscillator_features(close)
    assert "upper_20d" in feats.columns
    assert "lower_10d" in feats.columns
    # After warmup, channel levels should be finite.
    tail = feats.iloc[8000:]
    assert tail["upper_20d"].notna().any()
    assert tail["lower_10d"].notna().any()
    # Upper should generally be above lower.
    valid = tail["upper_20d"].notna() & tail["lower_10d"].notna()
    if valid.any():
        assert (tail.loc[valid, "upper_20d"] >= tail.loc[valid, "lower_10d"]).all()


def test_run_osc_backtest_breakout_options_have_dte():
    """Breakout-mode trades use BREAKOUT_DTE."""
    close = _make_close(n=400, vol=0.008)
    trades_df, _ = run_osc_backtest(close, adx_ov=_rising_adx(close))
    bo = (
        trades_df[trades_df["mode"] == "breakout"]
        if len(trades_df) else trades_df
    )
    if len(bo):
        assert (bo["dte"] == 30).all()


def test_run_osc_backtest_breakout_adx_gate():
    """All breakout sleeves require ADX >= BREAKOUT_ADX_MIN (default 35)
    AND |v| > 1.5 * sigma_v (strong displacement).

    Low ADX blocks on the level gate; high ADX without strong velocity
    blocks on the velocity gate; high ADX + strong velocity allows entries
    and every breakout trade carries adx_entry >= 35.
    """
    close = _make_close(n=400, vol=0.008)
    # Low ADX → level gate blocks.
    t_lo, _ = run_osc_backtest(
        close, adx_ov=_rising_adx(close, base=25.0)
    )
    bo_lo = t_lo[t_lo["mode"] == "breakout"] if len(t_lo) else t_lo
    assert len(bo_lo) == 0, f"low ADX should block, got {len(bo_lo)}"

    # High ADX >= 35 → allowed (velocity gate is data-dependent);
    # adx_entry reflects the gate.
    t_hi, _ = run_osc_backtest(
        close, adx_ov=_rising_adx(close)
    )
    bo_hi = t_hi[t_hi["mode"] == "breakout"] if len(t_hi) else t_hi
    if len(bo_hi):
        assert (bo_hi["adx_entry"] >= 35).all()


def test_run_osc_backtest_breakout_never_bo_failed():
    """Breakout options have no band-reentry exit — bo_failed never occurs."""
    for seed, vol in ((42, 0.008), (7, 0.008), (11, 0.006)):
        close = _make_close(n=500, vol=vol, seed=seed)
        trades_df, _ = run_osc_backtest(
            close, adx_ov=_rising_adx(close)
        )
        if not len(trades_df):
            continue
        bo = trades_df[trades_df["mode"] == "breakout"]
        if len(bo):
            reasons = set(bo["exit_reason"])
            assert "bo_failed" not in reasons, (
                f"seed={seed}: breakout exited via bo_failed: {reasons}"
            )


# ---------------------------------------------------------------------------
# Gamma-tuning knob pass-through (BOUND_MULT / OSC_SPAN)
# ---------------------------------------------------------------------------


def test_solve_delta_strike_matches_target_both_types():
    """Returned strike has |delta| ~= target for calls AND puts.

    Regression: the put bisection direction was once inverted, so every put
    solve ran to the spot*1.5 bound (deep-ITM, |delta|=1) and its premium
    blew past the budget -> contracts=0 -> downside entries silently skipped.
    """
    from src.sandbox.pricing.black_scholes import bs_delta
    from src.strategy.turtle_rev.backtest import solve_delta_strike

    for spot in (100.0, 342.13, 600.0):
        for sigma in (0.15, 0.214, 0.5):
            for tau in (2 / 365.25, 30 / 365.25):
                for target in (0.30, 0.40):
                    for typ in ("call", "put"):
                        K = solve_delta_strike(spot, target, tau, sigma, typ)
                        # The solver rounds to $1, so the exact delta target
                        # can't sit on the returned strike (at short tau the
                        # delta-vs-K curve is steep enough that $1 rounding
                        # alone shifts delta by >0.1). Correct invariant: the
                        # true solution lies within the rounding interval.
                        d_lo = abs(bs_delta(spot, K - 0.5, 0.04, sigma, tau, typ))
                        d_hi = abs(bs_delta(spot, K + 0.5, 0.04, sigma, tau, typ))
                        assert min(d_lo, d_hi) <= target <= max(d_lo, d_hi), (
                            f"{typ} spot={spot} sig={sigma} tau={tau:.3f} "
                            f"target={target}: K={K} deltas=[{d_lo:.4f},{d_hi:.4f}]"
                        )
                        # puts with |delta|<0.5 sit (within rounding) below
                        # spot; calls above
                        if typ == "put" and target < 0.5:
                            assert K < spot + 0.5, f"put K={K} >= spot={spot}"
                        if typ == "call" and target < 0.5:
                            assert K > spot - 0.5, f"call K={K} <= spot={spot}"


def test_bars_per_day_is_5m_bars_not_minutes():
    """Regression: vol annualization must use 78 5m-bars/day, not 390 minutes.

    Using 390 inflated synthetic sigma by sqrt(5) ≈ 2.24x (premiums ~2x too
    high, marks/TP/SL skewed) — diverged from the notebook-validated v4
    config the strategy was promoted with.
    """
    from src.strategy.turtle_rev import backtest

    assert backtest.BARS_PER_DAY == 78


def test_bound_mult_knob_monotonic():
    """Tighter bound (smaller BOUND_MULT) -> more outside-bound bars."""
    close = _make_close(n=400, vol=0.008)
    f_wide = compute_oscillator_features(close, bound_mult=BOUND_MULT)
    f_narrow = compute_oscillator_features(close, bound_mult=1.5)
    assert int(f_narrow["outside"].sum()) > int(f_wide["outside"].sum())
    # bound column scales linearly with the multiplier
    np.testing.assert_allclose(
        f_narrow["bound"].to_numpy(float),
        f_wide["bound"].to_numpy(float) * (1.5 / BOUND_MULT),
        equal_nan=True,
    )


def test_osc_span_knob_changes_oscillator():
    """Faster span (smaller OSC_SPAN) changes the displacement series."""
    close = _make_close(n=400, vol=0.008)
    f_default = compute_oscillator_features(close, ema_span=30)
    f_fast = compute_oscillator_features(close, ema_span=15)
    assert not f_default["y"].equals(f_fast["y"])
    assert not f_default["v"].equals(f_fast["v"])


def test_run_osc_backtest_accepts_gamma_knobs():
    """run_osc_backtest honors BOUND_MULT / OSC_SPAN (differs from default)."""
    close = _make_close(n=400, vol=0.008)
    adx_hi = _rising_adx(close)  # trend regime: breakouts on
    t_default, e_default = run_osc_backtest(close, adx_ov=adx_hi)
    t_tuned, e_tuned = run_osc_backtest(
        close, adx_ov=adx_hi, BOUND_MULT=1.5, OSC_SPAN=15
    )
    assert isinstance(t_tuned, pd.DataFrame)
    assert len(e_tuned) == len(close)
    assert not e_default.equals(e_tuned) or not t_default.equals(t_tuned)


def test_map_adx_to_index_alignment():
    """Daily ADX maps onto 5m bars by date; ffilled; no look-ahead."""
    from src.strategy.turtle_rev.__main__ import _map_adx_to_index

    close = _make_close(n=500)  # 5m bars, tz-aware ET index
    daily_idx = pd.date_range("2024-01-01", periods=3, freq="1D",
                              tz="America/New_York")
    adx_daily = pd.Series([25.0, 30.0, 35.0], index=daily_idx)
    mapped = _map_adx_to_index(adx_daily, close.index)

    assert len(mapped) == len(close)
    # 500 5m-bars span 2024-01-01..01-02 -> both daily values present
    assert mapped.notna().all()
    day1 = mapped[mapped.index.normalize() == daily_idx[0]]
    day2 = mapped[mapped.index.normalize() == daily_idx[1]]
    assert (day1 == 25.0).all()
    assert (day2 == 30.0).all()

    # bars before the first daily bar stay NaN (ffill can't look backward)
    late = pd.date_range("2024-01-03", periods=2, freq="1D",
                         tz="America/New_York")
    adx_late = pd.Series([20.0, 22.0], index=late)
    mapped2 = _map_adx_to_index(adx_late, close.index)
    assert mapped2.isna().all()  # entire 5m span precedes 2024-01-03


# ---------------------------------------------------------------------------
# Live-style pricing realism: VRP markup, spread, skew, trading-minute clock
# ---------------------------------------------------------------------------


def test_put_skew_sigma_helper():
    """put_skew_sigma marks up short-dated OTM puts only (capped)."""
    from src.strategy.turtle_rev.backtest import put_skew_sigma

    # slope off / long tau / ATM-ITM -> passthrough
    assert put_skew_sigma(0.20, 100.0, 95.0, 0.005, 0.0) == 0.20
    assert put_skew_sigma(0.20, 100.0, 95.0, 0.05, 0.5) == 0.20
    assert put_skew_sigma(0.20, 100.0, 105.0, 0.005, 0.5) == 0.20  # ITM put
    assert put_skew_sigma(0.20, 100.0, 100.0, 0.005, 0.5) == 0.20
    # OTM put (K < S), short tau -> markup = slope * ln(S/K)
    s = put_skew_sigma(0.20, 100.0, 95.0, 0.005, 0.5)
    assert s == pytest.approx(0.20 + 0.5 * math.log(100.0 / 95.0))
    # cap
    s_cap = put_skew_sigma(0.20, 100.0, 50.0, 0.005, 0.5, skew_max_add=0.10)
    assert s_cap == pytest.approx(0.30)


def test_trading_tau_helper():
    """trading_tau = remaining bars * 5 min / (252*390), clamped at 0."""
    from src.strategy.turtle_rev.backtest import (
        TRADING_MINUTES_PER_YEAR,
        trading_tau,
    )

    assert TRADING_MINUTES_PER_YEAR == 252 * 390
    # 2 trading days of 5m bars (156) -> 780 trading minutes
    assert trading_tau(156) == pytest.approx(780.0 / (252 * 390))
    assert trading_tau(0) == 0.0
    assert trading_tau(-5) == 0.0
    # trading clock is steeper than the calendar clock at equal wall time:
    # 2 calendar days = 0.00548 y vs 2 trading days = 0.00794 y
    assert trading_tau(156) > 2.0 / 365.25


def test_spread_frac_helper():
    """spread_frac picks the short/long bucket by DTE."""
    from src.strategy.turtle_rev.backtest import spread_frac

    assert spread_frac(2, 0.03, 0.09, 7) == 0.09
    assert spread_frac(7, 0.03, 0.09, 7) == 0.09
    assert spread_frac(30, 0.03, 0.09, 7) == 0.03


def test_run_osc_backtest_defaults_unchanged():
    """Default knobs reproduce the legacy flat-RV / $0-spread path."""
    close = _make_close(n=400, vol=0.008)
    t_def, e_def = run_osc_backtest(close)
    t_legacy, e_legacy = run_osc_backtest(
        close, VRP_MULT=1.0, VRP=0.0, SKEW_SLOPE=0.0,
        SPREAD_LONG=0.0, SPREAD_SHORT=0.0, TRADING_CLOCK_MAX_DTE=0,
    )
    pd.testing.assert_frame_equal(t_def, t_legacy)
    pd.testing.assert_series_equal(e_def, e_legacy)


def test_run_osc_backtest_vrp_mult_scales_pricing_vol():
    """VRP_MULT marks the pricing vol up: sigma_entry scales by m_VRP."""
    close = _make_close(n=400, vol=0.008)
    adx_hi = _rising_adx(close)  # trend regime: breakouts on
    t_base, _ = run_osc_backtest(close, adx_ov=adx_hi)
    t_vrp, _ = run_osc_backtest(close, adx_ov=adx_hi, VRP_MULT=1.25)
    opts_base = t_base[t_base["instrument"] == "option"] if len(t_base) else t_base
    opts_vrp = t_vrp[t_vrp["instrument"] == "option"] if len(t_vrp) else t_vrp
    assert len(opts_base) and len(opts_vrp)
    merged = opts_base.merge(opts_vrp, on="entry_i", suffixes=("_b", "_v"))
    assert len(merged)
    np.testing.assert_allclose(
        merged["sigma_entry_v"].to_numpy(float),
        merged["sigma_entry_b"].to_numpy(float) * 1.25,
        rtol=1e-9,
    )


def test_run_osc_backtest_spread_charges_half_spread():
    """Options buy at ask (entry = mid*(1+hs)) and sell at bid (exit =
    mark*(1-hs)); expiry settles at intrinsic with no spread."""
    close = _make_close(n=400, vol=0.008)
    adx_hi = _rising_adx(close)
    trades_df, _ = run_osc_backtest(
        close, adx_ov=adx_hi, BREAKOUT_DTE=2,
        SPREAD_LONG=0.03, SPREAD_SHORT=0.09, SPREAD_SHORT_DTE=7,
    )
    opts = trades_df[trades_df["instrument"] == "option"]
    assert len(opts)
    hs = np.where(
        opts["dte"].to_numpy(int) <= 7, 0.09, 0.03
    ) / 2.0
    np.testing.assert_allclose(
        opts["entry_premium"].to_numpy(float),
        opts["entry_premium_mid"].to_numpy(float) * (1.0 + hs),
        rtol=1e-9,
    )
    np.testing.assert_allclose(
        opts["spread_frac"].to_numpy(float), 2.0 * hs, rtol=1e-9
    )
    managed = opts[opts["exit_reason"] != "expiry"]
    if len(managed):
        hs_m = np.where(
            managed["dte"].to_numpy(int) <= 7, 0.09, 0.03
        ) / 2.0
        np.testing.assert_allclose(
            managed["exit_value"].to_numpy(float),
            managed["exit_mark"].to_numpy(float) * (1.0 - hs_m),
            rtol=1e-9,
        )


def test_run_osc_backtest_spread_lowers_equity():
    """With identical signals, spread realism drags the equity curve down
    versus the $0-spread baseline (first entries are signal-identical)."""
    close = _make_close(n=400, vol=0.008)
    adx_hi = _rising_adx(close)
    t_base, e_base = run_osc_backtest(close, adx_ov=adx_hi, BREAKOUT_DTE=2)
    t_spread, e_spread = run_osc_backtest(
        close, adx_ov=adx_hi, BREAKOUT_DTE=2,
        SPREAD_LONG=0.03, SPREAD_SHORT=0.09,
    )
    # first option entry per run is the same signal bar; the spread run
    # pays more for it (ask > mid) -> lower cash at every point after.
    assert len(t_base) and len(t_spread)
    assert e_spread.iloc[-1] < e_base.iloc[-1] or len(t_spread) < len(t_base)


def test_run_osc_backtest_skew_raises_otm_put_premium():
    """Short-DTE OTM put entries cost more with the skew markup on."""
    n = 500
    rng = np.random.default_rng(7)
    rets = -0.0006 + rng.normal(0.0, 0.004, n)
    closes = 100.0 * np.exp(np.cumsum(rets))
    idx = pd.date_range("2024-01-01", periods=n, freq="5min", tz="America/New_York")
    close = pd.Series(closes, index=idx)
    adx_hi = _rising_adx(close)
    # 2-DTE breakout puts on a downtrend: inside the skew window (<= ~7d).
    t_base, _ = run_osc_backtest(
        close, adx_ov=adx_hi, BREAKOUT_DTE=2
    )
    t_skew, _ = run_osc_backtest(
        close, adx_ov=adx_hi, BREAKOUT_DTE=2, SKEW_SLOPE=0.5
    )
    puts_b = t_base[(t_base["mode"] == "breakout") & (t_base["type"] == "put")]
    puts_s = t_skew[(t_skew["mode"] == "breakout") & (t_skew["type"] == "put")]
    assert len(puts_b) and len(puts_s)
    # first put entry is signal-identical (pricing-independent signals)
    first_b = puts_b.iloc[0]
    first_s = puts_s.iloc[0]
    assert first_s["entry_i"] == first_b["entry_i"]
    assert first_s["sigma_entry"] > first_b["sigma_entry"]  # skewed vol
    assert first_s["entry_premium_mid"] >= first_b["entry_premium_mid"]


def test_run_osc_backtest_trading_clock_changes_tau():
    """TRADING_CLOCK_MAX_DTE switches short-DTE entries to the
    trading-minute clock (different tau -> different premium)."""
    close = _make_close(n=400, vol=0.008)
    adx_hi = _rising_adx(close)
    t_base, _ = run_osc_backtest(close, adx_ov=adx_hi, BREAKOUT_DTE=2)
    t_clock, _ = run_osc_backtest(
        close, adx_ov=adx_hi, BREAKOUT_DTE=2, TRADING_CLOCK_MAX_DTE=2
    )
    bo_b = t_base[t_base["mode"] == "breakout"] if len(t_base) else t_base
    bo_c = t_clock[t_clock["mode"] == "breakout"] if len(t_clock) else t_clock
    assert len(bo_b) and len(bo_c)
    first_b = bo_b.iloc[0]
    first_c = bo_c.iloc[0]
    assert first_c["entry_i"] == first_b["entry_i"]  # same signal bar
    # synthetic index runs 24/7, so 2 calendar days = 576 bars -> the
    # trading clock sees a different tau than the calendar clock (0.0293y
    # vs 0.0055y) -> different premium at the same target delta (the
    # direction depends on the delta/tau combination — the invariant is
    # that the clock actually changes the pricing tau).
    assert first_c["entry_premium_mid"] != first_b["entry_premium_mid"]


def test_cli_passes_gamma_knobs(monkeypatch, capsys):
    """--bound-mult / --osc-span reach the backtest and echo in --json."""
    import json as _json

    from src.strategy.turtle_rev import __main__ as cli

    close = _make_close(n=500, vol=0.012, seed=42)
    monkeypatch.setattr(cli, "_fetch_5m", lambda ticker, days: close)
    monkeypatch.setattr(cli, "_fetch_daily_adx", lambda ticker, idx: None)

    rc = cli.main([
        "--ticker", "SPY", "--days", "60",
        "--bound-mult", "1.5", "--osc-span", "15", "--json",
    ])
    summary = _json.loads(capsys.readouterr().out)
    assert rc == 0
    assert summary["bound_mult"] == 1.5
    assert summary["osc_span"] == 15

    # default run on the same path -> different results (knobs bite end-to-end)
    rc2 = cli.main(["--ticker", "SPY", "--days", "60", "--json"])
    summary_default = _json.loads(capsys.readouterr().out)
    assert rc2 == 0
    assert summary_default["bound_mult"] == 3.0
    assert summary_default["osc_span"] == 30
    assert summary != summary_default


def test_run_osc_backtest_zero_dte_intraday_expiry():
    """BREAKOUT_DTE=0 enters intraday options that settle by the next session.

    0 DTE always uses the trading-minute clock (calendar tau would be 0 ->
    no entries at all); positions mark to expiry/intrinsic at the first bar
    of the next session, so bars_held stays within one session.
    """
    n = 500
    rng = np.random.default_rng(7)
    rets = -0.0006 + rng.normal(0.0, 0.004, n)
    closes = 100.0 * np.exp(np.cumsum(rets))
    idx = pd.date_range("2024-01-01", periods=n, freq="5min", tz="America/New_York")
    close = pd.Series(closes, index=idx)
    adx_hi = _rising_adx(close)
    trades_df, _ = run_osc_backtest(close, adx_ov=adx_hi, BREAKOUT_DTE=0)
    bos = trades_df[trades_df["mode"] == "breakout"] if len(trades_df) else trades_df
    assert len(bos), "0 DTE breakouts should still fill (trading-minute clock)"
    assert (bos["dte"] == 0).all()
    # synthetic index is 24/7 5m bars -> one session = 288 bars; a 0DTE
    # position can never survive past the next session's first bar.
    assert (bos["bars_held"] <= 288).all()
    valid_reasons = {"tp", "trail_sl", "hard_sl", "expiry", "eod"}
    assert set(bos["exit_reason"]).issubset(valid_reasons)
    # 0DTE gamma is extreme: on a moving path the mark usually trips a
    # managed exit before the session close, but nothing may survive past
    # the session boundary (covered by bars_held <= 288 above).


def test_cli_realistic_pricing_preset(monkeypatch, capsys):
    """--realistic-pricing wires the VRP/spread/skew/clock preset and echoes
    it in --json; explicit flags override the preset."""
    import json as _json

    from src.strategy.turtle_rev import __main__ as cli

    close = _make_close(n=500, vol=0.012, seed=42)
    monkeypatch.setattr(cli, "_fetch_5m", lambda ticker, days: close)
    monkeypatch.setattr(cli, "_fetch_daily_adx", lambda ticker, idx: None)

    rc = cli.main(["--ticker", "SPY", "--days", "60", "--realistic-pricing", "--json"])
    summary = _json.loads(capsys.readouterr().out)
    assert rc == 0
    assert summary["realistic_pricing"] is True
    assert summary["vrp_mult"] == 1.15
    assert summary["spread_long"] == 0.03
    assert summary["spread_short"] == 0.09
    assert summary["skew_slope"] == 0.5
    assert summary["trading_clock_max_dte"] == 2

    # explicit flag overrides the preset value
    rc2 = cli.main([
        "--ticker", "SPY", "--days", "60", "--realistic-pricing",
        "--vrp-mult", "1.25", "--json",
    ])
    summary2 = _json.loads(capsys.readouterr().out)
    assert rc2 == 0
    assert summary2["vrp_mult"] == 1.25
    assert summary2["spread_short"] == 0.09  # preset still applies
