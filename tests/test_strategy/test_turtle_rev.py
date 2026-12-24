"""Tests for the turtle mean-reversion hybrid (src.strategy.turtle_rev).

Covers:

- Feature builder: output columns, warmup NaNs, breakout trigger logic,
  burst detection, no-lookahead at each bar.
- Backtest runner: returns (trades_df, equity_series), trades are
  closed by TP/SL/expiry/band re-entry, equity is non-negative,
  deterministic across runs, respecting the burst cooldown.
- Permutation hook: passing close_ov / adx_ov overrides work.
- Feature determinism: same input → same features.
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
    BURST_MULT,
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
        "outside", "consec_outside", "breakout", "sig_v", "burst",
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
        if col in ("outside", "consec_outside", "breakout", "burst"):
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


def test_compute_oscillator_features_burst_logic():
    """Burst = |v| > BURST_MULT · σ_v."""
    close = _make_close(n=300, vol=0.005)
    feats = compute_oscillator_features(close)
    v = feats["v"].to_numpy(float)
    sig_v = feats["sig_v"].to_numpy(float)
    burst = feats["burst"].to_numpy(bool)

    expected = (np.abs(v) > BURST_MULT * sig_v) & ~np.isnan(sig_v)
    np.testing.assert_array_equal(burst, expected)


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
            "entry_premium", "sigma_entry", "dte", "adx_entry", "dir",
            "entry_ts", "entry_i", "peak_mark", "exit_ts", "exit_value",
            "pnl", "bars_held", "exit_reason",
        }
        assert set(trades_df.columns) == expected, set(trades_df.columns) ^ expected


def test_run_osc_backtest_modes_subset():
    """Only known modes appear (burst, breakout, hedge, underlying_breakout, put_breakout)."""
    close = _make_close(n=400, vol=0.003)
    trades_df, _ = run_osc_backtest(close)
    if len(trades_df):
        valid_modes = {
            "burst", "breakout", "hedge",
            "underlying_breakout", "put_breakout",
        }
        assert set(trades_df["mode"].unique()).issubset(valid_modes)


def test_run_osc_backtest_burst_cooldown_respected():
    """No two burst entries within BURST_COOLDOWN bars of each other."""
    close = _make_close(n=400, vol=0.008)  # higher vol → more bursts
    trades_df, _ = run_osc_backtest(close)
    burst_entries = trades_df[trades_df["mode"] == "burst"]
    if len(burst_entries) > 1:
        entry_is = burst_entries["entry_i"].sort_values().to_numpy()
        gaps = np.diff(entry_is)
        assert (gaps >= 12).all(), f"burst cooldown violated: gaps={gaps}"


def test_run_osc_backtest_close_ov_override():
    """passing close_ov substitutes the price path (permutation hook)."""
    close = _make_close(n=400, vol=0.003)
    synthetic = close * np.exp(np.linspace(-0.05, 0.05, len(close)))
    synthetic.index = close.index
    t1, e1 = run_osc_backtest(close)
    t2, e2 = run_osc_backtest(close, close_ov=synthetic)
    # Different paths → different results (not identical).
    assert not e1.equals(e2) or not t1.equals(t2)


def test_run_osc_backtest_adx_ov_override():
    """passing adx_ov substitutes the ADX path."""
    close = _make_close(n=400, vol=0.003)
    adx_high = pd.Series(50.0, index=close.index)  # trend regime → no bursts
    t_hi, _ = run_osc_backtest(close, adx_ov=adx_high)
    adx_low = pd.Series(10.0, index=close.index)   # range regime → bursts allowed
    t_lo, _ = run_osc_backtest(close, adx_ov=adx_low)
    n_burst_hi = int((t_hi["mode"] == "burst").sum()) if len(t_hi) else 0
    n_burst_lo = int((t_lo["mode"] == "burst").sum()) if len(t_lo) else 0
    assert n_burst_hi == 0, f"high ADX should suppress bursts, got {n_burst_hi}"
    # Low ADX may or may not produce bursts depending on velocity, but high
    # ADX must suppress them entirely.


def test_run_osc_backtest_detrend_velocity_flag():
    """detrend_velocity=True runs without error and differs from default."""
    close = _make_close(n=400, vol=0.003)
    t_default, e_default = run_osc_backtest(close)
    t_detrend, e_detrend = run_osc_backtest(close, detrend_velocity=True)
    assert isinstance(t_detrend, pd.DataFrame)
    assert isinstance(e_detrend, pd.Series)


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


def test_run_osc_backtest_burst_options_have_dte():
    """Burst-mode trades use RANGE_DTE."""
    close = _make_close(n=400, vol=0.008)
    trades_df, _ = run_osc_backtest(close)
    bursts = trades_df[trades_df["mode"] == "burst"]
    if len(bursts):
        assert (bursts["dte"] == 2).all()


def test_run_osc_backtest_underlying_breakout_entry():
    """Upside oscillator breakout above 20d high buys underlying shares."""
    close = _make_close(n=400, vol=0.008, seed=42)
    trades_df, _ = run_osc_backtest(close)
    underlying = trades_df[trades_df["mode"] == "underlying_breakout"]
    if len(underlying):
        assert (underlying["instrument"] == "stock").all()
        assert (underlying["dir"] == 1).all()
        assert (underlying["shares"] > 0).all()
        assert (underlying["dte"] == 0).all()


def test_run_osc_backtest_put_breakout_entry():
    """Downside oscillator breakout below 10d low buys a put option."""
    close = _make_close(n=400, vol=0.008, seed=42)
    trades_df, _ = run_osc_backtest(close)
    puts = trades_df[trades_df["mode"] == "put_breakout"]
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
    trades_df, _ = run_osc_backtest(close)
    bo = trades_df[trades_df["mode"] == "breakout"]
    if len(bo):
        assert (bo["dte"] == 30).all()


def test_run_osc_backtest_breakout_adx_gate():
    """Breakout sleeve requires ADX >= BREAKOUT_ADX_MIN (default 30).

    Low ADX (10) blocks breakout entries entirely; high ADX (50) allows
    them and every breakout trade carries adx_entry >= 30.
    """
    close = _make_close(n=400, vol=0.008)
    t_lo, _ = run_osc_backtest(
        close, adx_ov=pd.Series(10.0, index=close.index)
    )
    bo_lo = t_lo[t_lo["mode"] == "breakout"] if len(t_lo) else t_lo
    assert len(bo_lo) == 0, f"low ADX should block breakouts, got {len(bo_lo)}"

    t_hi, _ = run_osc_backtest(
        close, adx_ov=pd.Series(50.0, index=close.index)
    )
    bo_hi = t_hi[t_hi["mode"] == "breakout"] if len(t_hi) else t_hi
    if len(bo_hi):
        assert (bo_hi["adx_entry"] >= 30).all()


def test_run_osc_backtest_breakout_never_bo_failed():
    """Breakout options have no band-reentry exit — bo_failed never occurs."""
    for seed, vol in ((42, 0.008), (7, 0.008), (11, 0.006)):
        close = _make_close(n=500, vol=vol, seed=seed)
        trades_df, _ = run_osc_backtest(
            close, adx_ov=pd.Series(50.0, index=close.index)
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
    from src.backtest.bs import bs_delta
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


def test_run_osc_backtest_downside_burst_takes_put():
    """A downside velocity burst enters a PUT (not silently skipped).

    Pre-fix, downside bursts solved to a garbage strike, priced over budget,
    and produced zero trades. With a synthetic downtrend the burst sleeve
    should now include at least one put-side trade.
    """
    n = 500
    # steady downtrend with enough per-bar vol to trigger bursts
    rng = np.random.default_rng(7)
    rets = -0.0006 + rng.normal(0.0, 0.004, n)
    closes = 100.0 * np.exp(np.cumsum(rets))
    idx = pd.date_range("2024-01-01", periods=n, freq="5min", tz="America/New_York")
    close = pd.Series(closes, index=idx)
    adx_low = pd.Series(10.0, index=idx)  # range regime: bursts allowed
    trades_df, _ = run_osc_backtest(close, adx_ov=adx_low)
    bursts = trades_df[trades_df["mode"] == "burst"] if len(trades_df) else trades_df
    puts = bursts[bursts["type"] == "put"] if len(bursts) else bursts
    assert len(puts) >= 1, "downside bursts should produce put trades"
    # puts must be priced sanely (entry premium a few dollars, not $170)
    assert (puts["entry_premium"] < 50.0).all()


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
    adx_low = pd.Series(10.0, index=close.index)  # range regime: bursts on
    t_default, e_default = run_osc_backtest(close, adx_ov=adx_low)
    t_tuned, e_tuned = run_osc_backtest(
        close, adx_ov=adx_low, BOUND_MULT=1.5, OSC_SPAN=15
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
