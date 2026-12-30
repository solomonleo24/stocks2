"""Tests for src.signals.dataset — candidate-trade (X, y) assembly."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.signals.dataset import Dataset, build_dataset


def oscillating_bars(n=800, seed=3, dip_depth=6.0) -> pd.DataFrame:
    """Deterministic sawtooth-ish tape guaranteeing repeated deep dips + triggers."""
    rng = np.random.default_rng(seed)
    base = 100 - dip_depth * np.sin(np.arange(n) / 7.0)
    closes = base + rng.normal(0, 0.4, n)
    opens = np.roll(closes, 1); opens[0] = closes[0]
    highs = np.maximum(opens, closes) + 0.5
    lows = np.minimum(opens, closes) - 0.5
    idx = pd.bdate_range("2020-01-01", periods=n)
    return pd.DataFrame({"Open": opens, "High": highs, "Low": lows,
                         "Close": closes, "Volume": rng.integers(5e6, 2e7, n).astype(float)}, index=idx)


LABEL_COLS = ["y_barrier", "y_ret", "y_meta"]


def test_builds_aligned_clean_frames_from_frame():
    df = oscillating_bars()
    ds = build_dataset(ohlcv=df)
    assert isinstance(ds, Dataset) and len(ds) > 0
    # Index identity between X and y — the core matching guarantee.
    assert ds.X.index.equals(ds.y.index)
    # Cleaned: label columns carry no NaN on surviving rows.
    assert ds.y[LABEL_COLS].notna().all().all()
    # Audit/comparator plumbing lives on y only (never leaks into X).
    for col in ("t_exit", "entry_price", "upper", "lower", "exit_price"):
        assert col in ds.y.columns and col not in ds.X.columns


def test_signals_only_rows_and_warmup_excluded():
    df = oscillating_bars(n=400)
    ds = build_dataset(ohlcv=df, z_col="z_20", z_threshold=-1.5, z_lookback=5)
    # z_20 needs a 21-bar window + lookback; early bars can't be signals.
    assert len(ds) > 0
    assert ds.X.index.min() > df.index[60]


def test_overlap_suppression_respects_open_trades():
    """No two kept trades may overlap: each t_exit must precede later entries."""
    df = oscillating_bars(seed=8)
    ds_on = build_dataset(ohlcv=df, skip_overlapping_signals=True)
    if len(ds_on) < 2:
        pytest.skip("synthetic tape produced too few signals to exercise overlap")

    exits = pd.DatetimeIndex(ds_on.y["t_exit"])
    prev_exit = None
    for ts, ex in zip(pd.DatetimeIndex(ds_on.X.index), exits):
        if prev_exit is not None and ts <= prev_exit:
            raise AssertionError(f"overlapping trade kept at {ts.date()} (prev exit {prev_exit.date()})")
        prev_exit = ex

    # With suppression off the same tape yields >= as many rows.
    ds_off = build_dataset(ohlcv=df, skip_overlapping_signals=False)
    assert len(ds_off) >= len(ds_on)


def test_exactly_one_input_source_required():
    with pytest.raises(ValueError):
        build_dataset()                                    # neither
    with pytest.raises(ValueError):
        build_dataset(ticker="SPY", ohlcv=oscillating_bars(n=300))   # both


def test_no_surviving_signals_raises_with_context():
    n = 200                                                # flat tape => z never dips
    idx = pd.bdate_range("2024-01-01", periods=n)
    flat = pd.DataFrame({"Open": [100.0]*n, "High": [100.5]*n, "Low": [99.5]*n,
                         "Close": [100.0]*n, "Volume": [1e7]*n}, index=idx)
    with pytest.raises(ValueError, match="no candidate signal"):
        build_dataset(ohlcv=flat)


def test_barrier_units_flow_through_to_labels():
    """profit/stop units and horizon must scale U/L widths consistently."""
    df = oscillating_bars(seed=11)
    ds = build_dataset(ohlcv=df, horizon=10, profit_units=0.5, stop_units=0.5)
    upper_w = ds.y["upper"] - ds.y["entry_price"]
    lower_w = ds.y["entry_price"] - ds.y["lower"]
    ratio = (upper_w / lower_w).dropna()                   # symmetric units -> width 1:1
    assert len(ratio) > 0
    assert ((ratio - 1.0).abs() < 1e-9).all()

    tight = (ds.y["y_barrier"] != 0).mean()                # small barriers hit more often...
    loose = build_dataset(ohlcv=df, horizon=10, profit_units=3.0, stop_units=3.0)
    loose_hits = (loose.y["y_barrier"] != 0).mean()
    assert tight >= loose_hits * 0.8                       # direction check, sample-tolerant


def test_market_close_enables_cross_sectional_columns():
    df = oscillating_bars(seed=2, n=700)
    rng = np.random.default_rng(99)
    mkt = pd.Series(np.cumsum(rng.normal(0.4, 5.0, len(df))) + 4000, index=df.index)
    ds = build_dataset(ohlcv=df, market_close=mkt)
    cs_cols = ["corr_market_60", "beta_252", "resid_ret_5"]
    assert all(c in ds.X.columns for c in cs_cols)
    frac_nan = ds.X[cs_cols].isna().mean().max()           # live data, not placeholders
    assert frac_nan < 0.5


def test_no_zero_variance_feature_survives():
    """Degenerate columns are dropped; every X column varies across rows."""
    df = oscillating_bars(seed=5)
    ds = build_dataset(ohlcv=df)
    zero_var = [c for c in ds.X.columns if bool((ds.X[c].std(skipna=True) == 0).any())]
    assert not zero_var, f"zero-variance columns survived cleaning: {zero_var}"


def test_counts_and_identity_reported():
    df = oscillating_bars(n=900)
    ds = build_dataset(ohlcv=df, z_threshold=-1.2)
    assert ds.n_signals_before_cleaning >= len(ds)         # cleaning only removes rows
    assert ds.ticker == "custom"                           # built from a raw frame

# ---------------------------------------------------------------------------
# Raw lookback windows + strict NaN removal
# ---------------------------------------------------------------------------

def test_raw_window_shape_content_and_alignment():
    df = oscillating_bars(n=600)
    ds = build_dataset(ohlcv=df, lookback_bars=40)
    assert ds.lookback_bars == 40
    w = ds.raw_windows
    assert w.shape == (len(ds), 40, 5)                       # rows x bars x OHLCV channels
    assert np.isfinite(w).all()                               # complete windows only

    i = len(ds) - 1
    signal_ts = ds.X.index[i]
    pos = df.index.get_loc(signal_ts)
    expected_block = df[["Open", "High", "Low", "Close", "Volume"]].iloc[pos - 39:pos + 1].to_numpy(dtype=float)
    np.testing.assert_allclose(w[i], expected_block)          # window ends WITH signal day

    frame = ds.window_frame(i)
    assert list(frame.columns) == ["Open", "High", "Low", "Close", "Volume"]
    assert frame.index[-1] == signal_ts                        # labeled with real trading days


def test_nan_rows_dropped_consistently_across_x_y_and_window():
    """A row removed for NaN/incomplete-window vanishes from ALL three artifacts."""
    df = oscillating_bars(n=600)
    strict = build_dataset(ohlcv=df, lookback_bars=40)
    assert not strict.X.isna().any(axis=None), "NaN survived in X"
    numeric = strict.y.select_dtypes("number")
    assert not numeric.isna().any(axis=None), "NaN survived in y numerics"
    assert strict.raw_windows.shape[0] == len(strict)          # windows track rows exactly

    # With a tiny lookback requirement nothing extra should drop vs. large-ish;
    # but forcing an impossible lookback must either drop early signals or raise.
    huge = build_dataset(ohlcv=df, lookback_bars=len(df) - 5) if len(df) > 20 else None
    if huge is not None:
        # Only signals deep enough in history survive (pos+1 >= L).
        deep = [df.index.get_loc(ts) + 1 >= huge.lookback_bars for ts in huge.X.index]
        assert all(deep)


def test_early_signals_without_full_window_are_excluded():
    """Signal days near the series start cannot form complete raw windows."""
    df = oscillating_bars(n=600)
    short = build_dataset(ohlcv=df, lookback_bars=300)
    if len(short):
        first_pos = min(df.index.get_loc(ts) for ts in short.X.index)
        assert first_pos + 1 >= 300


# ---------------------------------------------------------------------------
# Unified setups mode (unified_setup_labels_plan.md)
# ---------------------------------------------------------------------------

def test_unified_setups_mode_columns_and_directions():
    from src.signals.setups import DEFAULT_SETUPS

    df = oscillating_bars(n=900, seed=4)
    ds = build_dataset(ohlcv=df, setups=list(DEFAULT_SETUPS.values()))
    assert len(ds) > 0
    # Provenance lives on y only; X stays feature-pure.
    for col in ("setup_classes", "direction"):
        assert col in ds.y.columns and col not in ds.X.columns
    # Every kept row was actually selected by SOME class and carries a ±1 direction.
    all_classes = set()
    for joined in ds.y["setup_classes"]:
        all_classes.update(joined.split("|"))
    assert all_classes <= set(DEFAULT_SETUPS)
    assert ds.y["direction"].isin([-1.0, 1.0]).all()
    # No-NaN guarantee still holds across the extended numeric frame.
    numeric = ds.y.select_dtypes("number")
    assert not numeric.isna().any(axis=None)


def test_legacy_path_byte_equal_with_explicit_rev_buy_only():
    """setups=[rev_buy] must reproduce the legacy dip dataset exactly (D2 parity)."""
    from src.signals.labels import select_signal_rows
    from src.signals.setups import DEFAULT_SETUPS

    df = oscillating_bars(n=700, seed=6)
    thr = DEFAULT_SETUPS["rev_buy"].signed_threshold          # keep parity with whatever the registry holds
    legacy = build_dataset(ohlcv=df, z_col="z_20", z_threshold=thr, z_lookback=5)
    unified = build_dataset(ohlcv=df, setups=[DEFAULT_SETUPS["rev_buy"]])

    num_cols = ["y_barrier", "y_ret", "y_meta", "entry_price", "upper", "lower", "exit_price"]
    np.testing.assert_allclose(legacy.X.to_numpy(float), unified.X.to_numpy(float))
    np.testing.assert_allclose(legacy.y[num_cols].to_numpy(float), unified.y[num_cols].to_numpy(float), equal_nan=True)
    pd.testing.assert_index_equal(pd.DatetimeIndex(legacy.y.t_exit.dropna()),
                                  pd.DatetimeIndex(unified.y.t_exit.dropna()))
    # Legacy mode never carries provenance columns; unified mode always does.
    assert "setup_classes" not in legacy.y.columns
    assert (unified.y["direction"] == 1.0).all()          # rev_buy is long-only


def test_unified_mode_short_rows_mirror_geometry():
    """A short candidate's y frame shows target-below/stop-above audit levels."""
    import pandas as pd
    from src.signals.setups import SetupSpec

    df = oscillating_bars(n=800, seed=9, dip_depth=7.0)
    short_spec = SetupSpec(name="fake_rev_short", direction=-1, threshold=1.5, side="above", trigger_side="down")
    ds = build_dataset(ohlcv=df, setups=[short_spec])
    if len(ds):
        row = ds.y.iloc[0]
        e = float(row.entry_price); up = float(row.upper); lo = float(row.lower)
        assert lo < e < up                                   # name-true regardless of direction
        # Short trade space: profit BELOW entry means lower level IS the target side.
        gross_if_stop = -(row.exit_price / e - 1.0)
        expected_net = gross_if_stop - 0.002
        assert abs(float(row.y_ret) - expected_net) < 1e-9   # y_ret signed by d consistently
