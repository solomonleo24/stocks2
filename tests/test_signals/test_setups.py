"""Tests for src.signals.setups + direction-aware labels (unified setups plan).

Covers: SetupSpec validation, evaluate_setup criteria truth tables (recency
window semantics), select_setup_rows emission incl. same-day multi-class,
direction_map expansion/conflicts, rev_buy parity with legacy select_signal_rows,
t_exit early-exit-bar fix regression, and mirrored short barrier geometry.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.signals import feature_frame
from src.signals.labels import DEFAULT_HORIZON, build_labels, barrier_labels, select_signal_rows
from src.signals.setups import (
    DEFAULT_SETUPS,
    SetupSpec,
    direction_map,
    evaluate_setup,
    select_setup_rows,
)


def make_bars(closes, opens=None, highs=None, lows=None, start="2024-01-02") -> pd.DataFrame:
    """Deterministic OHLCV frame; defaults derive O/H/L conservatively around closes."""
    arr = np.asarray(closes, dtype=float)
    n = len(arr)
    o = np.roll(arr, 1).copy() if opens is None else np.asarray(opens, dtype=float).copy()
    o[0] = arr[0]
    hi = np.maximum(o, arr) * 1.005 if highs is None else np.asarray(highs, dtype=float).copy()
    lo = np.minimum(o, arr) * 0.995 if lows is None else np.asarray(lows, dtype=float).copy()
    idx = pd.bdate_range(start, periods=n)
    return pd.DataFrame({"Open": o, "High": hi, "Low": lo, "Close": arr,
                         "Volume": np.full(n, 1e7)}, index=idx)


# ---------------------------------------------------------------------------
# SetupSpec validation + signed threshold
# ---------------------------------------------------------------------------

def test_spec_validation_rejects_bad_fields():
    with pytest.raises(ValueError):
        SetupSpec(name="x", direction=0, threshold=1.0)          # dir must be ±1
    with pytest.raises(ValueError):
        SetupSpec(name="x", direction=1, side="sideways", threshold=1.0)
    with pytest.raises(ValueError):
        SetupSpec(name="x", direction=1, trigger_side="diagonal", threshold=1.0)
    with pytest.raises(ValueError):
        SetupSpec(name="x", direction=1, threshold=-0.5)         # magnitude only
    with pytest.raises(ValueError):
        SetupSpec(name="x", direction=1, threshold=1.0, lookback_days=0)


# Momentum legs per plan decision D1 (±0.5); reversion legs loosened from
# D1's ∓1.5 to ∓1.0 (reversion sigma threshold set to -1 sigma).
@pytest.mark.parametrize("name,d_expected,side,trigger,thr_sign,expected_thr", [
    ("mom_long", +1, "above", "up", +1, 0.5),
    ("mom_short", -1, "below", "down", -1, 0.5),
    ("rev_buy", +1, "below", "up", -1, 1.0),
    ("rev_short", -1, "above", "down", +1, 1.0),
], ids=["mom_long", "mom_short", "rev_buy", "rev_short"])
def test_default_specs_match_plan_table(name, d_expected, side, trigger, thr_sign, expected_thr):
    spec = DEFAULT_SETUPS[name]
    assert spec.direction == d_expected
    assert spec.side == side and spec.trigger_side == trigger
    assert np.sign(spec.signed_threshold) == thr_sign
    assert abs(abs(spec.threshold) - expected_thr) < 1e-12   # mom ±0.5 vs rev ∓1.0
    assert spec.lookback_days == 5                            # recency window kept for all classes


# ---------------------------------------------------------------------------
# evaluate_setup truth tables on hand-built z series (no price dependence for stretch)
# ---------------------------------------------------------------------------

def test_evaluate_stretch_recency_window_semantics():
    """A stretch that fired INSIDE the lookback still counts at later bars (D2).

    Rolling-min over N=5 covers bars [t-4..t]: a single dip bar t=10 keeps
    rev_buy's stretch leg TRUE through t=14, then expires.
    """
    dates = pd.bdate_range("2024-01-01", periods=30)
    df = make_bars([100.0] * len(dates))
    z = pd.Series(0.0, index=dates)
    z.iloc[10] = -2.0                                  # one deep dip bar only (< −1.0)
    feats = pd.DataFrame({"z_20": z}, index=dates)
    stretched, _ = evaluate_setup(df, feats, DEFAULT_SETUPS["rev_buy"])

    assert not stretched.iloc[:9].any()                # warmup: min_periods=N blocks early bars
    assert bool(stretched.iloc[10])                    # fires ON the dip bar itself...
    assert bool(stretched.iloc[11]) and bool(stretched.iloc[14])   # recency carries it inside window
    assert not bool(stretched.iloc[15])                # window [11..15] no longer sees bar 10 → expired


def test_evaluate_trigger_is_strict_and_priors_only():
    """Trigger compares close_t vs PRIOR day's high/low STRICTLY; first bar never."""
    dates = pd.bdate_range("2024-01-01", periods=8)
    # Trigger compares close_t vs High[t-1]: at t=2 that's High[1]=102 which EQUALS
    # Close[2]=102 exactly → strict > must NOT fire there (the boundary case).
    closes = [100., 101., 102. , 103., 102., 102., 102., 102.]
    opens = np.roll(closes, 1); opens[0] = closes[0]
    highs = np.array([100.5, 102., 102.5, 103.5, 103., 102.5, 102.5, 102.5])   # High[1]=102 == Close[2]
    lows = np.full(8, 99.0)                             # down-trigger impossible on this tape
    df = make_bars(list(closes), list(opens), list(highs), list(lows))
    z_flat = pd.Series(9.9, index=dates)                # stretched 'above' for every evaluable bar
    feats = pd.DataFrame({"z_20": z_flat}, index=dates)

    # z_flat=9.9 keeps stretch TRUE under these magnitudes so only triggers vary;
    # thresholds must stay positive (validation), hence large-but-valid values.
    _, up_trig = evaluate_setup(df, feats,
        SetupSpec(name="u", direction=+1, side="below", threshold=9.95, trigger_side="up"))   # signed -9.95 ⇒ never stretched below
    _, dn_trig = evaluate_setup(df, feats,
        SetupSpec(name="d", direction=-1, side="above", threshold=9.95, trigger_side="down"))

    assert not bool(up_trig.iloc[0])                    # no prior day → never triggers
    assert not bool(up_trig.iloc[2])                    # close == prior high: strict > fails (equality excluded)
    assert bool(up_trig.iloc[3])                        # 103 > 102.5 prior high ✓
    assert not bool(dn_trig.any())                      # nothing dipped below 99-floor lows


def test_missing_z_column_raises():
    dates = pd.bdate_range("2024-01-01", periods=5)
    df = make_bars([100.0]*len(dates))
    with pytest.raises(KeyError):
        evaluate_setup(df, None, DEFAULT_SETUPS["rev_buy"])            # no feature frame at all
    with pytest.raises(KeyError):
        evaluate_setup(df, pd.DataFrame({"nope": [1.0]*len(dates)}, index=dates), DEFAULT_SETUPS["rev_buy"])


# ---------------------------------------------------------------------------
# select_setup_rows: emission shape, parity with legacy selector, multi-class days
# ---------------------------------------------------------------------------

def oscillating_bars(n=800, seed=3, dip_depth=6.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    base = 100 - dip_depth * np.sin(np.arange(n) / 7.0)
    closes = base + rng.normal(0, 0.4, n)
    opens = np.roll(closes, 1); opens[0] = closes[0]
    highs = np.maximum(opens, closes) + 0.5
    lows = np.minimum(opens, closes) - 0.5
    idx = pd.bdate_range("2020-01-01", periods=n)
    return pd.DataFrame({"Open": opens, "High": highs, "Low": lows, "Close": closes,
                         "Volume": rng.integers(5e6, 2e7, n).astype(float)}, index=idx)


def test_select_setup_rows_columns_and_parity_with_legacy_dip_selector():
    df = oscillating_bars()
    sel = select_setup_rows(df)
    assert list(sel.columns) == ["signal_date", "setup_class", "direction"]

    legacy = set(select_signal_rows(df, z_threshold=DEFAULT_SETUPS["rev_buy"].signed_threshold))
    unified_revbuy = set(pd.DatetimeIndex(sel.loc[sel.setup_class == "rev_buy", "signal_date"]))
    assert unified_revbuy == legacy                                     # D2 parity guarantee (same tape ⇒ same rows)


def test_multi_class_same_day_emission_is_allowed():
    """Whipsaw around equilibrium CAN fire multiple classes on one date (D3): no
    cross-class suppression exists, so whenever criteria coincide all qualify."""
    df = oscillating_bars(n=1200, seed=11, dip_depth=8.0)
    sel = select_setup_rows(df)
    counts_per_day = sel.groupby("signal_date")["setup_class"].count()
    assert not (counts_per_day > 4).any()             # at most the four registered classes/day

    multi_days = counts_per_day[counts_per_day > 1]
    if len(multi_days):                               # structural check WHEN whipsaw produces them:
        example_ts = multi_days.index[0]
        rows = sel[sel.signal_date == example_ts]
        assert set(rows.columns) == {"signal_date", "setup_class", "direction"}
        assert rows.setup_class.nunique() == len(rows)     # unique class per row within a day


def test_direction_map_expands_and_flags_conflicts():
    idx = pd.bdate_range("2024-01-01", periods=6)
    single_ok = pd.DataFrame({"signal_date":[idx[1], idx[2], idx[5]],
                              "setup_class":["rev_buy","mom_long","rev_short"],
                              "direction":[+1,+1,-1]})          # same-day pairs agree? no — each day distinct here
    mapped = direction_map(single_ok, idx)
    assert float(mapped.iloc[1]) == 1.0 and float(mapped.iloc[2]) == 1.0 and float(mapped.iloc[5]) == -1.0
    unselected = mapped.index.isin([idx[1], idx[2], idx[5]])
    assert bool(mapped.loc[~unselected].isna().all()), "untouched bars must be NaN (not 0)"
    assert set(mapped.dropna().unique()) == {1.0, -1.0}

    conflicting = pd.DataFrame({"signal_date":[idx[2], idx[2]], "setup_class":["a","b"], "direction":[+1,-1]})
    with pytest.raises(ValueError, match="opposing"):
        direction_map(conflicting, idx)

    out_of_range = pd.DataFrame({"signal_date":[pd.Timestamp("2099-01-01")],
                                 "setup_class":["x"], "direction":[1]})
    with pytest.raises(KeyError):
        direction_map(out_of_range, idx)

    empty = select_setup_rows(flat_frame(n=80))                    # flat tape qualifies nothing
    all_nan = direction_map(empty, pd.bdate_range("2024-01-01", periods=80))
    assert all_nan.isna().all()


# ---------------------------------------------------------------------------
# Direction-aware barrier geometry: t_exit fix + mirrored shorts
# ---------------------------------------------------------------------------

def flat_frame(level=100.0, n=150) -> pd.DataFrame:
    return make_bars([level]*n, opens=[level]*n, highs=[level*1.001]*n, lows=[level*0.999]*n)


def _dip_event_frame(event_i, event_low) -> pd.DataFrame:
    """Flat tape whose ONE bar plunges to event_low (open/high/low around it)."""
    n = 150
    op = np.full(n, 100.); hi = np.full(n, 101.); lo = np.full(n, 99.)
    closes = np.full(n, 100.)
    op[event_i] = max(event_low, 97.)                  # open near the plunge floor... below target instead: see caller math
    closes[event_i] = event_low
    hi[event_i] = min(op[event_i], closes[event_i]) + 0.5
    lo[event_i] = event_low - 0.5
    # reopen gap semantics: next bar resumes from prior close implicitly via roll defaults only where unused here.
    return make_bars(list(closes), list(op), list(hi), list(lo))


def test_t_exit_reflects_early_barrier_fill_not_timeout():
    """REGRESSION: original bug wrote t_exit=idx[t+H] even when a barrier hit early."""
    event_bar = 62                                      # dip lands inside probe row 40's window [41..80]
    df = _dip_event_frame(event_bar, event_low=80.0)    # plunges through long stop (~90.5 @ σ=1%, H=40)
    lab_long = barrier_labels(df, sigma=pd.Series(0.01, index=df.index))   # directions=None ⇒ legacy longs
    row = lab_long.iloc[40]
    assert row["y_barrier"] == -1.0                     # stopped out on the plunge
    # Fill happens ON or just after the event bar — strictly BEFORE the timeout date:
    assert row["t_exit"] <= df.index[event_bar + 1]
    assert row["t_exit"] < df.index[40 + DEFAULT_HORIZON], \
        "t_exit still equals the timeout date despite an earlier barrier fill"


def test_short_geometry_mirrors_and_scores_trade_space_win():
    """A short entering before a deep dip fills its LOWER target → y_barrier=+1."""
    # Flat-100 tape with ONE engineered plunge; all levels computed from σ/H explicitly:
    sig_val = 0.01
    sqrt_h = np.sqrt(DEFAULT_HORIZON)
    i_probe = 30
    n = 150
    idx = pd.bdate_range("2024-01-02", periods=n)
    op = np.full(n, 100.); hi = np.full(n, 101.); lo = np.full(n, 99.)
    closes = np.full(n, 100.)
    base_frame = make_bars(list(closes), list(op), list(hi), list(lo))
    e_expected = float(base_frame["Open"].iloc[i_probe + 1])     # flat tape ⇒ 100 everywhere
    target_short = e_expected * (1 - 1.0 * sig_val * sqrt_h)     # profit BELOW entry for shorts
    op = np.full(n, 100.); hi = np.full(n, 101.); lo = np.full(n, 99.)
    closes = np.full(n, 100.)
    ev = i_probe + 5                                            # five bars into the trade window
    op[ev], closes[ev], hi[ev], lo[ev] = 100., target_short*0.99, 100.5, target_short*0.98
    deep_df = make_bars(list(closes), list(op), list(hi), list(lo))

    dirs = pd.Series(np.nan, index=deep_df.index, dtype=float)   # unselected bars: NaN (unlabelable)
    dirs.iloc[i_probe] = -1                                       # single short candidate row
    lab = barrier_labels(deep_df, sigma=pd.Series(sig_val, index=deep_df.index), directions=dirs)

    r = lab.iloc[i_probe]
    assert bool(np.isfinite(r["y_barrier"]))                     # only THIS row is directed/labelable
    assert r["entry_price"] == pytest.approx(100.0)
    assert r["upper"] > e_expected and r["lower"] < e_expected   # audit cols stay name-true either way
    upper_expected_stop = e_expected * (1 + 1.5 * sig_val * sqrt_h)
    lower_expected_target = e_expected * (1 - 1.0 * sig_val * sqrt_h)
    assert r["upper"] == pytest.approx(upper_expected_stop)      # short stop ABOVE entry now
    assert r["lower"] == pytest.approx(lower_expected_target)    # short target BELOW entry now
    assert r["y_barrier"] == 1.0                                  # dip into target = TRADE WIN for the short
    gross_trade = -(r["exit_price"]/e_expected - 1.0)             # sign-flipped raw P&L
    net_trade = gross_trade - 0.002
    assert r["y_ret"] == pytest.approx(net_trade)


def test_build_labels_directions_default_matches_legacy_byte_equal():
    df = oscillating_bars(seed=7)
    plain = build_labels(df)
    ones = pd.Series(np.ones(len(df)), index=df.index, dtype=float)
    via_dirs = build_labels(df, directions=ones)
    num_cols = ["y_barrier", "y_ret", "y_meta", "entry_price", "upper", "lower", "exit_price",
                "y_fixed", "y_vol_scaled"]
    np.testing.assert_allclose(plain[num_cols].to_numpy(dtype=float),
                               via_dirs[num_cols].to_numpy(dtype=float), equal_nan=True)
    assert (pd.DatetimeIndex(plain.t_exit.dropna()) == pd.DatetimeIndex(via_dirs.t_exit.dropna())).all()


def test_nan_direction_rows_are_unlabelable_and_zero_is_rejected():
    """NaN (what direction_map emits for unselected bars) → NaN labels; a literal
    0 is an invalid direction and raises instead of silently defaulting to long."""
    df = flat_frame(n=120)
    sig = pd.Series(0.02, index=df.index)
    nan_dirs = pd.Series(np.nan, index=df.index)
    lab = barrier_labels(df, sigma=sig, directions=nan_dirs)
    assert lab["y_barrier"].isna().all()

    zero_dirs = pd.Series(0., index=df.index)
    with pytest.raises(ValueError):
        barrier_labels(df, sigma=sig, directions=zero_dirs)


def test_illegal_direction_values_raise():
    """A non-±1 value (here 0.7) on any bar is rejected loudly."""
    df = flat_frame(n=80)
    vals = [1.] * len(df); vals[5] = 0.7
    bad = pd.Series(vals, index=df.index)          # float dtype so .iloc assignment works
    with pytest.raises(ValueError):
        barrier_labels(df, sigma=pd.Series(0.02, index=df.index), directions=bad)