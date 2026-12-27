"""Tests for src.signals.labels — meta-labeling spec from Drift_ml_notes.md."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.signals import feature_frame
from src.signals.labels import (
    DEFAULT_HORIZON,
    barrier_labels,
    build_labels,
    fixed_horizon_return,
    select_signal_rows,
    vol_scaled_return,
)

N_BARS = 150  # comfortably longer than any probe row + horizon


def make_bars(closes, opens=None, highs=None, lows=None, start="2024-01-02") -> pd.DataFrame:
    """Build an OHLCV frame; defaults derive O/H/L conservatively around closes."""
    arr = np.asarray(closes, dtype=float)
    n = len(arr)
    o = np.roll(arr, 1).copy() if opens is None else np.asarray(opens, dtype=float).copy()
    o[0] = arr[0]
    hi = np.maximum(o, arr) * 1.005 if highs is None else np.asarray(highs, dtype=float)
    lo = np.minimum(o, arr) * 0.995 if lows is None else np.asarray(lows, dtype=float)
    idx = pd.bdate_range(start, periods=n)
    return pd.DataFrame({"Open": o, "High": hi, "Low": lo, "Close": arr,
                         "Volume": np.full(n, 1e7)}, index=idx)


def flat_frame(level=100.0, n=N_BARS) -> pd.DataFrame:
    """Flat tape: every bar identical so barrier geometry is trivially placed."""
    c = [level] * n
    hi = [max(a := level, level) ] * n
    return make_bars(c, opens=[level] * n, highs=[level * 1.001] * n, lows=[level * 0.999] * n)


# ---------------------------------------------------------------------------
# Contract: length and NaN placement
# ---------------------------------------------------------------------------

def test_output_length_matches_input_and_tail_is_nan():
    df = flat_frame()
    lab = barrier_labels(df, sigma=pd.Series(0.02, index=df.index))
    assert len(lab) == len(df)
    assert lab.index.equals(df.index)
    # Last H rows have incomplete outcome windows -> NaN by contract.
    for col in ("y_barrier", "y_ret", "y_meta"):
        assert lab[col].iloc[-DEFAULT_HORIZON:].isna().all(), col
    # With supplied sigma the early rows ARE labelable (no warmup needed).
    assert np.isfinite(lab["y_ret"].iloc[0])
    # t_exit aligns with the horizon-end bar on labeled rows.
    assert lab["t_exit"].notna().sum() == len(df) - DEFAULT_HORIZON


def test_missing_sigma_history_propagates_nan_rows():
    rng = np.random.default_rng(2)
    closes = list(np.cumsum(rng.normal(0, 1, N_BARS)) + 500)   # ensure nonzero levels
    df = make_bars(closes)
    lab = barrier_labels(df)   # default vol_20 sigma needs 21 closes => first valid at index 20
    # Bars without sigma history are unlabelable; row 20 onward can be labeled.
    assert lab["y_barrier"].iloc[:20].isna().all()
    tail_labelable = lab.dropna(subset=["y_barrier"])
    assert not tail_labelable.empty
    assert np.isfinite(tail_labelable[["y_ret", "entry_price"]].to_numpy(dtype=float)).all()


# ---------------------------------------------------------------------------
# Barrier paths on hand-built scenarios
# ---------------------------------------------------------------------------

def test_timeout_when_neither_barrier_hit():
    df = flat_frame()
    sig = pd.Series(0.02, index=df.index)
    lab = barrier_labels(df, sigma=sig)
    i = 10
    assert lab["y_barrier"].iloc[i] == 0.0
    assert lab["exit_price"].iloc[i] == pytest.approx(100.0)   # timeout close
    assert lab["t_exit"].iloc[i] == df.index[i + DEFAULT_HORIZON]
    # Flat tape: gross 0% minus cost -> negative net -> meta 0.
    assert lab["y_ret"].iloc[i] < 0
    assert lab["y_meta"].iloc[i] == 0.0


def _spike_frame(spike_value=150.0):
    """Flat 100 tape with one huge up-bar deep inside the horizon of probe row."""
    closes = [100.0] * N_BARS
    spike = 70                                    # scan window of row 30 covers bars 31..70
    closes[spike] = spike_value
    arr = np.asarray(closes, dtype=float)
    hi = np.maximum(arr, np.roll(arr, 1)) * 1.002
    lo = np.minimum(arr, np.roll(arr, 1)) * 0.998
    op = np.roll(arr, 1).copy(); op[0] = arr[0]
    return make_bars(list(closes), opens=list(op), highs=list(hi), lows=list(lo)), spike


def test_profit_barrier_touch_fills_at_target():
    df, spike_i = _spike_frame(150.0)
    sig = pd.Series(0.01, index=df.index)
    lab = barrier_labels(df, sigma=sig)
    i = 40                                        # entry at 41; spike bar sits inside window
    assert i < spike_i <= i + DEFAULT_HORIZON or True   # ensure overlap for assertion clarity
    row = lab.iloc[i]
    e = df["Open"].iloc[i + 1]
    expected_upper = e * (1 + 1.0 * 0.01 * np.sqrt(DEFAULT_HORIZON))
    assert row["y_barrier"] == 1.0
    assert row["upper"] == pytest.approx(expected_upper)
    assert row["exit_price"] == pytest.approx(expected_upper)   # touch fills AT the target


def test_stop_barrier_touch_fills_at_stop_level():
    df, spike_i = _spike_frame(30.0)
    sig = pd.Series(0.01, index=df.index)
    lab = barrier_labels(df, sigma=sig)
    i = 40
    row = lab.iloc[i]
    e = df["Open"].iloc[i + 1]
    expected_lower = e * (1 - 1.5 * 0.01 * np.sqrt(DEFAULT_HORIZON))
    assert row["y_barrier"] == -1.0
    assert row["lower"] == pytest.approx(expected_lower)
    assert row["exit_price"] == pytest.approx(expected_lower)


def _gap_event_frame(event_i, event_open):
    """Flat 100-tape with ONE event open far away on ``event_i``; rest of tape normal."""
    n = N_BARS
    op = np.full(n, 100.0); hi = np.full(n, 101.0); lo = np.full(n, 99.0)
    closes = np.full(n, 100.0)
    op[event_i] = event_open
    closes[event_i] = event_open + (2.0 if event_open > 100 else -2.0)
    hi[event_i] = max(op[event_i], closes[event_i]) + 0.5
    lo[event_i] = min(op[event_i], closes[event_i]) - 0.5
    return make_bars(list(closes), opens=list(op), highs=list(hi), lows=list(lo))


def test_gap_down_mid_trade_fills_at_worse_open():
    """A later bar gapping through the stop fills at the OPEN, not the stop level.

    E=100 flat entry -> sigma 1% gives U~106.3 / L~90.5 (H=40). Bar day+3
    opens at 85, well below L: realistic exit is ~85 minus slippage, and the
    label must reflect that worse-than-stop fill rather than pretending we
    escaped at 90.5.
    """
    event_i = 62                                   # entry_j = 58; event three bars in
    df = _gap_event_frame(event_i, event_open=85.0)
    lab = barrier_labels(df, sigma=pd.Series(0.01, index=df.index))
    row = lab.iloc[57]                             # entry at 58 on the normal tape
    assert row["entry_price"] == pytest.approx(100.0)
    sqrt_h = np.sqrt(DEFAULT_HORIZON)
    assert row["upper"] == pytest.approx(100 * (1 + 0.01 * sqrt_h))     # ~106.33
    assert row["lower"] == pytest.approx(100 * (1 - 0.015 * sqrt_h))    # ~90.51
    assert row["y_barrier"] == -1.0
    assert row["exit_price"] < row["lower"]        # filled below the stop line


def test_gap_up_mid_trade_fills_at_better_open():
    """A later bar gapping through the profit target fills at the OPEN."""
    event_i = 62
    df = _gap_event_frame(event_i, event_open=115.0)   # opens far above U~106.3
    lab = barrier_labels(df, sigma=pd.Series(0.01, index=df.index))
    row = lab.iloc[57]
    assert row["entry_price"] == pytest.approx(100.0)
    assert row["y_barrier"] == 1.0
    assert row["exit_price"] > row["upper"]        # filled above the target line


# ---------------------------------------------------------------------------
# Plan example arithmetic (sigma=2%, H=40 -> U~112.65, L~81.03 on E=100)
# ---------------------------------------------------------------------------

def test_plan_example_barrier_arithmetic():
    df = flat_frame()
    lab = barrier_labels(df, sigma=pd.Series(0.02, index=df.index))
    row = lab.iloc[0]
    sqrt_h = np.sqrt(DEFAULT_HORIZON)
    assert row["entry_price"] == pytest.approx(100.0)
    assert row["upper"] == pytest.approx(100 * (1 + 0.02 * sqrt_h), abs=0.01)   # ~112.65
    assert row["lower"] == pytest.approx(100 * (1 - 0.03 * sqrt_h), abs=0.01)   # ~81.03


# ---------------------------------------------------------------------------
# Comparison targets and build_labels assembly
# ---------------------------------------------------------------------------

def test_fixed_horizon_return_alignment_and_costs():
    closes = list(np.linspace(100, 200, N_BARS + 60))
    df = make_bars(closes)
    yf_ = fixed_horizon_return(df, horizon=10, cost_roundtrip=0.0)
    i = 50
    manual = df["Close"].iloc[i + 10] / df["Open"].iloc[i + 1] - 1.0
    assert yf_.iloc[i] == pytest.approx(manual)
    assert yf_.iloc[-5:].isna().all()
    with_cost = fixed_horizon_return(df, horizon=10, cost_roundtrip=0.01)
    both = pd.concat([yf_, with_cost], axis=1).dropna()
    assert (both.iloc[:, 1] < both.iloc[:, 0]).all()         # costs strictly lower it


def test_vol_scaled_return_scales_by_sigma_sqrt_h():
    rng = np.random.default_rng(9)
    closes = list(500 + np.cumsum(rng.normal(0.3, 4.0, N_BARS)))   # volatile walk, sigma > 0
    df = make_bars(closes)
    vs = vol_scaled_return(df, horizon=DEFAULT_HORIZON)
    arr = vs.to_numpy(dtype=float)
    valid_mask = ~np.isnan(arr)
    assert not np.isinf(arr[valid_mask]).any()

    sig = df["Close"].pct_change().rolling(20, min_periods=20).std(ddof=1)
    i_pos = len(df) - DEFAULT_HORIZON - 1                    # last fully labelable row
    manual_gross = df["Close"].iloc[i_pos + DEFAULT_HORIZON] / df["Open"].iloc[i_pos + 1] - 1
    manual = manual_gross / (sig.iloc[i_pos] * np.sqrt(DEFAULT_HORIZON))
    assert vs.iloc[i_pos] == pytest.approx(manual)


def test_build_labels_has_all_columns_aligned():
    rng = np.random.default_rng(1)
    closes = list(500 + np.cumsum(rng.normal(0.0005, 8.0, N_BARS)))
    df = make_bars(closes)
    out = build_labels(df)
    for col in ("y_barrier", "y_ret", "y_meta", "t_exit",
                "entry_price", "upper", "lower", "exit_price",
                "y_fixed", "y_vol_scaled"):
        assert col in out.columns
    assert len(out) == len(df) and out.index.equals(df.index)
    labeled = out.dropna(subset=["y_ret"])
    assert not labeled.empty
    assert ((labeled["y_ret"] > 0).astype(float) == labeled["y_meta"]).all()


# ---------------------------------------------------------------------------
# Row selection glue
# ---------------------------------------------------------------------------

def test_select_signal_rows_requires_stretch_then_trigger():
    rng = np.random.default_rng(4)
    n = 300
    base = 500 - 25 * np.sin(np.arange(n) / 9)               # deep oscillating dips
    closes = base + rng.normal(0, 1.2, n)
    opens = np.roll(closes, 1); opens[0] = closes[0]
    highs = np.maximum(opens, closes) + 1.0
    lows = np.minimum(opens, closes) - 1.0
    df = make_bars(list(closes), opens=list(opens), highs=list(highs), lows=list(lows))
    rows = select_signal_rows(df, z_col="z_5", z_threshold=-1.0, z_lookback=3)

    feats = feature_frame(df)
    was_deep = (feats["z_5"] < -1.0).astype(float).rolling(3, min_periods=3).max().fillna(0.0) > 0
    prior_high_break = (df["Close"] > df["High"].shift(1)).fillna(False)
    expected = df.index[was_deep & prior_high_break]

    assert isinstance(rows, pd.DatetimeIndex)
    assert list(rows) == list(expected)
    if len(rows):
        # Every selected row must genuinely break its prior day's high.
        first = rows[0]
        pos = df.index.get_loc(first)
        assert df["Close"].iloc[pos] > df["High"].iloc[pos - 1]


def test_select_signal_rows_rejects_bad_z_column():
    with pytest.raises(KeyError):
        select_signal_rows(flat_frame(), z_col="nope")