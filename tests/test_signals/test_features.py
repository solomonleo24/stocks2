"""Contract and correctness tests for src.signals feature builders.

Covers the guarantees promised by ``feature_frame`` and every grouping
module: output length equals input length, NaN during warmup (never dropped
rows), range/sanity conventions per group, and strict causality — values on a
bar must not change when later history is appended or removed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.signals import fetch_daily  # noqa: F401  (import check only; offline suite never hits network)
from src.signals import _normalize_ohlcv, feature_frame
from src.signals.features_cross_sectional import add_universe_ranks, universe_percentile
from src.signals.features_drift_trend import feat_drift_trend, ols_log_price
from src.signals.features_mean_reversion import feat_mean_reversion
from src.signals.features_stretch_reversal import feat_stretch_reversal, rsi_series
from src.signals.features_vol_tail_risk import feat_vol_tail_risk
from src.signals.features_volume_liquidity import feat_volume_liquidity


def make_ohlcv(n: int = 600, seed: int = 7) -> pd.DataFrame:
    """Deterministic synthetic OHLCV frame (geometric random walk + seasonality).

    Args:
        n: Number of business days to synthesize.
        seed: RNG seed for reproducibility.

    Returns:
        Daily bars indexed by business-day dates with Open/High/Low/Close/Volume.
    """
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0004, 0.015, size=n) + 0.3 * np.sin(np.arange(n) / 40) * 0.002
    close = 100.0 * np.exp(np.cumsum(rets))
    open_ = np.roll(close, 1) * (1 + rng.normal(0, 0.003, n))
    open_[0] = close[0]
    hi = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.006, n)))
    lo = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.006, n)))
    vol = rng.integers(5_000_000, 20_000_000, n).astype(float)
    idx = pd.bdate_range("2020-01-02", periods=n)
    return pd.DataFrame({"Open": open_, "High": hi, "Low": lo, "Close": close, "Volume": vol}, index=idx)


# ---------------------------------------------------------------------------
# Contract: length, warmup NaN, no drops
# ---------------------------------------------------------------------------

def test_feature_frame_preserves_length_and_index():
    df = make_ohlcv()
    ff = feature_frame(df)
    assert len(ff) == len(df)
    assert ff.index.equals(df.index)


def test_warmup_is_nan_not_dropped():
    """Early bars must carry NaN rows — never silently dropped."""
    df = make_ohlcv(n=400)
    ff = feature_frame(df)
    # Row count preserved with mostly-empty warmup (close_loc needs no history).
    assert ff.iloc[0].notna().sum() < 5
    # All long-window features are NaN far into the series' early life.
    for col in ("ret_252", "sma_dist_200", "trend_r2_252", "vol_pct"):
        assert np.isnan(ff[col].iloc[1]), col
    first_valid = {col: int(ff[col].first_valid_index() is not None) for col in ("ret_1", "adx_14", "trend_r2_252")}
    assert all(first_valid.values())
    assert np.isfinite(ff.loc[df.index[-1]].dropna()).all()       # final bar has values


def test_inf_cleaned_to_nan():
    df = make_ohlcv()
    ff = feature_frame(df)
    assert not np.isinf(ff.to_numpy(dtype=float)).any()


@pytest.mark.parametrize("fn,frame", [
    (feat_drift_trend, None),
    (feat_stretch_reversal, None),
    (feat_mean_reversion, None),
    (feat_vol_tail_risk, None),
    (feat_volume_liquidity, None),
])
def test_groups_match_input_length(fn, frame):
    df = make_ohlcv(350)
    out = fn(df)
    assert len(out) == len(df)
    assert out.index.equals(df.index)


# ---------------------------------------------------------------------------
# Value sanity per group
# ---------------------------------------------------------------------------

def test_close_loc_bounds_and_matches_formula():
    df = make_ohlcv()
    loc = feat_stretch_reversal(df)["close_loc"]
    valid = loc.dropna()
    assert valid.between(-1e-9, 1 + 1e-9).all()
    # Spot-check against manual IBS formula on a mid-series bar.
    t = len(df) // 2
    manual = (df["Close"].iloc[t] - df["Low"].iloc[t]) / (df["High"].iloc[t] - df["Low"].iloc[t])
    assert np.isclose(loc.iloc[t], manual)


def test_drift_sign_conventions():
    ff = feature_frame(make_ohlcv())
    assert (ff["high_dist_252"].dropna() <= 1e-9).all()   # below 52w high
    assert (ff["low_dist_252"].dropna() >= -1e-9).all()    # above 52w low
    assert (ff["drawdown_20"].dropna() <= 1e-9).all()
    rsi = pd.concat([ff["rsi_2"], ff["rsi_5"], ff["rsi_14"]]).dropna()
    assert rsi.between(0, 100).all()


def test_down_streak_is_integral_and_aligned_with_returns():
    df = make_ohlcv()
    ff = feat_stretch_reversal(df)
    streak = ff["down_streak"].dropna()
    assert (streak % 1 == 0).all()
    rets = df["Close"].pct_change()
    zero_ok = streak[rets.shift(-1).reindex(streak.index).isna() | (rets.reindex(streak.index) >= 0)]
    assert (zero_ok.loc[(rets.reindex(zero_ok.index) > 0)] == 0).all()


def test_rsi_series_extremes():
    rising = pd.Series(np.linspace(100, 200, 60), index=pd.bdate_range("2024-01-01", periods=60))
    rsi = rsi_series(rising, 14)
    assert np.isclose(rsi.iloc[-1], 100.0)   # no losses -> overbought extreme


def test_mfi_bounds():
    ff = feature_frame(make_ohlcv())
    mfi = ff["mfi_14"].dropna()
    assert mfi.between(0, 100).all()


def test_vol_positive_and_atr_pct_sane():
    ff = feature_frame(make_ohlcv())
    for col in ("vol_10", "vol_20", "vol_60", "parkinson_vol", "gk_vol", "downside_vol_60"):
        vals = ff[col].dropna()
        assert (vals >= -1e-9).all(), col
    atr_pct = ff["atr_pct"].dropna()
    assert bool(((atr_pct < 0.5) & (atr_pct > 0)).all())


# ---------------------------------------------------------------------------
# ols_log_price correctness against numpy polyfit
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("window", [30, 60])
def test_ols_matches_polyfit(window):
    """End-aligned fits: the window covering bars [t-window+1 .. t] lands at index t."""
    rng = np.random.default_rng(3)
    log_c = np.cumsum(rng.normal(0.001, 0.01, 200)) + 4.6
    r2, slope = ols_log_price(log_c, window)
    t = len(log_c) - 5
    y = log_c[t - window + 1:t + 1]
    x = np.arange(window)
    ref_slope, _ = np.polyfit(x, y, 1)
    resid = y - np.polyval(np.polyfit(x, y, 1), x)
    ss_res = float(resid @ resid)
    ss_tot = float(((y - y.mean()) ** 2).sum())
    ref_r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
    assert np.isclose(slope[t], ref_slope)
    assert np.isclose(r2[t], ref_r2)


def test_ols_nan_window_yields_nan():
    log_c = np.concatenate([np.full(5, np.nan), np.linspace(4, 5, 100)])
    r2, slope = ols_log_price(log_c, 30)
    assert np.isnan(slope[0])          # first valid fit lands at index 29, window covers NaNs
    assert np.isfinite(slope[-1])      # later windows are clean and finite


# ---------------------------------------------------------------------------
# Causality: future bars must never alter earlier values
# ---------------------------------------------------------------------------

def test_no_lookahead_truncation_stability():
    df = make_ohlcv(n=500, seed=11)
    ff_full = feature_frame(df)
    for cut in (1, 7):
        sub = df.iloc[:-cut]
        ff_sub = feature_frame(sub)
        joined = ff_full.loc[sub.index].join(ff_sub, lsuffix="_full", rsuffix="_t")
        cols = list(ff_full.columns)
        a = joined[[c + "_full" for c in cols]]
        b = joined[[c + "_t" for c in cols]]
        av = a.to_numpy(dtype=float)
        bv = b.to_numpy(dtype=float)
        ok = (pd.isna(av) & pd.isna(bv)) | np.isclose(np.nan_to_num(av, nan=np.inf), np.nan_to_num(bv, nan=np.inf))
        bad_cols = [cols[j] for j in range(len(cols)) if not ok[:, j].all()]
        assert not bad_cols, f"lookahead detected with cut={cut}: {bad_cols}"


def test_cross_sectional_no_market_is_nan_placeholder_and_causal():
    df = make_ohlcv(n=400)
    ff = feature_frame(df)                       # market_close=None path
    cols = ["corr_market_60", "beta_252", "downside_beta", "resid_ret_1", "resid_ret_5", "resid_ret_20", "resid_z"]
    assert ff[cols].isna().all().all()

    rng = np.random.default_rng(5)
    mkt = pd.Series(400 * np.exp(np.cumsum(rng.normal(0.0003, 0.008, len(df)))), index=df.index)
    ff_mkt = feature_frame(df, market_close=mkt)
    sub = df.iloc[:-4]
    ff_sub = feature_frame(sub, market_close=mkt.loc[sub.index])
    joined = ff_mkt.loc[sub.index].join(ff_sub, lsuffix="_full", rsuffix="_t")
    for base in cols:
        a, b = joined[f"{base}_full"], joined[f"{base}_t"]
        both_nan = a.isna() & b.isna()
        ok = np.isclose(a.to_numpy(dtype=float), b.to_numpy(dtype=float)) | both_nan
        assert ok.all(), f"lookahead in {base}"


def test_self_market_gives_unit_beta_and_corr():
    """Regressing an index on itself must yield beta ~1 and corr ~1."""
    df = make_ohlcv(n=600)
    ff = feature_frame(df, market_close=df["Close"])
    assert np.isclose(ff["beta_252"].dropna().median(), 1.0, atol=1e-6)
    assert np.isclose(ff["corr_market_60"].dropna().iloc[-1], 1.0, atol=1e-9)


# ---------------------------------------------------------------------------
# Universe ranking helpers
# ---------------------------------------------------------------------------

def test_universe_percentile_midrank():
    cs = {"A": 0.1, "B": 0.2, "C": float("nan"), "D": 0.3}
    # Ranking B=0.2 among finite values {0.1, 0.2(self), 0.3}: midrank over the 3 usable entries.
    assert universe_percentile(0.2, cs) == pytest.approx((1 + 0.5 * 1) / 3)
    assert np.isnan(universe_percentile(float("nan"), cs))
    assert np.isnan(universe_percentile(float("inf"), cs))


def test_add_universe_ranks_shape_and_missing_columns():
    df = make_ohlcv()
    frames = {f"T{i}": feat_stretch_reversal(df).assign(mom_12_1=np.arange(len(df), dtype=float) - i) for i in range(4)}
    ranks = add_universe_ranks(frames, columns=("mom_12_1", "ret_5"))
    assert set(ranks) == {"rank_mom_12_1", "rank_ret_5"}
    vals = list(ranks["rank_mom_12_1"].values())
    assert all(np.isfinite(v) and 0 < v <= 1 for v in vals)
    ordered = sorted(ranks["rank_mom_12_1"], key=lambda k: ranks["rank_mom_12_1"][k])
    # T0 got arange(n) - 0 (the largest values); it must hold the top percentile rank.
    assert ordered[-1] == "T0"
    assert ordered[0] == "T3"


# ---------------------------------------------------------------------------
# Input normalization
# ---------------------------------------------------------------------------

def test_normalize_accepts_lowercase_and_extra_columns():
    raw = pd.DataFrame({
        "open": [1.0], "high": [2.0], "low": [0.5], "close": [1.5],
        "volume": [100], "adj_close": [1.5], "junk": ["x"],
    }, index=pd.to_datetime(["2024-01-02"]))
    out = _normalize_ohlcv(raw)
    assert list(out.columns) == ["Open", "High", "Low", "Close", "Volume"]


def test_normalize_rejects_missing_column():
    with pytest.raises(KeyError):
        _normalize_ohlcv(pd.DataFrame({"close": [1.0]}, index=[pd.Timestamp("2024-01-01")]))