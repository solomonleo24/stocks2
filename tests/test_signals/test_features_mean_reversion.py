"""Tests for mean-reversion features, incl. the OU/AR(1) helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.signals.features_mean_reversion import ar1_stats, feat_mean_reversion


def _frame(log_close: np.ndarray) -> pd.DataFrame:
    """Flat OHLCV frame whose Close follows exp(log_close); other cols inert."""
    idx = pd.bdate_range("2015-01-01", periods=len(log_close))
    c = np.exp(log_close)
    return pd.DataFrame({"Open": c, "High": c * 1.01, "Low": c * 0.99,
                         "Close": c, "Volume": 1e6}, index=idx)


def _ar1_log_closes(n: int, phi: float, sigma: float, seed: int, drift_sigma: float = 0.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = np.zeros(n)
    eps = rng.normal(0.0, sigma, n)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + eps[t]
    if drift_sigma > 0.0:
        # optional slow random-walk trend; a windowed linear fit only partially
        # removes it, so recovery tests keep this at zero.
        return np.cumsum(rng.normal(0.0, drift_sigma, n)) + x
    return x


class TestAr1Stats:
    def test_warmup_rows_are_nan_and_output_aligned(self):
        log_c = _ar1_log_closes(300, 0.9, 0.02, seed=1)
        w = 63
        hl, z = ar1_stats(log_c, w)
        assert hl.shape == z.shape == (len(log_c),)
        assert np.isnan(hl[: w - 1]).all() and np.isnan(z[: w - 1]).all()

    def test_constant_prices_degenerate_to_nan(self):
        log_c = np.full(200, np.log(100.0))
        hl, z = ar1_stats(log_c, 63)
        assert np.isnan(hl).all() and np.isnan(z).all()   # zero spread everywhere

    def test_recovering_series_gives_plausible_half_life(self):
        # phi=0.9 -> theoretical half-life ln2/-ln(phi) ~= 6.58 bars.
        # Pure AR(1) (no background drift): the windowed linear detrend is
        # near-neutral on a stationary series, so the median should land close.
        log_c = _ar1_log_closes(2000, 0.9, 0.02, seed=7)
        hl, z = ar1_stats(log_c, 63)
        valid = hl[~np.isnan(hl)]
        assert len(valid) > 500                       # reverting windows emit often
        med = float(np.median(valid))
        assert 5.0 < med < 9.0                        # brackets the theoretical 6.58

    def test_truncated_history_does_not_change_earlier_rows(self):
        log_c = _ar1_log_closes(400, 0.85, 0.03, seed=11)
        full_hl, full_z = ar1_stats(log_c, 63)
        cut = 300
        part_hl, part_z = ar1_stats(log_c[:cut], 63)
        np.testing.assert_allclose(full_hl[:cut], part_hl, rtol=1e-12, atol=1e-12, equal_nan=True)
        np.testing.assert_allclose(full_z[:cut], part_z, rtol=1e-12, atol=1e-12, equal_nan=True)


class TestFeatMeanReversionOUCols:
    def test_new_columns_present_and_aligned(self):
        df = _frame(_ar1_log_closes(400, 0.9, 0.02, seed=3))
        out = feat_mean_reversion(df)
        for col in ("ou_halflife_63", "ou_halflife_126", "ou_z_63"):
            assert col in out.columns
            assert out[col].index.equals(out.index)

    def test_previous_columns_still_emitted(self):
        df = _frame(_ar1_log_closes(400, 0.9, 0.02, seed=5))
        out = feat_mean_reversion(df)
        for col in ("autocorr_1", "autocorr_5", "var_ratio_5", "var_ratio_20"):
            assert col in out.columns
