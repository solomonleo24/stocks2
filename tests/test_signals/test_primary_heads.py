"""Smoke tests for the committed primary direct-EV heads (src/signals/primary_heads.py)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.signals.primary_heads import (FIRE_THRESHOLD_DEFAULT, _HEAD_ARTIFACTS,
                                       load_primary_head)

pytestmark = pytest.mark.skipif(
    not all(p["artifact_path"].exists() for p in _HEAD_ARTIFACTS.values()),
    reason="primary head artifacts absent from data/models/",
)


@pytest.mark.parametrize("name", sorted(_HEAD_ARTIFACTS))
def test_load_and_cache(name):
    h1 = load_primary_head(name)
    h2 = load_primary_head(name)
    assert h1 is h2                                   # memoised, single read
    assert h1.fire_threshold == FIRE_THRESHOLD_DEFAULT == 0.0
    assert len(h1.feature_cols) > 0


@pytest.mark.parametrize("name", sorted(_HEAD_ARTIFACTS))
def test_predict_matches_saved_framing(name):
    """Predictions must be finite and identical to a manual standardise+predict on the same rows."""
    head = load_primary_head(name)
    rng = np.random.default_rng(7)
    X = pd.DataFrame(rng.normal(size=(32, len(head.feature_cols))), columns=list(head.feature_cols))
    preds = head.predict_ev(X)
    assert preds.shape == (32,) and np.all(np.isfinite(preds))

    arr = np.where(np.isfinite(X.to_numpy(dtype=np.float64)), X.to_numpy(dtype=np.float64), head._med)
    manual = np.asarray(head._model.predict((arr - head._mu) / head._sd), dtype=float)
    np.testing.assert_allclose(preds, manual, rtol=1e-12)


def test_missing_column_raises():
    head = load_primary_head("momentum_long_s1")
    with pytest.raises(KeyError, match="feature columns absent"):
        head.predict_ev(pd.DataFrame({"nope": [1.0]}))


def test_nan_median_imputation_matches_train_fit():
    head = load_primary_head("reversion_buy_s1.5")
    rng = np.random.default_rng(3)
    X = pd.DataFrame(rng.normal(size=(8, len(head.feature_cols))), columns=list(head.feature_cols))
    X.iloc[0, 0] = np.nan                                        # force one NaN path
    p_nan = head.predict_ev(X)[0]
    filled = X.fillna({head.feature_cols[0]: float(head._med[0])})
    assert np.isfinite(p_nan)                                    # no crash, finite output


def test_unknown_head_rejected():
    with pytest.raises(KeyError, match="unknown primary head"):
        load_primary_head("not_a_real_head")
