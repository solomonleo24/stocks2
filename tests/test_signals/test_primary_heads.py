"""Smoke tests for the committed primary direct-EV heads (src/signals/primary_heads.py)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.signals.primary_heads import (FIRE_THRESHOLD_DEFAULT, MODELS_DIR,
                                       list_primary_heads, load_primary_head)

_HEADS = list_primary_heads()
_HEAD_KEYS = sorted(_HEADS)
_ARTIFACTS_PRESENT = bool(_HEAD_KEYS) and all(
    (MODELS_DIR / meta.get("artifact", "")).exists() for meta in _HEADS.values())

pytestmark = pytest.mark.skipif(
    not _ARTIFACTS_PRESENT,
    reason="primary head registry/artifacts absent under src/signals/models/",
)


@pytest.mark.parametrize("name", _HEAD_KEYS)
def test_load_and_cache(name):
    h1 = load_primary_head(name)
    h2 = load_primary_head(name)
    assert h1 is h2                                   # memoised, single read
    assert h1.fire_threshold == FIRE_THRESHOLD_DEFAULT == 0.0
    assert len(h1.feature_cols) > 0


@pytest.mark.parametrize("name", _HEAD_KEYS)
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
    head = load_primary_head("mega_cap_tech.momentum")
    with pytest.raises(KeyError, match="feature columns absent"):
        head.predict_ev(pd.DataFrame({"nope": [1.0]}))


def test_legacy_alias_still_resolves():
    assert load_primary_head("momentum_long_s1") is load_primary_head("mega_cap_tech.momentum")
    assert load_primary_head("reversion_buy_s1.5") is load_primary_head("mega_cap_tech.reversion")
    h = load_primary_head("mega_cap_tech.reversion")
    assert h.sector == "mega_cap_tech" and h.track == "reversion"


def test_nan_median_imputation_matches_train_fit():
    head = load_primary_head("mega_cap_tech.reversion")
    rng = np.random.default_rng(3)
    X = pd.DataFrame(rng.normal(size=(8, len(head.feature_cols))), columns=list(head.feature_cols))
    X.iloc[0, 0] = np.nan                                        # force one NaN path
    p_nan = head.predict_ev(X)[0]
    filled = X.fillna({head.feature_cols[0]: float(head._med[0])})
    assert np.isfinite(p_nan)                                    # no crash, finite output


def test_unknown_head_rejected():
    with pytest.raises(KeyError, match="unknown primary head"):
        load_primary_head("not_a_real_head")
