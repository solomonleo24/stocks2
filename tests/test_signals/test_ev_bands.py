"""Unit tests for the EV-band signal wrapper (src.signals.ev_bands).

Synthetic-data only by design: every scenario below can be constructed with known ground truth so band /
calibration / expectancy-gate semantics are verified deterministically, without touching project caches or
network data. Real-panel integration lives in experiments/ notes + harness runs, not here.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.signals.base import Action
from src.signals.ev_bands import BandSpec, EVBandSignal, ScoreBackend, register_backend


def _synthetic(n: int = 400, seed: int = 3):
    """Frames where a LINEAR score genuinely predicts realized returns; plus decoy noise columns."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, 3)), columns=["signal_a", "noise_1", "noise_2"])
    # true latent expectation rises with signal_a (+5%/sd) minus flat cost; noisy outcome around it
    ev_true = 2.0 * X["signal_a"] - 1.0                      # percent units
    y_ret = (ev_true + rng.normal(scale=6.0, size=n)) / 100.0  # decimal returns
    return X, y_ret.to_numpy()


class DummyClfBackend:
    """Minimal classifier-style backend exercising the uses_labels path (P(pos)-like output)."""

    def __init__(self):
        self.uses_labels = True
        self.positive_class = 1

    def fit(self, X, y):
        from sklearn.linear_model import LogisticRegression
        self._est = LogisticRegression(max_iter=500)
        self._est.fit(X, y.astype(int))
        return self

    def predict_raw(self, X):
        return np.asarray(self._est.predict_proba(X)[:, 1], dtype=float)


class TestSyntheticDataSanity:
    def test_signal_correlates_with_outcome(self):
        X, y = _synthetic()
        from scipy.stats import spearmanr
        assert abs(spearmanr(X["signal_a"], y).statistic) > 0.2


class TestBandAssignments:
    def test_default_quartiles_split_training_rows_evenly(self):
        X, y = _synthetic()
        m = EVBandSignal(backend="ridge", feature_cols=list(X.columns)).fit(X, realized_ev=y)
        sizes = {b.name: b.n_train for b in m.bands_}
        total = sum(sizes.values())
        assert [b.name for b in m.bands_] == ["AVOID", "WATCH", "ENTER"]
        # default edges (0.25, 0.75) => quartile/median/quartile split of OOF-covered rows
        assert abs(sizes["AVOID"] - total * 0.25) <= max(2, total * 0.05)
        assert abs(sizes["WATCH"] - total * 0.50) <= max(4, total * 0.08)
        assert abs(sizes["ENTER"] - total * 0.25) <= max(2, total * 0.05)
        assert len(m.metadata_["_ref_raw_scores"]) == total >= 30

    def test_enter_band_has_higher_expected_ev_than_avoid(self):
        X, y = _synthetic()
        m = EVBandSignal(backend="ridge").fit(X, realized_ev=y)
        by_name = {b.name: b for b in m.bands_}
        assert by_name["ENTER"].train_ev_pct > by_name["AVOID"].train_ev_pct + 1.0

    def test_expectancy_gate_never_emits_buy_inside_a_negative_evidence_band(self):
        """Cliff construction: linear model keeps rising through z but EVERYTHING past a threshold realizes ~-3%,
        so the ENTER-NAMED band carries negative MEASURED training evidence. The gate (not the spec name) must
        strip every BUY there while leaving positive-evidence bands untouched."""
        rng = np.random.default_rng(21)
        n = 800
        z = rng.normal(size=n)
        ev_pct = np.where(z < 0.4, 3.0 * z, -3.0)               # cliff at z=0.4
        y = np.asarray((ev_pct + rng.normal(scale=4, size=n)) / 100)
        X = pd.DataFrame({"z": z})
        m = EVBandSignal(backend="ridge", feature_cols=["z"]).fit(X, realized_ev=y)
        forced_map = {b.name: b.forced_avoid for b in m.bands_}
        assert any(forced_map.values()), "cliff scenario should trip the expectancy gate somewhere"
        out = m.predict_frame(X)
        inside_forced = out["band"].map(forced_map) & (out["action"] == int(Action.BUY))
        assert not bool(inside_forced.any()), "BUY leaked into a negative-expectancy band — gate failed"
        pos_bands = [b for b in m.bands_ if not b.forced_avoid]
        for b in pos_bands:
            rows = out[out["band"] == b.name]
            if len(rows):
                assert set(rows["action"]) <= {int(Action.BUY), int(Action.HOLD)}

    def test_custom_spec_four_bands_and_labels(self):
        X, y = _synthetic()
        # len(labels) must equal len(edges)+1 — four bands here
        spec = BandSpec(edges=(0.2, 0.5, 0.8), labels=("STRONG_AVOID", "AVOID", "WATCH", "ENTER"))
        m = EVBandSignal(backend="ridge", band_spec=spec).fit(X, realized_ev=y)
        assert [b.name for b in m.bands_] == list(spec.labels)


class TestCalibrationAndRankingSemantics:
    def test_calibrated_ev_monotone_nondecreasing_in_raw_score(self):
        X, y = _synthetic(n=300)
        m = EVBandSignal(backend="ridge").fit(X, realized_ev=y)
        grid = np.linspace(-4, 4, 50)[:, None] * np.ones((1, X.shape[1]))
        # build pseudo-frames spanning score range through real columns (signal_a drives prediction)
        span = pd.DataFrame(np.tile(grid[:, :1], (1, X.shape[1])), columns=list(X.columns))
        ev = m.calibrate_ev(m.score_raw(span).to_numpy())
        raw_scores = m.score_raw(span).to_numpy()
        ev = m.calibrate_ev(raw_scores)
        srt_order = np.argsort(raw_scores)
        mono = all(d >= -1e-9 for d in np.diff(ev[srt_order]))
        assert mono

    def test_pct_rank_clamped_and_frame_columns_complete(self):
        X, y = _synthetic()
        m = EVBandSignal(backend="ridge").fit(X, realized_ev=y)
        far = X.copy(); far["signal_a"] *= 50.0               # push scores outside training knot range
        extreme_mask = (X["signal_a"] * 50.0) > X["signal_a"].max()
        out = m.predict_frame(far)
        assert {"score_raw", "ev_calibrated_pct", "pct_rank", "band", "action", "in_train_score_range"} <= set(out.columns)
        assert bool((~out["in_train_score_range"][extreme_mask.to_numpy()]).any()), "far-extreme rows should fall outside train score knots"
        assert float(out["pct_rank"].min()) >= 0.0 and float(out["pct_rank"].max()) <= 1.0


class TestBackendSwappability:
    def test_registry_contains_locked_hunt_families(self):
        from src.signals.ev_bands import _BACKEND_REGISTRY
        for name in ("ridge", "huber_sk", "logreg_strong", "barrier_logreg"):
            assert name in _BACKEND_REGISTRY

    def test_custom_backend_duck_typed_and_used_verbatim(self):
        X, y = _synthetic(n=360)
        labels = (y > np.median(y)).astype(int)              # binary label target for DummyClfBackend
        m = EVBandSignal(backend=DummyClfBackend(), feature_cols=list(X.columns))
        m.fit(X, realized_ev=y, labels=labels)
        out = m.predict_frame(X)
        assert len(out) == len(X) and out["band"].isin(["AVOID", "WATCH", "ENTER"]).all()

    def test_barrier_logreg_backend_needs_labels_and_returns_probability(self):
        rng = np.random.default_rng(5); n = 300
        X = pd.DataFrame(rng.normal(size=(n, 4)), columns=[f"c{i}" for i in range(4)])
        z = X["c0"] * 1.2 + rng.normal(scale=0.7, size=n)
        barrier = np.where(z > 1.0, 1, np.where(z < -0.8, -1, 0))          # three-band outcome from latent z
        y_ret = (z / 20).to_numpy()                                          # aligned realized returns proxy
        m = EVBandSignal(backend="barrier_logreg").fit(X, realized_ev=y_ret, labels=barrier)
        raw = m.score_raw(X).to_numpy()
        assert raw.min() >= 0.0 and raw.max() <= 1.0 and abs(raw.mean() - float((barrier == 1).mean())) < 0.2

    def test_missing_label_target_raises_clearly(self):
        X, y = _synthetic(n=120)
        with pytest.raises(ValueError, match="labels"):
            EVBandSignal(backend=DummyClfBackend()).fit(X, realized_ev=y)   # no labels supplied


class TestContractValidation:
    def test_column_contract_frozen_and_validated_at_fit(self):
        X, y = _synthetic()
        keep = list(X.columns)[:2]
        m = EVBandSignal(backend="ridge", feature_cols=keep).fit(X, realized_ev=y)
        assert set(m.feature_cols) == set(keep)
        out = m.predict_frame(X[["noise_1"]])                 # subset -> reindexed w/ NaN medians; must not crash
        assert len(out) == len(X)

    def test_unknown_backend_name_rejected(self):
        with pytest.raises(KeyError):
            EVBandSignal(backend="does_not_exist")

    def test_object_without_protocol_methods_rejected(self):
        with pytest.raises(TypeError):
            EVBandSignal(backend=object())


class TestPersistenceRoundTrip:
    def test_save_load_preserves_predictions_bitwise(self, tmp_path):
        X, y = _synthetic(n=360)
        m = EVBandSignal(backend="ridge").fit(X, realized_ev=y)
        p = tmp_path / "evband.pkl"
        m.save(p)
        m2 = EVBandSignal.load(p)
        a, b = m.predict_frame(X), m2.predict_frame(X)
        pd.testing.assert_frame_equal(a, b)
        assert [bb.name for bb in m.bands_] == [bb.name for bb in m2.bands_]
        assert m.metadata_["_ref_raw_scores"] is not None and np.allclose(m.metadata_["_ref_raw_scores"],
                                                                     m2.metadata_["_ref_raw_scores"])


class TestDegenerateCvFlag:
    def test_no_folds_flags_degraded_order_assumption_in_metadata(self):
        X, y = _synthetic()
        m = EVBandSignal(backend="ridge").fit(X, realized_ev=y)          # fallback expanding windows on given order
        assert m.metadata_["degraded_cv_order_only"] is True

    def test_supplied_folds_do_not_flag_degradation(self):
        X, y = _synthetic(n=480)
        folds = [(np.arange(0, 240), np.arange(240, 360)), (np.arange(0, 360), np.arange(360, 480))]
        m = EVBandSignal(backend="ridge").fit(X, realized_ev=y, folds=folds)
        assert m.metadata_["degraded_cv_order_only"] is False
        assert sum(b.n_train for b in m.bands_) == 240                    # val blocks: arange(240,360)+arange(360,480)
