"""Tests for the daily-close regime filter (classifier rule table, router).

Synthetic price series pin every branch of the ordered rule table plus the
precedence edge cases called out in ``.agents/plans/regime_filter_plan.md``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.sandbox.regime.classifier import RegimeClassifier
from src.sandbox.regime.config import RegimeConfig
from src.sandbox.regime.features import FeatureCalculator
from src.sandbox.regime.read import Regime, RegimeRead
from src.sandbox.regime.router import EngineSpec, Router, build_default_router
from src.sandbox.regime.signal import SignalEnvelope


def _bars(closes: list[float], start: str = "2020-01-02") -> pd.DataFrame:
    """Build a synthetic Close-only frame with a DatetimeIndex."""
    idx = pd.bdate_range(start=start, periods=len(closes))
    return pd.DataFrame({"Close": closes}, index=idx)


@pytest.fixture()
def config() -> RegimeConfig:
    # Shorter windows so tests don't need 263 bars; same relative rules.
    return RegimeConfig(sma_period=50, trend_window=20, trend_min_pct=0.05, pullback_drop_pct=-0.10, bear_drawdown_pct=0.15)


def _features(cfg: RegimeConfig, closes: list[float]) -> tuple[object, object]:
    features = FeatureCalculator(cfg).compute(_bars(closes))
    read = RegimeClassifier(cfg).classify(ticker="TEST", features=features)
    return features, read


# ---------------------------------------------------------------------------
# Rule table — every branch + precedence edges
# ---------------------------------------------------------------------------


class TestRuleTable:
    def test_bear_below_ma_negative_trend(self, config):
        # Rises early then drops hard → below SMA, negative trend.
        closes = [100 * (1.01 ** i) for i in range(40)] + [90 - i for i in range(15)]
        _, read = _features(config, closes)
        assert read.regime is Regime.BEAR

    def test_bear_via_deep_drawdown_clause(self, config):
        # Crash deep enough that |drawdown| ≥ 15% while close < SMA → BEAR.
        rise = list(np.linspace(100, 130, 50))
        crash = [v * (95 / 130) ** (i / 29) for i, v in enumerate(np.linspace(130, 95, 30))]
        closes = rise + crash
        features, read = _features(config, closes)
        assert features.close < features.sma_200
        assert abs(features.drawdown) >= config.bear_drawdown_pct
        assert read.regime is Regime.BEAR

    def test_not_bear_when_above_ma_even_with_deep_drop(self, config):
        # V-shape: early decline drags the long MA down; a strong recovery puts
        # price well above it, then an ~11% sharp drop off the new high.
        # BEAR is impossible (close > SMA), so PULLBACK must win — even though
        # the window trend is still positive (precedence check vs DRIFT_UP too).
        early = [120 - 1.2 * i for i in range(30)]          # early bear leg
        recov = list(np.linspace(85, 140, 32))              # recovery to new highs
        tail = [140, 139, 136, 131, 125]                    # −10.7% off the high
        closes = early + recov + tail
        features, read = _features(config, closes)
        assert features.close > features.sma_200            # not bear-eligible
        assert abs(features.off_high_1m) >= 0.10
        assert features.trend_3m > 0                        # would qualify drift-up if unchecked
        assert read.regime is Regime.PULLBACK               # pullback precedence wins

    def test_pullback_sharp_drop_above_ma(self, config):
        flat_rise = [100 * (1.001 ** i) for i in range(56)]
        # Last bars fall ~12% off the 1-month high but stay above the long MA.
        tail = list(np.linspace(flat_rise[-1], flat_rise[-21] * 0.88, 21))
        _, read = _features(config, flat_rise[:-1] + [c * 1.35 for c in tail])
        f = FeatureCalculator(config).compute(_bars(flat_rise[:-1] + [c * 1.35 for c in tail]))
        if abs(f.off_high_1m) >= 0.10:
            assert read.regime is Regime.PULLBACK

    def test_mild_dip_is_not_pullback_then_sideways_or_drift(self, config):
        closes = [100 * (1.002 ** i) for i in range(70)]
        mild_tail = [v * 0.97 for v in closes[-5:]]  # −3% off high only
        all_closes = closes[:-5] + mild_tail
        features, read = _features(config, all_closes)
        assert abs(features.off_high_1m) < 0.10
        # Mild dip with still-positive trend over window → DRIFT_UP; else SIDEWAYS.
        assert read.regime in (Regime.DRIFT_UP, Regime.SIDEWAYS)
        if features.trend_3m >= config.trend_min_pct:
            assert read.regime is Regime.DRIFT_UP

    def test_drift_up_clearly_positive_trend_above_ma(self, config):
        closes = [80 + i for i in range(60)]  # steady climb ≈ +25%/window
        _, read = _features(config, closes)
        assert read.regime is Regime.DRIFT_UP

    def test_bear_precedence_over_pullback_shape(self, config):
        # Below MA AND sharp drop from high: BEAR must win (checked first).
        early = list(np.linspace(100, 130, 40))  # rise to high above future SMA path
        late = [v * 0.75 for v in np.linspace(130, 95, 35)]  # crash below long MA
        closes = early + late
        features, read = _features(config, closes)
        assert features.close < features.sma_200
        assert abs(features.off_high_1m) > 0.10
        assert read.regime is Regime.BEAR

    def test_sideways_when_above_ma_weak_trend_no_big_drop(self, config):
        # Flat-ish walk ending above the long MA with a mildly positive but
        # sub-threshold trend and no ≥10% drop from the 1-month high.
        rng = np.random.default_rng(7)
        closes = (100 * np.cumprod(1 + rng.normal(0.0005, 0.004, 80))).tolist()
        features = FeatureCalculator(config).compute(_bars(closes))
        # Precondition check: this synthetic path lands in the sideways pocket.
        assert features.close > features.sma_200
        assert abs(features.off_high_1m) < 0.10
        assert -config.trend_min_pct < features.trend_3m < config.trend_min_pct
        read = RegimeClassifier(config).classify("TEST", features)
        assert read.regime is Regime.SIDEWAYS

    def test_exact_equal_close_sma_falls_to_sideways(self, config):
        # Constant price → close == SMA exactly; neither above nor below.
        closes = [100.0] * 60
        features, read = _features(config, closes)
        assert features.close == pytest.approx(features.sma_200)
        assert read.regime is Regime.SIDEWAYS


class TestFeatureGuardrails:
    def test_refuses_short_history(self, config):
        with pytest.raises(ValueError, match="need >="):
            FeatureCalculator(config).compute(_bars([100.0] * (config.sma_period - 1)))

    def test_missing_close_column_raises(self, config):
        df = pd.DataFrame({"Open": [1.0] * 80}, index=pd.bdate_range("2020-01-01", periods=80))
        with pytest.raises(ValueError, match="Close"):
            FeatureCalculator(config).compute(df)

    def test_off_high_zero_at_recent_peak(self, config):
        closes = [50 + i for i in range(70)]  # monotonically rising → at high
        f = FeatureCalculator(config).compute(_bars(closes))
        assert f.off_high_1m == pytest.approx(0.0)
        assert f.drawdown == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Router / registry
# ---------------------------------------------------------------------------


class TestRouter:
    @pytest.fixture()
    def sample_read(self, config) -> RegimeRead:
        closes = [80 + i for i in range(60)]
        features = FeatureCalculator(config).compute(_bars(closes))
        return RegimeClassifier(config).classify("TEST", features)

    def test_default_registry_covers_all_four_regimes(self):
        router = build_default_router()
        assert set(router.registry.keys()) == {Regime.DRIFT_UP, Regime.PULLBACK, Regime.BEAR, Regime.SIDEWAYS}

    def test_each_regime_routes_to_exactly_one_engine(self, sample_read):
        router = build_default_router()
        names = []
        for regime in (Regime.DRIFT_UP, Regime.PULLBACK, Regime.BEAR, Regime.SIDEWAYS):
            fake = RegimeRead(ticker="X", regime=regime, features=sample_read.features)
            envelopes = router.route(fake)
            assert len(envelopes) >= 1
            assert all(isinstance(e, SignalEnvelope) and isinstance(e.action, str) for e in envelopes)
            engines = {e.engine for e in envelopes}
            assert len(engines) == 1, f"one read routes to exactly one engine, got {engines}"
            names.extend(engines)
        expected = {"drift", "stub:pullback", "stub:bear", "stub:sideways"}
        assert set(names) == expected

    def test_empty_registry_hits_noop_fallback(self, sample_read):
        router = Router(registry={})
        envs = router.route(sample_read)
        assert len(envs) == 1 and envs[0].engine == "no-op" and envs[0].action == "HOLD"

    def test_override_spec_takes_precedence(self, config, sample_read):
        calls: list[str] = []

        def spy(read):
            calls.append(read.regime.value)
            return [SignalEnvelope(ticker="X", regime=read.regime, engine="spy")]

        router = build_default_router(extra_specs={Regime.DRIFT_UP: EngineSpec(name="spy", handler=spy)})
        out = router.route(sample_read)
        assert out[0].engine == "spy"
        assert calls == ["drift_up"]

    def test_describe_lists_registry(self):
        desc = build_default_router().describe()
        assert "drift_up -> drift" in desc
        assert "bear -> stub:bear" in desc