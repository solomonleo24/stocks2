"""Tests for the window permutation API (generalized annual harness)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.signals.base import BaseStrategy
from src.validation.annual import (
    LOOKBACK_YEARS,
    build_permutation_frame,
    observed_window_frame,
    pool_returns_before,
    resolve_lookback_years,
    warmup_window,
    window_bounds,
    window_metrics,
)
from src.validation.permutation import StrategySpec


def _frame(n_years: int = 12, seed: int = 0) -> pd.DataFrame:
    """Deterministic multi-year daily frame ending mid-2026.

    Args:
        n_years: Years of business-day bars.
        seed: RNG seed for noise.

    Returns:
        OHLCV frame indexed 2014-01-01 onward.
    """
    rng = np.random.default_rng(seed)
    n = n_years * 252
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.015, n)))
    index = pd.bdate_range("2014-01-01", periods=n)
    return pd.DataFrame(
        {
            "Open": close,
            "High": close * 1.01,
            "Low": close * 0.99,
            "Close": close,
            "Volume": np.zeros(n),
        },
        index=index,
    )


class _DeclaredLookback(BaseStrategy):
    """Minimal strategy declaring a required lookback."""

    @property
    def strategy_id(self) -> str:
        return "declared"

    @property
    def required_lookback_years(self) -> float:
        return 3.0

    def fit(self, technical) -> None:  # pragma: no cover
        pass

    def predict(self, price: float):  # pragma: no cover
        pass


class _UndeclaredLookback(BaseStrategy):
    """Minimal strategy with no declared lookback (base default None)."""

    @property
    def strategy_id(self) -> str:
        return "undeclared"

    def fit(self, technical) -> None:  # pragma: no cover
        pass

    def predict(self, price: float):  # pragma: no cover
        pass


class TestWindowBounds:
    def test_parses_strings(self):
        day0, day1 = window_bounds("2025-01-01", "2026-06-01")
        assert day0 == pd.Timestamp("2025-01-01")
        assert day1 == pd.Timestamp("2026-06-01")

    def test_open_ended(self):
        day0, day1 = window_bounds("2025-01-01")
        assert day0 == pd.Timestamp("2025-01-01")
        assert day1 is None

    def test_end_before_start_raises(self):
        with pytest.raises(ValueError):
            window_bounds("2026-01-01", "2025-01-01")


class TestResolveLookback:
    def test_override_wins(self):
        spec = StrategySpec(cls=_DeclaredLookback, params={})
        assert resolve_lookback_years(spec, override=7) == 7

    def test_strategy_declaration(self):
        spec = StrategySpec(cls=_DeclaredLookback, params={})
        assert resolve_lookback_years(spec) == 3

    def test_falls_back_to_default(self):
        spec = StrategySpec(cls=_UndeclaredLookback, params={})
        assert resolve_lookback_years(spec) == LOOKBACK_YEARS

    def test_frozen_v5_config_declares_window(self):
        from src.signals.log_regression_bands import LogRegressionBandsStrategy

        spec = StrategySpec(
            cls=LogRegressionBandsStrategy,
            params=dict(window_years=5.0),
        )
        assert resolve_lookback_years(spec) == 5


class TestWindowSlicing:
    def test_warmup_window(self):
        frame = _frame()
        day0, _ = window_bounds("2025-01-01")
        warm = warmup_window(frame, day0, lookback_years=10)
        assert warm.index.min() >= pd.Timestamp("2015-01-01")
        assert warm.index.max() < pd.Timestamp("2025-01-01")

    def test_observed_window_frame_spans_warmup_plus_window(self):
        frame = _frame()
        day0, day1 = window_bounds("2025-01-01", "2026-06-01")
        obs = observed_window_frame(frame, day0, day1, lookback_years=10)
        assert obs.index.min() >= pd.Timestamp("2015-01-01")
        assert obs.index.max() < pd.Timestamp("2026-06-01")

    def test_pool_excludes_window(self):
        frame = _frame()
        day0, _ = window_bounds("2025-01-01")
        pool = pool_returns_before(frame, day0)
        pre = frame[frame.index < day0]
        assert len(pool) == len(pre) - 1


class TestWindowPermutationFrame:
    def test_real_index_is_reused(self):
        """With an explicit index, synthetic dates match the real calendar."""
        frame = _frame()
        day0, day1 = window_bounds("2025-01-01", "2026-06-01")
        warm = warmup_window(frame, day0, 10)
        pool = pool_returns_before(frame, day0)
        real_window = frame[(frame.index >= day0) & (frame.index < day1)]
        hybrid = build_permutation_frame(
            warm, pool, day0, len(real_window), block_size=20, seed=7,
            index=real_window.index,
        )
        assert len(hybrid) == len(warm) + len(real_window)
        synth_part = hybrid.iloc[len(warm):]
        pd.testing.assert_index_equal(synth_part.index, real_window.index)

    def test_legacy_year_int_still_works(self):
        """The int-year signature (annual protocol) remains supported."""
        frame = _frame()
        warm = warmup_window(frame, pd.Timestamp("2025-01-01"), 10)
        pool = pool_returns_before(frame, pd.Timestamp("2025-01-01"))
        hybrid = build_permutation_frame(warm, pool, 2025, 250, 20, seed=7)
        assert len(hybrid) == len(warm) + 250
        synth_part = hybrid.iloc[len(warm):]
        assert synth_part.index.min() >= pd.Timestamp("2025-01-01")

    def test_seed_reproducibility(self):
        frame = _frame()
        day0, day1 = window_bounds("2025-01-01", "2026-06-01")
        warm = warmup_window(frame, day0, 10)
        pool = pool_returns_before(frame, day0)
        real_window = frame[(frame.index >= day0) & (frame.index < day1)]
        a = build_permutation_frame(
            warm, pool, day0, len(real_window), 20, seed=7,
            index=real_window.index,
        )
        b = build_permutation_frame(
            warm, pool, day0, len(real_window), 20, seed=7,
            index=real_window.index,
        )
        c = build_permutation_frame(
            warm, pool, day0, len(real_window), 20, seed=8,
            index=real_window.index,
        )
        pd.testing.assert_frame_equal(a, b)
        assert not a["Close"].equals(c["Close"])

    def test_zero_drift_mode(self):
        """drift_mode='zero' produces a valid, different path."""
        frame = _frame()
        day0, _ = window_bounds("2025-01-01")
        warm = warmup_window(frame, day0, 10)
        pool = pool_returns_before(frame, day0)
        hybrid = build_permutation_frame(
            warm, pool, day0, 250, 20, seed=3, drift_mode="zero"
        )
        assert (hybrid["Close"] > 0).all()
        assert np.isfinite(hybrid[["Open", "High", "Low", "Close"]].to_numpy()).all()


class TestWindowMetrics:
    def _result_with_trades(self):
        class FakeResult:
            def __init__(self):
                self.trades = pd.DataFrame(
                    {
                        "entry_time": pd.to_datetime(
                            ["2024-06-01", "2025-03-01", "2025-11-01", "2026-07-01"]
                        ),
                        "exit_time": pd.to_datetime(
                            ["2024-07-01", "2025-04-01", "2025-12-01", "2026-08-01"]
                        ),
                        "pl": [100.0, 200.0, -50.0, 300.0],
                    }
                )
                self.equity_curve = pd.Series(
                    [1.0, 2.0, 1.5], index=pd.date_range("2024-01-01", periods=3)
                )

        return FakeResult()

    def test_filters_to_window(self):
        """Only trades entered within [day0, day1) are counted."""
        day0, day1 = window_bounds("2025-01-01", "2026-01-01")
        ym = window_metrics(self._result_with_trades(), day0, day1)
        assert ym.n_trades == 2
        # PF = 200 / 50 = 4.0
        assert ym.profit_factor == pytest.approx(4.0)
        assert ym.expectancy == pytest.approx(75.0)

    def test_open_window_includes_later_entries(self):
        """A window ending 2026-08-01 captures the 2026-07 entry."""
        day0, day1 = window_bounds("2025-01-01", "2026-08-01")
        ym = window_metrics(self._result_with_trades(), day0, day1)
        assert ym.n_trades == 3