"""Unit tests for technical calculation functions."""

import numpy as np
import pytest

from src.technical.calculations import (
    calc_adx,
    calc_atr,
    calc_bollinger_bands,
    calc_ema,
    calc_pivot_points,
    calc_sma,
    calc_window_stats,
)
from src.technical.dataclass import TechnicalRaw


class TestSMA:
    def test_sma_20(self, sample_ohlcv):
        tech = TechnicalRaw(close=sample_ohlcv["close"])
        result = calc_sma(tech, 20)
        assert result is not None
        assert isinstance(result, float)

    def test_sma_5(self, sample_ohlcv):
        tech = TechnicalRaw(close=sample_ohlcv["close"])
        result = calc_sma(tech, 5)
        assert result is not None

    def test_sma_insufficient_data(self, minimal_ohlcv):
        tech = TechnicalRaw(close=minimal_ohlcv["close"])
        result = calc_sma(tech, 20)
        assert result is None

    def test_sma_none_close(self):
        tech = TechnicalRaw(close=None)
        result = calc_sma(tech, 20)
        assert result is None

    def test_sma_returns_latest_value(self, sample_ohlcv):
        tech = TechnicalRaw(close=sample_ohlcv["close"])
        result = calc_sma(tech, 20)
        close_series = np.array(sample_ohlcv["close"])
        expected = float(np.mean(close_series[-20:]))
        assert abs(result - expected) < 0.01


class TestEMA:
    def test_ema_12(self, sample_ohlcv):
        tech = TechnicalRaw(close=sample_ohlcv["close"])
        result = calc_ema(tech, 12)
        assert result is not None
        assert isinstance(result, float)

    def test_ema_5(self, sample_ohlcv):
        tech = TechnicalRaw(close=sample_ohlcv["close"])
        result = calc_ema(tech, 5)
        assert result is not None

    def test_ema_insufficient_data(self, minimal_ohlcv):
        tech = TechnicalRaw(close=minimal_ohlcv["close"])
        result = calc_ema(tech, 20)
        assert result is None

    def test_ema_none_close(self):
        tech = TechnicalRaw(close=None)
        result = calc_ema(tech, 12)
        assert result is None


class TestADX:
    def test_adx_14(self, sample_ohlcv):
        tech = TechnicalRaw(
            high=sample_ohlcv["high"],
            low=sample_ohlcv["low"],
            close=sample_ohlcv["close"],
        )
        result = calc_adx(tech, 14)
        assert result is not None
        assert len(result) == 3
        adx, plus_di, minus_di = result
        assert 0 <= adx <= 100
        assert 0 <= plus_di <= 100
        assert 0 <= minus_di <= 100

    def test_adx_insufficient_data(self, minimal_ohlcv):
        tech = TechnicalRaw(
            high=minimal_ohlcv["high"],
            low=minimal_ohlcv["low"],
            close=minimal_ohlcv["close"],
        )
        result = calc_adx(tech, 14)
        assert result is None

    def test_adx_missing_fields(self):
        tech = TechnicalRaw(high=None, low=np.array([1.0]), close=np.array([1.0]))
        result = calc_adx(tech, 14)
        assert result is None


class TestATR:
    def test_atr_14(self, sample_ohlcv):
        tech = TechnicalRaw(
            high=sample_ohlcv["high"],
            low=sample_ohlcv["low"],
            close=sample_ohlcv["close"],
        )
        result = calc_atr(tech, 14)
        assert result is not None
        assert result > 0

    def test_atr_7(self, sample_ohlcv):
        tech = TechnicalRaw(
            high=sample_ohlcv["high"],
            low=sample_ohlcv["low"],
            close=sample_ohlcv["close"],
        )
        result = calc_atr(tech, 7)
        assert result is not None

    def test_atr_21(self, sample_ohlcv):
        tech = TechnicalRaw(
            high=sample_ohlcv["high"],
            low=sample_ohlcv["low"],
            close=sample_ohlcv["close"],
        )
        result = calc_atr(tech, 21)
        assert result is not None

    def test_atr_insufficient_data(self, minimal_ohlcv):
        tech = TechnicalRaw(
            high=minimal_ohlcv["high"],
            low=minimal_ohlcv["low"],
            close=minimal_ohlcv["close"],
        )
        result = calc_atr(tech, 14)
        assert result is None

    def test_atr_missing_fields(self):
        tech = TechnicalRaw(high=None, low=np.array([1.0]), close=np.array([1.0]))
        result = calc_atr(tech, 14)
        assert result is None


class TestBollingerBands:
    def test_bb_20(self, sample_ohlcv):
        tech = TechnicalRaw(close=sample_ohlcv["close"])
        result = calc_bollinger_bands(tech, 20, 2.0)
        assert result is not None
        upper, middle, lower = result
        assert upper > middle > lower

    def test_bb_insufficient_data(self, minimal_ohlcv):
        tech = TechnicalRaw(close=minimal_ohlcv["close"])
        result = calc_bollinger_bands(tech, 20, 2.0)
        assert result is None

    def test_bb_none_close(self):
        tech = TechnicalRaw(close=None)
        result = calc_bollinger_bands(tech, 20, 2.0)
        assert result is None

    def test_bb_custom_periods(self, sample_ohlcv):
        tech = TechnicalRaw(close=sample_ohlcv["close"])
        result_10 = calc_bollinger_bands(tech, 10, 2.0)
        result_50 = calc_bollinger_bands(tech, 50, 2.0)
        assert result_10 is not None
        assert result_50 is not None

    def test_bb_different_std(self, sample_ohlcv):
        tech = TechnicalRaw(close=sample_ohlcv["close"])
        result_1 = calc_bollinger_bands(tech, 20, 1.0)
        result_2 = calc_bollinger_bands(tech, 20, 2.0)
        assert result_1 is not None and result_2 is not None
        upper_1, mid_1, lower_1 = result_1
        upper_2, mid_2, lower_2 = result_2
        assert (upper_1 - mid_1) < (upper_2 - mid_2)


class TestPivotPoints:
    def test_standard_pivots(self, sample_ohlcv):
        tech = TechnicalRaw(
            high=sample_ohlcv["high"],
            low=sample_ohlcv["low"],
            close=sample_ohlcv["close"],
        )
        standard, fibonacci, camarilla = calc_pivot_points(tech)
        assert standard is not None
        assert "pp" in standard
        assert "r1" in standard
        assert "s1" in standard

    def test_fibonacci_pivots(self, sample_ohlcv):
        tech = TechnicalRaw(
            high=sample_ohlcv["high"],
            low=sample_ohlcv["low"],
            close=sample_ohlcv["close"],
        )
        standard, fibonacci, camarilla = calc_pivot_points(tech)
        assert fibonacci is not None
        assert "pp" in fibonacci
        assert "r1" in fibonacci
        assert "s1" in fibonacci

    def test_camarilla_pivots(self, sample_ohlcv):
        tech = TechnicalRaw(
            high=sample_ohlcv["high"],
            low=sample_ohlcv["low"],
            close=sample_ohlcv["close"],
        )
        standard, fibonacci, camarilla = calc_pivot_points(tech)
        assert camarilla is not None
        assert "r4" in camarilla
        assert "s4" in camarilla

    def test_pivot_points_none_data(self):
        tech = TechnicalRaw(high=None, low=None, close=None)
        standard, fibonacci, camarilla = calc_pivot_points(tech)
        assert standard is None
        assert fibonacci is None
        assert camarilla is None

    def test_standard_pivot_formula(self):
        tech = TechnicalRaw(
            high=np.array([110.0]),
            low=np.array([90.0]),
            close=np.array([100.0]),
        )
        standard, _, _ = calc_pivot_points(tech)
        pp = (110 + 90 + 100) / 3
        assert abs(standard["pp"] - pp) < 0.01
        assert standard["r1"] == 2 * pp - 90
        assert standard["s1"] == 2 * pp - 110


class TestWindowStats:
    def test_window_stats_close(self, sample_ohlcv):
        tech = TechnicalRaw(close=sample_ohlcv["close"])
        result = calc_window_stats(tech, "close", 20)
        assert result is not None
        assert "max" in result
        assert "min" in result
        assert "std" in result
        assert "median" in result

    def test_window_stats_volume(self, sample_ohlcv):
        tech = TechnicalRaw(volume=sample_ohlcv["volume"])
        result = calc_window_stats(tech, "volume", 20)
        assert result is not None
        assert result["max"] > 0
        assert result["min"] > 0

    def test_window_stats_50(self, sample_ohlcv):
        tech = TechnicalRaw(close=sample_ohlcv["close"])
        result = calc_window_stats(tech, "close", 50)
        assert result is not None

    def test_window_stats_insufficient_data(self, minimal_ohlcv):
        tech = TechnicalRaw(close=minimal_ohlcv["close"])
        result = calc_window_stats(tech, "close", 20)
        assert result is None

    def test_window_stats_invalid_field(self, sample_ohlcv):
        tech = TechnicalRaw(close=sample_ohlcv["close"])
        result = calc_window_stats(tech, "invalid", 20)
        assert result is None

    def test_window_stats_values_correct(self, sample_ohlcv):
        tech = TechnicalRaw(close=sample_ohlcv["close"])
        result = calc_window_stats(tech, "close", 20)
        close_window = sample_ohlcv["close"][-20:]
        assert abs(result["max"] - np.max(close_window)) < 0.01
        assert abs(result["min"] - np.min(close_window)) < 0.01
        assert abs(result["median"] - np.median(close_window)) < 0.01
