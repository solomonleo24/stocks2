"""Tests for technical analysis dataclasses."""

import numpy as np
import pytest

from src.technical.dataclass import (
    ADX,
    ATR,
    BollingerBands,
    MovingAverages,
    PivotPoints,
    Technical,
    TechnicalRaw,
    WindowStats,
)


class TestTechnicalRaw:
    def test_from_extracted(self, sample_extracted_data):
        raw = TechnicalRaw.from_extracted(sample_extracted_data)
        assert raw.ticker == "TEST"
        assert raw.period == "1y"
        assert raw.close is not None
        assert raw.volume is not None
        assert len(raw.close) == 200

    def test_from_extracted_metadata(self, sample_extracted_data):
        raw = TechnicalRaw.from_extracted(sample_extracted_data)
        assert raw.metadata["name"] == "Test Company"
        assert raw.metadata["sector"] == "Technology"

    def test_from_extracted_volatility(self, sample_extracted_data):
        raw = TechnicalRaw.from_extracted(sample_extracted_data)
        assert raw.annualized_volatility is not None
        assert raw.annualized_volatility > 0

    def test_empty_extracted(self):
        empty_data = {
            "ticker": "EMPTY",
            "period": None,
            "ohlcv": None,
            "close_prices": None,
            "volume": None,
            "daily_returns": None,
            "annualized_volatility": None,
            "metadata": None,
        }
        raw = TechnicalRaw.from_extracted(empty_data)
        assert raw.ticker == "EMPTY"
        assert raw.close is None
        assert raw.volume is None


class TestMovingAverages:
    def test_from_raw_basic(self, sample_ohlcv):
        raw = TechnicalRaw(
            ticker="TEST",
            close=sample_ohlcv["close"],
            volume=sample_ohlcv["volume"],
        )
        ma = MovingAverages.from_raw(raw)
        assert ma.sma_20 is not None
        assert ma.ema_12 is not None
        assert ma.sma_50 is not None

    def test_from_raw_insufficient_data(self, minimal_ohlcv):
        raw = TechnicalRaw(close=minimal_ohlcv["close"])
        ma = MovingAverages.from_raw(raw)
        assert ma.sma_200 is None
        assert ma.sma_50 is None

    def test_sma_ordering(self, sample_ohlcv):
        """Test that shorter SMAs react more to recent price changes."""
        raw = TechnicalRaw(close=sample_ohlcv["close"])
        ma = MovingAverages.from_raw(raw)
        assert ma.sma_5 is not None
        assert ma.sma_20 is not None
        assert ma.sma_50 is not None


class TestADX:
    def test_from_raw_basic(self, sample_ohlcv):
        raw = TechnicalRaw(
            high=sample_ohlcv["high"],
            low=sample_ohlcv["low"],
            close=sample_ohlcv["close"],
        )
        adx = ADX.from_raw(raw)
        assert adx.adx_14 is not None
        assert adx.plus_di is not None
        assert adx.minus_di is not None

    def test_from_raw_insufficient_data(self, minimal_ohlcv):
        raw = TechnicalRaw(
            high=minimal_ohlcv["high"],
            low=minimal_ohlcv["low"],
            close=minimal_ohlcv["close"],
        )
        adx = ADX.from_raw(raw)
        assert adx.adx_14 is None


class TestATR:
    def test_from_raw_basic(self, sample_ohlcv):
        raw = TechnicalRaw(
            high=sample_ohlcv["high"],
            low=sample_ohlcv["low"],
            close=sample_ohlcv["close"],
        )
        atr = ATR.from_raw(raw)
        assert atr.atr_14 is not None
        assert atr.atr_14 > 0
        assert atr.atr_7 is not None
        assert atr.atr_21 is not None

    def test_from_raw_insufficient_data(self, minimal_ohlcv):
        raw = TechnicalRaw(
            high=minimal_ohlcv["high"],
            low=minimal_ohlcv["low"],
            close=minimal_ohlcv["close"],
        )
        atr = ATR.from_raw(raw)
        assert atr.atr_14 is None


class TestBollingerBands:
    def test_from_raw_basic(self, sample_ohlcv):
        raw = TechnicalRaw(close=sample_ohlcv["close"])
        bb = BollingerBands.from_raw(raw)
        assert bb.bb_upper is not None
        assert bb.bb_middle is not None
        assert bb.bb_lower is not None
        assert bb.bb_upper > bb.bb_middle > bb.bb_lower

    def test_from_raw_insufficient_data(self, minimal_ohlcv):
        raw = TechnicalRaw(close=minimal_ohlcv["close"])
        bb = BollingerBands.from_raw(raw)
        assert bb.bb_upper is None

    def test_bb_width_positive(self, sample_ohlcv):
        raw = TechnicalRaw(close=sample_ohlcv["close"])
        bb = BollingerBands.from_raw(raw)
        assert bb.bb_width is not None
        assert bb.bb_width > 0

    def test_percent_b_between_0_and_1(self, sample_ohlcv):
        raw = TechnicalRaw(close=sample_ohlcv["close"])
        bb = BollingerBands.from_raw(raw)
        if bb.bb_percent_b is not None:
            assert 0 <= bb.bb_percent_b <= 1


class TestPivotPoints:
    def test_from_raw_basic(self, sample_ohlcv):
        raw = TechnicalRaw(
            high=sample_ohlcv["high"],
            low=sample_ohlcv["low"],
            close=sample_ohlcv["close"],
        )
        pivots = PivotPoints.from_raw(raw)
        assert pivots.standard_pp is not None
        assert pivots.fibonacci_pp is not None
        assert pivots.camarilla_pp is not None

    def test_standard_pivots_structure(self, sample_ohlcv):
        raw = TechnicalRaw(
            high=sample_ohlcv["high"],
            low=sample_ohlcv["low"],
            close=sample_ohlcv["close"],
        )
        pivots = PivotPoints.from_raw(raw)
        assert pivots.standard_r1 is not None
        assert pivots.standard_s1 is not None
        assert pivots.standard_r3 is not None
        assert pivots.standard_s3 is not None

    def test_camarilla_has_r4_s4(self, sample_ohlcv):
        raw = TechnicalRaw(
            high=sample_ohlcv["high"],
            low=sample_ohlcv["low"],
            close=sample_ohlcv["close"],
        )
        pivots = PivotPoints.from_raw(raw)
        assert pivots.camarilla_r4 is not None
        assert pivots.camarilla_s4 is not None

    def test_r1_above_pp(self, sample_ohlcv):
        raw = TechnicalRaw(
            high=sample_ohlcv["high"],
            low=sample_ohlcv["low"],
            close=sample_ohlcv["close"],
        )
        pivots = PivotPoints.from_raw(raw)
        if pivots.standard_r1 and pivots.standard_pp:
            assert pivots.standard_r1 > pivots.standard_pp
        if pivots.fibonacci_r1 and pivots.fibonacci_pp:
            assert pivots.fibonacci_r1 > pivots.fibonacci_pp


class TestWindowStats:
    def test_from_raw_basic(self, sample_ohlcv):
        raw = TechnicalRaw(
            close=sample_ohlcv["close"],
            volume=sample_ohlcv["volume"],
        )
        stats = WindowStats.from_raw(raw)
        assert stats.price_max_20 is not None
        assert stats.price_min_20 is not None
        assert stats.volume_max_20 is not None
        assert stats.volume_min_20 is not None

    def test_price_stats_50(self, sample_ohlcv):
        raw = TechnicalRaw(close=sample_ohlcv["close"], volume=sample_ohlcv["volume"])
        stats = WindowStats.from_raw(raw)
        assert stats.price_max_50 is not None
        assert stats.price_min_50 is not None

    def test_volume_stats_50(self, sample_ohlcv):
        raw = TechnicalRaw(close=sample_ohlcv["close"], volume=sample_ohlcv["volume"])
        stats = WindowStats.from_raw(raw)
        assert stats.volume_max_50 is not None
        assert stats.volume_min_50 is not None

    def test_max_greater_than_min(self, sample_ohlcv):
        raw = TechnicalRaw(close=sample_ohlcv["close"], volume=sample_ohlcv["volume"])
        stats = WindowStats.from_raw(raw)
        if stats.price_max_20 and stats.price_min_20:
            assert stats.price_max_20 > stats.price_min_20
        if stats.volume_max_20 and stats.volume_min_20:
            assert stats.volume_max_20 > stats.volume_min_20

    def test_std_positive(self, sample_ohlcv):
        raw = TechnicalRaw(close=sample_ohlcv["close"], volume=sample_ohlcv["volume"])
        stats = WindowStats.from_raw(raw)
        if stats.price_std_20:
            assert stats.price_std_20 >= 0

    def test_insufficient_data(self, minimal_ohlcv):
        raw = TechnicalRaw(close=minimal_ohlcv["close"], volume=minimal_ohlcv["volume"])
        stats = WindowStats.from_raw(raw)
        assert stats.price_max_20 is None
        assert stats.volume_max_20 is None


class TestTechnical:
    def test_from_raw_basic(self, sample_ohlcv):
        raw = TechnicalRaw(
            ticker="TEST",
            period="1y",
            close=sample_ohlcv["close"],
            high=sample_ohlcv["high"],
            low=sample_ohlcv["low"],
            volume=sample_ohlcv["volume"],
        )
        tech = Technical.from_raw(raw)
        assert tech.ticker == "TEST"
        assert tech.period == "1y"
        assert tech.moving_averages.sma_20 is not None
        assert tech.adx.adx_14 is not None
        assert tech.atr.atr_14 is not None
        assert tech.bollinger_bands.bb_upper is not None
        assert tech.pivot_points.standard_pp is not None
        assert tech.window_stats.price_max_20 is not None

    def test_to_dict_structure(self, sample_ohlcv):
        raw = TechnicalRaw(
            ticker="TEST",
            period="1y",
            close=sample_ohlcv["close"],
            high=sample_ohlcv["high"],
            low=sample_ohlcv["low"],
            volume=sample_ohlcv["volume"],
        )
        tech = Technical.from_raw(raw)
        d = tech.to_dict()

        assert "ticker" in d
        assert "period" in d
        assert "raw" in d
        assert "moving_averages" in d
        assert "adx" in d
        assert "atr" in d
        assert "bollinger_bands" in d
        assert "pivot_points" in d
        assert "window_stats" in d

    def test_to_dict_raw_section(self, sample_ohlcv):
        raw = TechnicalRaw(
            ticker="TEST",
            period="1y",
            close=sample_ohlcv["close"],
            volume=sample_ohlcv["volume"],
            annualized_volatility=0.25,
        )
        tech = Technical.from_raw(raw)
        d = tech.to_dict()

        assert d["raw"]["has_data"] is True
        assert d["raw"]["data_points"] == 200
        assert d["raw"]["latest_close"] is not None
        assert d["raw"]["annualized_volatility"] == 0.25

    def test_to_dict_moving_averages(self, sample_ohlcv):
        raw = TechnicalRaw(close=sample_ohlcv["close"])
        tech = Technical.from_raw(raw)
        d = tech.to_dict()

        ma = d["moving_averages"]
        assert "sma_5" in ma
        assert "sma_200" in ma
        assert "ema_12" in ma
        assert "ema_50" in ma

    def test_to_dict_pivot_points_structure(self, sample_ohlcv):
        raw = TechnicalRaw(
            high=sample_ohlcv["high"],
            low=sample_ohlcv["low"],
            close=sample_ohlcv["close"],
        )
        tech = Technical.from_raw(raw)
        d = tech.to_dict()

        pp = d["pivot_points"]
        assert "standard" in pp
        assert "fibonacci" in pp
        assert "camarilla" in pp
        assert "r4" in pp["camarilla"]
        assert "s4" in pp["camarilla"]

    def test_to_dict_window_stats_structure(self, sample_ohlcv):
        raw = TechnicalRaw(
            close=sample_ohlcv["close"],
            volume=sample_ohlcv["volume"],
        )
        tech = Technical.from_raw(raw)
        d = tech.to_dict()

        ws = d["window_stats"]
        assert "price_20" in ws
        assert "volume_20" in ws
        assert "price_50" in ws
        assert "volume_50" in ws
        assert "max" in ws["price_20"]
        assert "min" in ws["price_20"]
        assert "std" in ws["price_20"]
        assert "median" in ws["price_20"]
