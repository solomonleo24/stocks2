"""Test fixtures for technical analysis tests."""

from typing import List

import numpy as np
import pytest


def _generate_ohlcv(
    n_days: int = 200,
    start_price: float = 100.0,
    volatility: float = 0.02,
) -> dict:
    """Generate synthetic OHLCV data for testing.

    Args:
        n_days: Number of trading days to generate
        start_price: Starting price
        volatility: Daily volatility

    Returns:
        Dictionary with OHLCV arrays
    """
    np.random.seed(42)
    returns = np.random.normal(0.0005, volatility, n_days)
    close = start_price * np.cumprod(1 + returns)

    high = close * (1 + np.abs(np.random.normal(0, 0.005, n_days)))
    low = close * (1 - np.abs(np.random.normal(0, 0.005, n_days)))
    open_price = close * (1 + np.random.normal(0, 0.003, n_days))
    volume = np.random.randint(1_000_000, 10_000_000, n_days).astype(float)

    daily_returns = np.diff(close) / close[:-1]

    return {
        "close": close,
        "high": high,
        "low": low,
        "open": open_price,
        "volume": volume,
        "daily_returns": daily_returns,
    }


@pytest.fixture
def sample_ohlcv() -> dict:
    """200 days of synthetic OHLCV data."""
    return _generate_ohlcv(200, start_price=150.0)


@pytest.fixture
def sample_extracted_data(sample_ohlcv: dict) -> dict:
    """Complete extracted data dict matching YFinanceExtractor output."""
    close = sample_ohlcv["close"]
    annualized_vol = float(np.std(sample_ohlcv["daily_returns"]) * np.sqrt(252))

    return {
        "ticker": "TEST",
        "period": "1y",
        "ohlcv": None,  # Not used in tests
        "close_prices": close,
        "volume": sample_ohlcv["volume"],
        "daily_returns": sample_ohlcv["daily_returns"],
        "annualized_volatility": annualized_vol,
        "metadata": {
            "name": "Test Company",
            "symbol": "TEST",
            "sector": "Technology",
        },
    }


@pytest.fixture
def small_ohlcv() -> dict:
    """Small dataset (30 days) for edge case testing."""
    return _generate_ohlcv(30, start_price=50.0)


@pytest.fixture
def minimal_ohlcv() -> dict:
    """Minimal dataset (5 days) for boundary testing."""
    return _generate_ohlcv(5, start_price=100.0)
