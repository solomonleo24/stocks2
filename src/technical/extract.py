from typing import Optional

import numpy as np
import yfinance as yf


class YFinanceExtractor:
    """Extract daily historical stock data from Yahoo Finance."""

    def __init__(self, ticker: str, period: Optional[str] = None):
        """
        Args:
            ticker: Stock ticker symbol (e.g. "AAPL").
            period: YFinance period string, e.g. "1mo", "3mo", "1y", "5y", "max".
        """
        self.ticker = ticker
        self.period = period
        self.raw_stock_data: dict = {}

    def extract(self) -> dict:
        """Pull daily OHLCV data, calculate volatility, and store in raw_stock_data."""
        ticker_obj = yf.Ticker(self.ticker)
        hist = ticker_obj.history(period=self.period, interval="1d")

        if hist.empty:
            raise ValueError(
                f"No data returned for ticker '{self.ticker}' (period={self.period})"
            )

        self.raw_stock_data = {
            "ticker": self.ticker,
            "period": self.period,
            "ohlcv": hist,
            "close_prices": hist["Close"].values,
            "volume": hist["Volume"].values,
            "daily_returns": np.diff(hist["Close"].values) / hist["Close"].values[:-1],
            "annualized_volatility": float(hist["Close"].pct_change().std() * np.sqrt(252)),
            "metadata": self._get_metadata(ticker_obj),
        }

        return self.raw_stock_data

    @staticmethod
    def _get_metadata(ticker_obj: yf.Ticker) -> dict:
        """Extract useful metadata from the Ticker object."""
        info = ticker_obj.info or {}
        return {
            "name": info.get("longName"),
            "symbol": info.get("symbol"),
            "sector": info.get("sector"),
            "industry": info.get("industry"),
            "market_cap": info.get("marketCap"),
            "currency": info.get("currency"),
            "exchange": info.get("exchange"),
        }
