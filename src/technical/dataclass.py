from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class TechnicalRaw:
    """Raw OHLCV data extracted from Yahoo Finance for technical analysis."""

    ticker: Optional[str] = None
    period: Optional[str] = None
    dates: Optional[np.ndarray] = None
    open: Optional[np.ndarray] = None
    high: Optional[np.ndarray] = None
    low: Optional[np.ndarray] = None
    close: Optional[np.ndarray] = None
    volume: Optional[np.ndarray] = None
    daily_returns: Optional[np.ndarray] = None
    annualized_volatility: Optional[float] = None
    metadata: Optional[dict] = None

    @classmethod
    def from_storage(
        cls,
        storage: "TechnicalStorage",  # type: ignore[name-defined]
        ticker: str,
        period: Optional[str] = None,
        start_date: Optional[str] = None,
    ) -> "TechnicalRaw":
        """Create TechnicalRaw from SQLite storage.

        Loads OHLCV data for a ticker from the technical_data table.
        Computes derived fields (daily_returns, annualized_volatility) in memory.

        Args:
            storage: TechnicalStorage instance.
            ticker: Stock ticker symbol.
            period: Optional period hint for metadata.
            start_date: Optional filter — load rows on or after this date
                (YYYY-MM-DD). Earlier history is excluded.

        Returns:
            TechnicalRaw instance populated with OHLCV data.
        """
        rows = storage.query_range(ticker, start_date=start_date)
        if not rows:
            raise ValueError(f"No technical data found for ticker '{ticker}' in storage")

        # Drop incomplete rows (null OHLC — e.g. partial bars written before
        # the ingest guard existed) so derived math never sees None.
        complete = [r for r in rows
                    if r["open"] is not None and r["high"] is not None
                    and r["low"] is not None and r["close"] is not None]
        if len(complete) < len(rows):
            logger.warning("from_storage: dropped %d incomplete rows for %s",
                           len(rows) - len(complete), ticker)
        rows = complete
        if not rows:
            raise ValueError(
                f"No complete technical data found for ticker '{ticker}' in storage")

        dates = np.array([r["date"] for r in rows])
        open_ = np.array([r["open"] for r in rows])
        high = np.array([r["high"] for r in rows])
        low = np.array([r["low"] for r in rows])
        close = np.array([r["close"] for r in rows])
        volume = np.array([r["volume"] for r in rows])

        # Compute daily returns and volatility
        returns = np.diff(close) / close[:-1]
        annualized_vol = float(np.std(returns) * np.sqrt(252))

        # Use metadata from the first row (all rows have the same metadata)
        metadata = rows[0].get("metadata")

        return cls(
            ticker=ticker.upper(),
            period=period,
            dates=dates,
            open=open_,
            high=high,
            low=low,
            close=close,
            volume=volume,
            daily_returns=returns,
            annualized_volatility=annualized_vol,
            metadata=metadata,
        )

    @classmethod
    def from_extracted(cls, extracted_data: dict) -> "TechnicalRaw":
        """Create TechnicalRaw from YFinanceExtractor.extract() output.

        Args:
            extracted_data: Dictionary returned by YFinanceExtractor.extract()

        Returns:
            TechnicalRaw instance populated with OHLCV data
        """
        ohlcv = extracted_data.get("ohlcv")

        return cls(
            ticker=extracted_data.get("ticker"),
            period=extracted_data.get("period"),
            dates=ohlcv.index.values if ohlcv is not None and not ohlcv.empty else None,
            open=ohlcv["Open"].values if ohlcv is not None and "Open" in ohlcv.columns else None,
            high=ohlcv["High"].values if ohlcv is not None and "High" in ohlcv.columns else None,
            low=ohlcv["Low"].values if ohlcv is not None and "Low" in ohlcv.columns else None,
            close=extracted_data.get("close_prices"),
            volume=extracted_data.get("volume"),
            daily_returns=extracted_data.get("daily_returns"),
            annualized_volatility=extracted_data.get("annualized_volatility"),
            metadata=extracted_data.get("metadata"),
        )


@dataclass
class MovingAverages:
    """Simple and exponential moving average values."""

    sma_5: Optional[float] = None
    sma_10: Optional[float] = None
    sma_20: Optional[float] = None
    sma_50: Optional[float] = None
    sma_200: Optional[float] = None
    ema_5: Optional[float] = None
    ema_10: Optional[float] = None
    ema_12: Optional[float] = None
    ema_26: Optional[float] = None
    ema_50: Optional[float] = None

    @classmethod
    def from_raw(cls, raw: TechnicalRaw) -> "MovingAverages":
        """Calculate moving averages from raw technical data.

        Args:
            raw: TechnicalRaw instance with close prices

        Returns:
            MovingAverages instance with calculated values
        """
        from . import calculations as calc

        return cls(
            sma_5=calc.calc_sma(raw, 5),
            sma_10=calc.calc_sma(raw, 10),
            sma_20=calc.calc_sma(raw, 20),
            sma_50=calc.calc_sma(raw, 50),
            sma_200=calc.calc_sma(raw, 200),
            ema_5=calc.calc_ema(raw, 5),
            ema_10=calc.calc_ema(raw, 10),
            ema_12=calc.calc_ema(raw, 12),
            ema_26=calc.calc_ema(raw, 26),
            ema_50=calc.calc_ema(raw, 50),
        )


@dataclass
class ADX:
    """Average Directional Index (trend strength)."""

    adx_14: Optional[float] = None
    plus_di: Optional[float] = None
    minus_di: Optional[float] = None

    @classmethod
    def from_raw(cls, raw: TechnicalRaw) -> "ADX":
        """Calculate ADX from raw technical data.

        Args:
            raw: TechnicalRaw instance with OHLC data

        Returns:
            ADX instance with calculated values
        """
        from . import calculations as calc

        result = calc.calc_adx(raw, 14)
        return cls(
            adx_14=result[0] if result else None,
            plus_di=result[1] if result else None,
            minus_di=result[2] if result else None,
        )


@dataclass
class ATR:
    """Average True Range (volatility measure)."""

    atr_7: Optional[float] = None
    atr_14: Optional[float] = None
    atr_21: Optional[float] = None

    @classmethod
    def from_raw(cls, raw: TechnicalRaw) -> "ATR":
        """Calculate ATR from raw technical data.

        Args:
            raw: TechnicalRaw instance with OHLC data

        Returns:
            ATR instance with calculated values
        """
        from . import calculations as calc

        return cls(
            atr_7=calc.calc_atr(raw, 7),
            atr_14=calc.calc_atr(raw, 14),
            atr_21=calc.calc_atr(raw, 21),
        )


@dataclass
class BollingerBands:
    """Bollinger Bands values."""

    bb_upper: Optional[float] = None
    bb_middle: Optional[float] = None
    bb_lower: Optional[float] = None
    bb_width: Optional[float] = None
    bb_percent_b: Optional[float] = None

    @classmethod
    def from_raw(cls, raw: TechnicalRaw, period: int = 20, num_std: float = 2.0) -> "BollingerBands":
        """Calculate Bollinger Bands from raw technical data.

        Args:
            raw: TechnicalRaw instance with close prices
            period: Number of periods for the moving average
            num_std: Number of standard deviations for the bands

        Returns:
            BollingerBands instance with calculated values
        """
        from . import calculations as calc

        result = calc.calc_bollinger_bands(raw, period, num_std)
        if result is None:
            return cls()

        upper, middle, lower = result
        width = (upper - middle) / middle if middle and middle != 0 else None
        current_price = raw.close[-1] if raw.close is not None and len(raw.close) > 0 else None
        percent_b = (current_price - lower) / (upper - lower) if current_price is not None and upper != lower else None

        return cls(
            bb_upper=upper,
            bb_middle=middle,
            bb_lower=lower,
            bb_width=width,
            bb_percent_b=percent_b,
        )


@dataclass
class PivotPoints:
    """Pivot point calculations (standard, Fibonacci, Camarilla)."""

    standard_pp: Optional[float] = None
    standard_r1: Optional[float] = None
    standard_s1: Optional[float] = None
    standard_r2: Optional[float] = None
    standard_s2: Optional[float] = None
    standard_r3: Optional[float] = None
    standard_s3: Optional[float] = None

    fibonacci_pp: Optional[float] = None
    fibonacci_r1: Optional[float] = None
    fibonacci_s1: Optional[float] = None
    fibonacci_r2: Optional[float] = None
    fibonacci_s2: Optional[float] = None
    fibonacci_r3: Optional[float] = None
    fibonacci_s3: Optional[float] = None

    camarilla_pp: Optional[float] = None
    camarilla_r1: Optional[float] = None
    camarilla_s1: Optional[float] = None
    camarilla_r2: Optional[float] = None
    camarilla_s2: Optional[float] = None
    camarilla_r3: Optional[float] = None
    camarilla_s3: Optional[float] = None
    camarilla_r4: Optional[float] = None
    camarilla_s4: Optional[float] = None

    @classmethod
    def from_raw(cls, raw: TechnicalRaw) -> "PivotPoints":
        """Calculate pivot points from raw technical data.

        Uses the most recent high, low, and close values.

        Args:
            raw: TechnicalRaw instance with OHLC data

        Returns:
            PivotPoints instance with calculated values
        """
        from . import calculations as calc

        standard, fibonacci, camarilla = calc.calc_pivot_points(raw)
        return cls(
            standard_pp=standard.get("pp") if standard else None,
            standard_r1=standard.get("r1") if standard else None,
            standard_s1=standard.get("s1") if standard else None,
            standard_r2=standard.get("r2") if standard else None,
            standard_s2=standard.get("s2") if standard else None,
            standard_r3=standard.get("r3") if standard else None,
            standard_s3=standard.get("s3") if standard else None,
            fibonacci_pp=fibonacci.get("pp") if fibonacci else None,
            fibonacci_r1=fibonacci.get("r1") if fibonacci else None,
            fibonacci_s1=fibonacci.get("s1") if fibonacci else None,
            fibonacci_r2=fibonacci.get("r2") if fibonacci else None,
            fibonacci_s2=fibonacci.get("s2") if fibonacci else None,
            fibonacci_r3=fibonacci.get("r3") if fibonacci else None,
            fibonacci_s3=fibonacci.get("s3") if fibonacci else None,
            camarilla_pp=camarilla.get("pp") if camarilla else None,
            camarilla_r1=camarilla.get("r1") if camarilla else None,
            camarilla_s1=camarilla.get("s1") if camarilla else None,
            camarilla_r2=camarilla.get("r2") if camarilla else None,
            camarilla_s2=camarilla.get("s2") if camarilla else None,
            camarilla_r3=camarilla.get("r3") if camarilla else None,
            camarilla_s3=camarilla.get("s3") if camarilla else None,
            camarilla_r4=camarilla.get("r4") if camarilla else None,
            camarilla_s4=camarilla.get("s4") if camarilla else None,
        )


@dataclass
class WindowStats:
    """Statistical measures over a rolling window for price and volume."""

    price_max_20: Optional[float] = None
    price_min_20: Optional[float] = None
    price_std_20: Optional[float] = None
    price_median_20: Optional[float] = None

    volume_max_20: Optional[float] = None
    volume_min_20: Optional[float] = None
    volume_std_20: Optional[float] = None
    volume_median_20: Optional[float] = None

    price_max_50: Optional[float] = None
    price_min_50: Optional[float] = None
    price_std_50: Optional[float] = None
    price_median_50: Optional[float] = None

    volume_max_50: Optional[float] = None
    volume_min_50: Optional[float] = None
    volume_std_50: Optional[float] = None
    volume_median_50: Optional[float] = None

    @classmethod
    def from_raw(cls, raw: TechnicalRaw) -> "WindowStats":
        """Calculate window statistics from raw technical data.

        Args:
            raw: TechnicalRaw instance with close and volume data

        Returns:
            WindowStats instance with calculated values
        """
        from . import calculations as calc

        price_20 = calc.calc_window_stats(raw, "close", 20)
        volume_20 = calc.calc_window_stats(raw, "volume", 20)
        price_50 = calc.calc_window_stats(raw, "close", 50)
        volume_50 = calc.calc_window_stats(raw, "volume", 50)

        return cls(
            price_max_20=price_20.get("max") if price_20 else None,
            price_min_20=price_20.get("min") if price_20 else None,
            price_std_20=price_20.get("std") if price_20 else None,
            price_median_20=price_20.get("median") if price_20 else None,
            volume_max_20=volume_20.get("max") if volume_20 else None,
            volume_min_20=volume_20.get("min") if volume_20 else None,
            volume_std_20=volume_20.get("std") if volume_20 else None,
            volume_median_20=volume_20.get("median") if volume_20 else None,
            price_max_50=price_50.get("max") if price_50 else None,
            price_min_50=price_50.get("min") if price_50 else None,
            price_std_50=price_50.get("std") if price_50 else None,
            price_median_50=price_50.get("median") if price_50 else None,
            volume_max_50=volume_50.get("max") if volume_50 else None,
            volume_min_50=volume_50.get("min") if volume_50 else None,
            volume_std_50=volume_50.get("std") if volume_50 else None,
            volume_median_50=volume_50.get("median") if volume_50 else None,
        )


@dataclass
class RealizedVol:
    """Annualized realized volatility over fixed lookbacks.

    All values are std(ddof=1) of simple daily returns over the last
    ``n`` returns, annualized by sqrt(252), expressed as decimals
    (0.15 = 15%). ``None`` when the series is too short.
    """

    rv_20: Optional[float] = None
    rv_60: Optional[float] = None

    @classmethod
    def from_raw(cls, raw: TechnicalRaw) -> "RealizedVol":
        """Calculate RV(20) and RV(60) from raw close prices.

        Args:
            raw: TechnicalRaw instance with close prices

        Returns:
            RealizedVol instance (fields None when data is too short)
        """
        from . import calculations as calc

        def _rv(n: int) -> Optional[float]:
            if raw.close is None or len(raw.close) < n + 1:
                return None
            try:
                return calc.calc_realized_vol(raw, n)
            except ValueError:
                return None

        return cls(rv_20=_rv(20), rv_60=_rv(60))


@dataclass
class Technical:
    """Complete technical analysis result from OHLCV data."""

    ticker: str
    raw: TechnicalRaw
    moving_averages: MovingAverages
    adx: ADX
    atr: ATR
    bollinger_bands: BollingerBands
    pivot_points: PivotPoints
    window_stats: WindowStats
    period: Optional[str] = None
    realized_vol: Optional[RealizedVol] = None
    ibs: Optional[float] = None
    options: Optional["OptionsSnapshot"] = None  # type: ignore[name-defined]

    @classmethod
    def from_raw(
        cls,
        raw: TechnicalRaw,
        options: Optional["OptionsSnapshot"] = None,  # type: ignore[name-defined]
    ) -> "Technical":
        """Create complete Technical analysis from raw data.

        Args:
            raw: TechnicalRaw instance with OHLCV data
            options: Optional options-chain snapshot to attach (IV stats
                and chains for strike selection). Stays None when no
                chain data is available.

        Returns:
            Technical instance with all calculated metrics
        """
        from . import calculations as calc

        return cls(
            ticker=raw.ticker or "",
            period=raw.period,
            raw=raw,
            moving_averages=MovingAverages.from_raw(raw),
            adx=ADX.from_raw(raw),
            atr=ATR.from_raw(raw),
            bollinger_bands=BollingerBands.from_raw(raw),
            pivot_points=PivotPoints.from_raw(raw),
            window_stats=WindowStats.from_raw(raw),
            realized_vol=RealizedVol.from_raw(raw),
            ibs=calc.calc_ibs(raw),
            options=options,
        )

    def to_dict(self) -> dict:
        """Return a structured dict of all technical metrics.

        Returns:
            Dict with sections: identifiers, raw, moving_averages, adx,
            atr, bollinger_bands, pivot_points, window_stats, realized_vol,
            ibs, and options (when attached).
        """
        def _opt(v):
            return v

        result = {
            "ticker": self.ticker,
            "period": self.period,
            "raw": {
                "has_data": self.raw.close is not None and len(self.raw.close) > 0,
                "data_points": len(self.raw.close) if self.raw.close is not None else 0,
                "latest_close": _opt(float(self.raw.close[-1])) if self.raw.close is not None and len(self.raw.close) > 0 else None,
                "latest_volume": _opt(int(self.raw.volume[-1])) if self.raw.volume is not None and len(self.raw.volume) > 0 else None,
                "annualized_volatility": _opt(self.raw.annualized_volatility),
            },
            "moving_averages": {
                "sma_5": _opt(self.moving_averages.sma_5),
                "sma_10": _opt(self.moving_averages.sma_10),
                "sma_20": _opt(self.moving_averages.sma_20),
                "sma_50": _opt(self.moving_averages.sma_50),
                "sma_200": _opt(self.moving_averages.sma_200),
                "ema_5": _opt(self.moving_averages.ema_5),
                "ema_10": _opt(self.moving_averages.ema_10),
                "ema_12": _opt(self.moving_averages.ema_12),
                "ema_26": _opt(self.moving_averages.ema_26),
                "ema_50": _opt(self.moving_averages.ema_50),
            },
            "adx": {
                "adx_14": _opt(self.adx.adx_14),
                "plus_di": _opt(self.adx.plus_di),
                "minus_di": _opt(self.adx.minus_di),
            },
            "atr": {
                "atr_7": _opt(self.atr.atr_7),
                "atr_14": _opt(self.atr.atr_14),
                "atr_21": _opt(self.atr.atr_21),
            },
            "bollinger_bands": {
                "bb_upper": _opt(self.bollinger_bands.bb_upper),
                "bb_middle": _opt(self.bollinger_bands.bb_middle),
                "bb_lower": _opt(self.bollinger_bands.bb_lower),
                "bb_width": _opt(self.bollinger_bands.bb_width),
                "bb_percent_b": _opt(self.bollinger_bands.bb_percent_b),
            },
            "pivot_points": {
                "standard": {
                    "pp": _opt(self.pivot_points.standard_pp),
                    "r1": _opt(self.pivot_points.standard_r1),
                    "s1": _opt(self.pivot_points.standard_s1),
                    "r2": _opt(self.pivot_points.standard_r2),
                    "s2": _opt(self.pivot_points.standard_s2),
                    "r3": _opt(self.pivot_points.standard_r3),
                    "s3": _opt(self.pivot_points.standard_s3),
                },
                "fibonacci": {
                    "pp": _opt(self.pivot_points.fibonacci_pp),
                    "r1": _opt(self.pivot_points.fibonacci_r1),
                    "s1": _opt(self.pivot_points.fibonacci_s1),
                    "r2": _opt(self.pivot_points.fibonacci_r2),
                    "s2": _opt(self.pivot_points.fibonacci_s2),
                    "r3": _opt(self.pivot_points.fibonacci_r3),
                    "s3": _opt(self.pivot_points.fibonacci_s3),
                },
                "camarilla": {
                    "pp": _opt(self.pivot_points.camarilla_pp),
                    "r1": _opt(self.pivot_points.camarilla_r1),
                    "s1": _opt(self.pivot_points.camarilla_s1),
                    "r2": _opt(self.pivot_points.camarilla_r2),
                    "s2": _opt(self.pivot_points.camarilla_s2),
                    "r3": _opt(self.pivot_points.camarilla_r3),
                    "s3": _opt(self.pivot_points.camarilla_s3),
                    "r4": _opt(self.pivot_points.camarilla_r4),
                    "s4": _opt(self.pivot_points.camarilla_s4),
                },
            },
            "realized_vol": {
                "rv_20": _opt(self.realized_vol.rv_20) if self.realized_vol else None,
                "rv_60": _opt(self.realized_vol.rv_60) if self.realized_vol else None,
            },
            "ibs": _opt(self.ibs),
            "options": (
                {
                    "as_of": self.options.as_of,
                    "spot": _opt(self.options.spot),
                    "atm_iv": _opt(self.options.atm_iv),
                    "iv30": _opt(self.options.iv30),
                    "expirations": list(self.options.expirations),
                }
                if self.options is not None
                else None
            ),
            "window_stats": {
                "price_20": {
                    "max": _opt(self.window_stats.price_max_20),
                    "min": _opt(self.window_stats.price_min_20),
                    "std": _opt(self.window_stats.price_std_20),
                    "median": _opt(self.window_stats.price_median_20),
                },
                "volume_20": {
                    "max": _opt(self.window_stats.volume_max_20),
                    "min": _opt(self.window_stats.volume_min_20),
                    "std": _opt(self.window_stats.volume_std_20),
                    "median": _opt(self.window_stats.volume_median_20),
                },
                "price_50": {
                    "max": _opt(self.window_stats.price_max_50),
                    "min": _opt(self.window_stats.price_min_50),
                    "std": _opt(self.window_stats.price_std_50),
                    "median": _opt(self.window_stats.price_median_50),
                },
                "volume_50": {
                    "max": _opt(self.window_stats.volume_max_50),
                    "min": _opt(self.window_stats.volume_min_50),
                    "std": _opt(self.window_stats.volume_std_50),
                    "median": _opt(self.window_stats.volume_median_50),
                },
            },
        }

        return result
