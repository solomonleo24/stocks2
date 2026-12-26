"""Parquet cache so runs are repeatable and work offline.

One Parquet file per symbol under ``data/sandbox_cache/`` plus a small
JSON sidecar recording the data version and download timestamp. A cache
hit never touches the network; a miss downloads via
:mod:`src.sandbox.data.yahoo` and stores the result.
"""

from __future__ import annotations

import json
from datetime import date as date_type
from datetime import datetime
from pathlib import Path

import pandas as pd

from src.sandbox.data import yahoo

# Bump when the meaning of cached data changes (e.g. column semantics),
# invalidating old caches. Stored in the Result for auditability.
DATA_VERSION = "1"

DEFAULT_CACHE_DIR = Path("data/sandbox_cache")

_OHLCV_COLUMNS = ["Open", "High", "Low", "Close", "Volume", "Dividends", "Stock Splits"]


def _paths(cache_dir: Path, symbol: str) -> tuple[Path, Path]:
    """Return (parquet path, meta sidecar path) for ``symbol``."""
    safe = symbol.replace("^", "_").replace("/", "_")
    return cache_dir / f"{safe}.parquet", cache_dir / f"{safe}.meta.json"


def _read_meta(meta_path: Path) -> dict:
    """Read the sidecar meta, or {} when absent."""
    if meta_path.exists():
        return json.loads(meta_path.read_text())
    return {}


def has_cached(cache_dir: Path, symbol: str) -> bool:
    """True when a cache file exists for ``symbol``."""
    parquet_path, _ = _paths(cache_dir, symbol)
    return parquet_path.exists()


def load_cached(cache_dir: Path, symbol: str) -> pd.DataFrame:
    """Load a cached frame.

    Args:
        cache_dir: Cache directory.
        symbol: Ticker to load.

    Returns:
        The cached DataFrame.

    Raises:
        FileNotFoundError: When nothing is cached for ``symbol``.
    """
    parquet_path, _ = _paths(cache_dir, symbol)
    if not parquet_path.exists():
        raise FileNotFoundError(f"no cache for {symbol} in {cache_dir}")
    return pd.read_parquet(parquet_path)


def store(cache_dir: Path, symbol: str, df: pd.DataFrame) -> None:
    """Write ``df`` to the cache with a version sidecar.

    Args:
        cache_dir: Cache directory (created if missing).
        symbol: Ticker being stored.
        df: Frame to persist.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    parquet_path, meta_path = _paths(cache_dir, symbol)
    df.to_parquet(parquet_path)
    meta_path.write_text(
        json.dumps(
            {
                "symbol": symbol,
                "data_version": DATA_VERSION,
                "downloaded_at": datetime.now().isoformat(timespec="seconds"),
                "rows": len(df),
            },
            indent=2,
        )
    )


def load_or_download(
    cache_dir: Path,
    symbol: str,
    start: date_type,
    end: date_type,
    downloader=yahoo.download_ohlcv,
) -> pd.DataFrame:
    """Return cached data for ``symbol``, downloading only on a miss.

    Args:
        cache_dir: Cache directory.
        symbol: Ticker.
        start: First needed date (caller pads for warmup).
        end: Last needed date.
        downloader: Injection point for tests (defaults to yfinance).

    Returns:
        DataFrame of raw OHLCV + dividends + splits.
    """
    if has_cached(cache_dir, symbol):
        cached = load_cached(cache_dir, symbol)
        if _covers(cached, start, end):
            return cached
        # Cache exists but predates the requested window (e.g. a longer
        # warmup this run) — re-download and overwrite.
    df = downloader(symbol, start, end)
    store(cache_dir, symbol, df[_OHLCV_COLUMNS] if set(_OHLCV_COLUMNS).issubset(df.columns) else df)
    return df


def _covers(df: pd.DataFrame, start: date_type, end: date_type) -> bool:
    """True when ``df``'s date index covers the requested window.

    Two checks:

    - The cache must reach back to ``start`` (a longer warmup than a
      previous run cached forces a re-download).
    - When ``end`` is in the past, the cache must extend to it (a stale
      tail forces a re-download). Future ``end`` dates are skipped —
      yfinance simply has no data past today.
    """
    if df.empty:
        return False
    idx = pd.to_datetime(df.index)
    # Normalize the request to actual business days so weekend/holiday
    # endpoints don't force perpetual re-downloads.
    first_needed = pd.bdate_range(start=start, periods=1)[0].date()
    last_needed = pd.bdate_range(end=end, periods=1)[0].date()
    if idx.min().date() > first_needed:
        return False
    if last_needed <= date_type.today() and idx.max().date() < last_needed:
        return False
    return True


def load_series_cached(
    cache_dir: Path,
    symbol: str,
    start: date_type,
    end: date_type,
    downloader,
) -> pd.Series:
    """Cached single-column series (e.g. ^IRX, ^VIX) via the same Parquet path.

    Args:
        cache_dir: Cache directory.
        symbol: Ticker (``^IRX``/``^VIX``).
        start: First needed date.
        end: Last needed date.
        downloader: Callable ``(symbol, start, end) -> Series``.

    Returns:
        Series indexed by date.
    """
    if has_cached(cache_dir, symbol):
        df = load_cached(cache_dir, symbol)
        if _covers(df, start, end):
            return df["value"]
    series = downloader(start, end)
    frame = series.to_frame(name="value")
    store(cache_dir, symbol, frame)
    return frame["value"]