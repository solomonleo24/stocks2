"""Cache acceptance test: a second run works offline."""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from src.sandbox.data import cache as cache_mod
from src.sandbox.data import yahoo


def _frame(n: int = 5) -> pd.DataFrame:
    """A minimal synthetic OHLCV frame."""
    return pd.DataFrame(
        {
            "Open": [100.0] * n,
            "High": [101.0] * n,
            "Low": [99.0] * n,
            "Close": [100.0] * n,
            "Volume": [1e6] * n,
            "Dividends": [0.0] * n,
            "Stock Splits": [0.0] * n,
        },
        index=[date(2024, 1, d) for d in range(2, 2 + n)],
    )


def test_second_run_is_cache_hit(tmp_path) -> None:
    """The downloader runs once; the second call is served from Parquet."""
    calls = []

    def fake_downloader(symbol, start, end):
        calls.append(symbol)
        return _frame()

    df1 = cache_mod.load_or_download(tmp_path, "TEST", date(2024, 1, 1), date(2024, 1, 31), fake_downloader)
    df2 = cache_mod.load_or_download(tmp_path, "TEST", date(2024, 1, 1), date(2024, 1, 31), fake_downloader)
    assert len(calls) == 1
    assert cache_mod.has_cached(tmp_path, "TEST")
    pd.testing.assert_frame_equal(df1, df2)


def test_offline_after_first_run(tmp_path, monkeypatch) -> None:
    """With the network dead, cached loads still work."""
    cache_mod.store(tmp_path, "TEST", _frame())

    def dead(*args, **kwargs):
        raise RuntimeError("network is down")

    monkeypatch.setattr(yahoo.yf, "download", dead)
    # Cache read path must not touch yfinance at all.
    df = cache_mod.load_cached(tmp_path, "TEST")
    assert len(df) == 5
    # And load_or_download with no downloader available still succeeds
    # because the cache short-circuits before calling it.
    df2 = cache_mod.load_or_download(tmp_path, "TEST", date(2024, 1, 1), date(2024, 1, 31))
    assert len(df2) == 5


def test_series_cache_roundtrip(tmp_path) -> None:
    """Single-column series (^IRX/^VIX style) cache and reload."""
    series = pd.Series([0.05, 0.04], index=[date(2024, 1, 2), date(2024, 1, 3)])
    calls = []

    def fake_dl(start, end):
        calls.append(1)
        return series

    out1 = cache_mod.load_series_cached(tmp_path, "^IRX", date(2024, 1, 1), date(2024, 1, 31), fake_dl)
    out2 = cache_mod.load_series_cached(tmp_path, "^IRX", date(2024, 1, 1), date(2024, 1, 31), fake_dl)
    assert len(calls) == 1
    pd.testing.assert_series_equal(out1, out2)


def test_meta_records_data_version(tmp_path) -> None:
    """The sidecar records the data version for Result auditability."""
    cache_mod.store(tmp_path, "TEST", _frame())
    meta = cache_mod._read_meta(tmp_path / "TEST.meta.json")
    assert meta["data_version"] == cache_mod.DATA_VERSION
    assert meta["symbol"] == "TEST"