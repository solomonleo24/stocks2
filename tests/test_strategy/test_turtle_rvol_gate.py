"""Tests for the RVOL gate (RVOL20 series, row->series conversion,
end-to-end verdicts reusing the rv_floor percentile logic)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.strategy.turtle.rvol_gate import (
    _volumes_from_rows,
    rvol_series,
    run,
)


def _mk_volumes(vals) -> pd.Series:
    idx = pd.date_range("2020-01-01", periods=len(vals), freq="D")
    return pd.Series(vals, index=idx, dtype=float)


# ---------------------------------------------------------------------------
# rvol_series
# ---------------------------------------------------------------------------


class TestRvolSeries:
    def test_warmup_nan_then_normal(self):
        rvol = rvol_series(_mk_volumes([1_000_000.0] * 60), window=20)
        assert rvol.iloc[:20].isna().all()       # warmup NaN
        assert rvol.iloc[-1] == pytest.approx(1.0)  # constant tape -> 1.0

    def test_spike_reads_as_expansion(self):
        calm = [1_000_000.0] * 40
        spike = calm + [3_000_000.0]             # 3x volume on the last day
        rvol = rvol_series(_mk_volumes(spike), window=20)
        assert rvol.iloc[-1] == pytest.approx(3.0)

    def test_average_excludes_current_day(self):
        # Prior 20 days at 1M, today at 2M -> rvol = 2.0 (not 2/1.05).
        vols = [1_000_000.0] * 20 + [2_000_000.0]
        rvol = rvol_series(_mk_volumes(vols), window=20)
        assert rvol.iloc[-1] == pytest.approx(2.0)

    def test_zero_base_is_nan_not_inf(self):
        # Halted tape: trailing average 0 -> NaN, never inf.
        vols = [0.0] * 25 + [500_000.0]
        rvol = rvol_series(_mk_volumes(vols), window=20)
        assert np.isfinite(rvol.iloc[-1]) or np.isnan(rvol.iloc[-1])
        assert not np.isinf(rvol.dropna()).any()

    def test_window_param(self):
        vols = _mk_volumes([1_000_000.0] * 30)
        assert rvol_series(vols, window=5).notna().sum() == 30 - 5
        assert rvol_series(vols, window=20).notna().sum() == 30 - 20


# ---------------------------------------------------------------------------
# _volumes_from_rows
# ---------------------------------------------------------------------------


class TestVolumesFromRows:
    def test_sorts_chronologically_and_coerces_floats(self):
        rows = [
            {"date": "2026-01-02", "volume": 2_000_000},
            {"date": "2026-01-01", "volume": "1000000"},
        ]
        s = _volumes_from_rows(rows)
        assert list(s.index.strftime("%Y-%m-%d")) == ["2026-01-01", "2026-01-02"]
        assert s.iloc[0] == pytest.approx(1_000_000.0)
        assert s.iloc[1] == pytest.approx(2_000_000.0)


# ---------------------------------------------------------------------------
# run() — end-to-end against a temp SQLite DB
# ---------------------------------------------------------------------------


def _seed_db(path, ticker: str, n_days: int, spike_last: bool = False):
    """Seed technical_data with n_days of calm volume (+optional spike)."""
    import sqlite3
    from src.ingest.technical_storage import TechnicalStorage

    storage = TechnicalStorage(str(path))
    dates = pd.bdate_range("2024-01-01", periods=n_days)
    vols = [1_000_000.0] * n_days
    if spike_last:
        vols[-1] = 5_000_000.0                    # 5x expansion
    rows = [(d.strftime("%Y-%m-%d"), 100.0, 101.0, 99.0, 100.0, int(v))
            for d, v in zip(dates, vols)]
    storage.upsert_ohlcv(ticker, rows, "{}")
    return storage


class TestRun:
    def test_pass_on_volume_spike(self, tmp_path):
        db = tmp_path / "t.db"
        _seed_db(db, "TEST", 300, spike_last=True)
        res = run(["TEST"], sqlite_path=str(db), no_fetch=True)
        assert res[0]["verdict"] == "pass"
        assert res[0]["rvol_now"] > res[0]["floor"]
        assert res[0]["n_obs"] >= 120

    def test_flat_tape_passes_boundary(self, tmp_path):
        db = tmp_path / "t.db"
        _seed_db(db, "TEST", 300, spike_last=False)
        res = run(["TEST"], sqlite_path=str(db), no_fetch=True)
        # constant volume -> rvol == 1.0 everywhere -> now == floor ->
        # pass (>= boundary), same convention as the rv floor.
        assert res[0]["verdict"] == "pass"
        assert res[0]["rvol_now"] == pytest.approx(res[0]["floor"])
        assert res[0]["rvol_now"] == pytest.approx(1.0)

    def test_insufficient_history(self, tmp_path):
        db = tmp_path / "t.db"
        _seed_db(db, "TEST", 100, spike_last=True)
        res = run(["TEST"], sqlite_path=str(db), no_fetch=True)
        assert res[0]["verdict"] == "insufficient"
        assert res[0]["rvol_now"] is None

    def test_refresh_updates_cache_before_gating(self, tmp_path, monkeypatch):
        # Pre-seed a stale cache (flat tape), then "Yahoo" returns a spike.
        db = tmp_path / "t.db"
        _seed_db(db, "TEST", 300, spike_last=False)
        import src.strategy.turtle.rvol_gate as mod
        from src.ingest.technical_storage import TechnicalStorage

        def fake_sync(ticker, storage, period="max"):
            # Append a fresh spike day beyond the stale cache.
            last = storage.get_latest_date(ticker)
            fresh = (pd.Timestamp(last) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
            storage.upsert_ohlcv(ticker, [(fresh, 100.0, 101.0, 99.0, 100.0,
                                           5_000_000)], "{}")
            return {"rows_inserted": 1}

        monkeypatch.setattr("src.ingest.extract_technical.sync_technical",
                            fake_sync)
        res = run(["TEST"], sqlite_path=str(db), refresh=True)
        assert res[0]["verdict"] == "pass"
        assert res[0]["rvol_now"] == pytest.approx(5.0)

    def test_error_on_missing_ticker(self, tmp_path):
        db = tmp_path / "t.db"
        _seed_db(db, "OTHER", 300)
        res = run(["NOPE"], sqlite_path=str(db), no_fetch=True)
        assert res[0]["verdict"] == "error"
        assert "no cached rows" in res[0]["error"]

    def test_drop_when_volume_collapses(self, tmp_path):
        # Busy tape then a dead-tape tail: current rvol < trailing p33.
        db = tmp_path / "t.db"
        from src.ingest.technical_storage import TechnicalStorage
        storage = TechnicalStorage(str(db))
        dates = pd.bdate_range("2024-01-01", periods=300)
        vols = [2_000_000.0] * 280 + [10_000.0] * 20   # collapse at the end
        rows = [(d.strftime("%Y-%m-%d"), 100.0, 101.0, 99.0, 100.0, int(v))
                for d, v in zip(dates, vols)]
        storage.upsert_ohlcv("TEST", rows, "{}")
        res = run(["TEST"], sqlite_path=str(db), no_fetch=True)
        assert res[0]["verdict"] == "drop"
        assert res[0]["rvol_now"] < res[0]["floor"]