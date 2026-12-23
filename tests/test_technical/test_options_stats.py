"""Unit tests for OptionsSnapshot against a seeded option_chains table."""

from __future__ import annotations

import sqlite3

import pandas as pd
import pytest

from src.ingest.options import OptionsStorage
from src.technical.options_stats import OptionsSnapshot


@pytest.fixture
def seeded_storage(tmp_path):
    """OptionsStorage seeded with a two-expiration SPY-like chain.

    Returns:
        (storage, spot, ts) tuple; expirations are 10 and 40 days after
        the snapshot timestamp.
    """
    from datetime import datetime, timedelta, timezone

    storage = OptionsStorage(str(tmp_path / "test.db"))
    ts = datetime(2026, 6, 1, 0, 0, 0, tzinfo=timezone.utc)  # midnight → exact DTEs
    exp10 = (ts + timedelta(days=10)).strftime("%Y-%m-%d")
    exp40 = (ts + timedelta(days=40)).strftime("%Y-%m-%d")
    spot = 500.0

    rows = []
    for exp in (exp10, exp40):
        for otype in ("call", "put"):
            for strike, iv in ((495.0, 0.20), (500.0, 0.18), (505.0, 0.19), (550.0, 0.25)):
                rows.append(
                    (
                        "SPY", exp, otype, strike, iv / 2, 0.1, 0.3,
                        100, 1000, iv, 0, spot, ts.isoformat(),
                    )
                )
    with sqlite3.connect(str(storage._sqlite_path)) as conn:
        conn.executemany(
            """INSERT INTO option_chains
               (ticker, expiration, option_type, strike, last_price, bid, ask,
                volume, open_interest, implied_volatility, in_the_money, spot,
                snapshot_ts)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            rows,
        )
        conn.commit()
    return storage, spot, exp10, exp40


class TestOptionsSnapshot:
    """OptionsSnapshot.from_storage contract tests."""

    def test_raises_without_chains(self, tmp_path):
        """Missing chains raise ValueError (not None)."""
        storage = OptionsStorage(str(tmp_path / "empty.db"))
        with pytest.raises(ValueError, match="No stored option chains"):
            OptionsSnapshot.from_storage(storage, "SPY")

    def test_basic_fields(self, seeded_storage):
        """Spot, ATM IV, expirations, and DTEs populate correctly."""
        storage, spot, exp10, exp40 = seeded_storage
        snap = OptionsSnapshot.from_storage(storage, "SPY")
        assert snap.spot == pytest.approx(spot)
        # ±2% band (490–510) captures 495/500/505 → mean(0.20, 0.18, 0.19).
        assert snap.atm_iv == pytest.approx(0.19)
        assert snap.expirations == [exp10, exp40]
        assert snap.expirations_dte[0] == pytest.approx(10.0)
        assert snap.expirations_dte[1] == pytest.approx(40.0)

    def test_spot_fallback(self, seeded_storage):
        """spot_fallback is used when stored rows lack spot."""
        storage, _, _, _ = seeded_storage
        with sqlite3.connect(str(storage._sqlite_path)) as conn:
            conn.execute("UPDATE option_chains SET spot = NULL")
            conn.commit()
        snap = OptionsSnapshot.from_storage(storage, "SPY", spot_fallback=499.0)
        assert snap.spot == pytest.approx(499.0)
        assert snap.atm_iv is not None

    def test_iv30_picks_40dte_expiration(self, seeded_storage):
        """IV30 selects the expiration closest to 30 DTE (40d here)."""
        storage, _, exp10, exp40 = seeded_storage
        snap = OptionsSnapshot.from_storage(storage, "SPY")
        assert snap.iv30 == pytest.approx(0.19)

    def test_nearest_expiration(self, seeded_storage):
        """nearest_expiration respects the tolerance."""
        storage, _, exp10, exp40 = seeded_storage
        snap = OptionsSnapshot.from_storage(storage, "SPY")
        assert snap.nearest_expiration(12.0) == exp10
        assert snap.nearest_expiration(37.0) == exp40
        assert snap.nearest_expiration(80.0) is None  # beyond tolerance

    def test_chain_for(self, seeded_storage):
        """chain_for returns per-expiration frames with option_type."""
        storage, _, exp10, _ = seeded_storage
        snap = OptionsSnapshot.from_storage(storage, "SPY")
        frame = snap.chain_for(exp10)
        assert frame is not None
        assert set(frame["option_type"]) == {"call", "put"}
        assert snap.chain_for("1999-01-01") is None