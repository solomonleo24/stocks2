"""Tests for the turtle background watchdog (turtle_watch plan).

Covers: market clock, bookkeeping persistence, watchlist sync/gates,
trigger dedupe + caps, FlagFile writing, state coordination between the
watchdog and the MCP lane (refresh_if_stale), and an end-to-end tick
with a fake RH bar client — including the one-bar-at-a-time rule.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, time as dtime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.strategy.turtle_rev import watchdog as wd
from src.strategy.turtle_rev import watchlist as wl_mod
from src.strategy.turtle_rev.store import StateStore
from src.strategy.turtle_rev.watchdog import (
    Bookkeeping,
    Watchdog,
    WatchdogConfig,
    is_rth,
)
from src.strategy.turtle_rev.watchlist import (
    Watchlist,
    WatchlistEntry,
    load_watchlist,
    save_watchlist,
    sync_watchlist,
)

ET = "America/New_York"


# ---------------------------------------------------------------------------
# Fixture builders (mirror test_turtle_daily.py)
# ---------------------------------------------------------------------------


def walk_5m(n: int, seed: int, vol: float = 0.004,
            end: pd.Timestamp | None = None) -> pd.DataFrame:
    """Synthetic 5m OHLCV walk (ET index, continuous 5min freq).

    Args:
        n: Bar count.
        seed: RNG seed.
        vol: Per-bar log-return vol.
        end: Index end (None → the most recent 5-min boundary before
            now, so clock-relative backfill windows cover the fixture).
    """
    rng = np.random.default_rng(seed)
    closes = 100.0 * np.exp(np.cumsum(rng.normal(0.0, vol, n)))
    if end is None:
        end = (pd.Timestamp.now(tz=ET).tz_convert(ET)
               .floor("5min"))
    idx = pd.date_range(end=end, periods=n, freq="5min", tz=ET)
    return pd.DataFrame(
        {
            "open": closes,
            "high": closes * 1.001,
            "low": closes * 0.999,
            "close": closes,
            "volume": np.full(n, 5e4),
            "interpolated": False,
        },
        index=idx,
    )


def daily_ohlc(closes: np.ndarray,
               end: pd.Timestamp | None = None) -> pd.DataFrame:
    """Daily OHLCV frame from a close path (UTC date index).

    Ends at ``end`` (None → yesterday UTC) so clock-relative backfill
    windows cover the fixture; Wilder ADX(14) warms up within the span.
    """
    c = pd.Series(closes)
    o = c.shift(1).fillna(closes[0])
    hi = pd.concat([o, c], axis=1).max(axis=1) * 1.001
    lo = pd.concat([o, c], axis=1).min(axis=1) * 0.999
    if end is None:
        end = pd.Timestamp.now(tz="UTC").normalize() - pd.Timedelta(days=1)
    idx = pd.date_range(end=end, periods=len(closes), freq="1D", tz="UTC")
    df = pd.DataFrame(
        {
            "open": o.to_numpy(),
            "high": hi.to_numpy(),
            "low": lo.to_numpy(),
            "close": c.to_numpy(),
            "volume": np.full(len(closes), 1e6),
        }
    )
    df.index = idx
    return df


def bars_from_df(df: pd.DataFrame) -> list[dict]:
    """Bar frame → RH-style wire records."""
    out = df.reset_index(names="begins_at")
    out["begins_at"] = out["begins_at"].map(lambda ts: ts.isoformat())
    return out.to_dict("records")


class FakeRhClient:
    """In-memory stand-in for RhMcpClient (async context manager)."""

    def __init__(self, daily: list[dict], five_minute: list[dict]) -> None:
        self.daily = daily
        self.five_minute = five_minute
        self.calls: list[tuple[str, str, str]] = []

    async def __aenter__(self) -> "FakeRhClient":
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None

    async def historicals(self, symbol: str, start_time: str,
                          end_time: str | None = None,
                          interval: str = "5minute", bounds: str = "regular",
                          adjustment_type: str = "none") -> list[dict]:
        self.calls.append((symbol, start_time, interval))
        src = self.five_minute if interval == "5minute" else self.daily
        cutoff = datetime.fromisoformat(start_time)
        return [b for b in src
                if datetime.fromisoformat(b["begins_at"]) > cutoff]


class StubCandidate:
    """Minimal SignalCandidate stand-in for trigger-filter tests."""

    def __init__(self, cid: str) -> None:
        self.id = cid

    def model_dump(self, mode: str = "json") -> dict:
        return {"id": self.id, "sleeve": "breakout", "type": "stub"}


class StubRunOutput:
    """Minimal RunOutput stand-in for trigger-filter tests."""

    def __init__(self, signals=(), exits=(), changes=None, regime=None,
                 slots=None) -> None:
        self.signal_candidates = list(signals)
        self.exit_candidates = list(exits)
        self.changes = changes or {}
        self.regime = regime or {"class": "RANGE"}
        self.slots = slots or {}


# ---------------------------------------------------------------------------
# Config helper
# ---------------------------------------------------------------------------


@pytest.fixture()
def tmp_cfg(tmp_path: Path) -> WatchdogConfig:
    cfg = WatchdogConfig(
        state_dir=tmp_path / "state",
        flags_dir=tmp_path / "flags",
        watchlist_path=tmp_path / "watchlist.json",
        bookkeeping_path=tmp_path / "watchdog_state.json",
        pidfile=tmp_path / "watchdog.pid",
        status_path=tmp_path / "watchdog_status.json",
    )
    cfg.ensure_dirs()
    return cfg


# ---------------------------------------------------------------------------
# Market clock (W8)
# ---------------------------------------------------------------------------


class TestIsRth:
    def test_weekday_inside(self):
        now = datetime(2026, 12, 28, 15, 0, tzinfo=UTC)  # 10:00 ET
        assert is_rth(now)

    def test_weekday_before_open(self):
        now = datetime(2026, 12, 28, 13, 0, tzinfo=UTC)  # 08:00 ET
        assert not is_rth(now)

    def test_weekday_after_close(self):
        now = datetime(2026, 12, 28, 22, 0, tzinfo=UTC)  # 17:00 ET
        assert not is_rth(now)

    def test_weekend(self):
        now = datetime(2027, 1, 2, 15, 0, tzinfo=UTC)  # Saturday
        assert not is_rth(now)

    def test_close_boundary_exclusive(self):
        now = datetime(2026, 12, 28, 21, 0, tzinfo=UTC)  # exactly 16:00 ET
        assert not is_rth(now)


# ---------------------------------------------------------------------------
# Bookkeeping persistence
# ---------------------------------------------------------------------------


class TestBookkeeping:
    def test_roundtrip(self, tmp_path: Path):
        p = tmp_path / "bk.json"
        bk = Bookkeeping()
        bk.last_flagged_keys["TST"] = ["signal:c1"]
        bk.flag_times["TST"] = [datetime.now(UTC).isoformat()]
        bk.paused["DEAD"] = {"reason": "rv_floor=drop", "checked_at": "x"}
        bk.save(p)
        loaded = Bookkeeping.load(p)
        assert loaded.last_flagged_keys == {"TST": ["signal:c1"]}
        assert loaded.paused["DEAD"]["reason"] == "rv_floor=drop"

    def test_corrupt_file_fresh(self, tmp_path: Path):
        p = tmp_path / "bk.json"
        p.write_text("{not json")
        bk = Bookkeeping.load(p)
        assert bk.last_flagged_keys == {}


# ---------------------------------------------------------------------------
# Watchlist (W5)
# ---------------------------------------------------------------------------


class TestWatchlist:
    def test_roundtrip(self, tmp_path: Path):
        p = tmp_path / "wl.json"
        wl = Watchlist(entries=[WatchlistEntry(ticker="AAPL", added_at="x",
                                               source="manual")])
        save_watchlist(wl, p)
        loaded = load_watchlist(p)
        assert loaded.tickers() == ["AAPL"]
        assert loaded.get("aapl").source == "manual"

    def test_missing_file_empty(self, tmp_path: Path):
        assert load_watchlist(tmp_path / "nope.json").tickers() == []

    def test_upsert_sorts(self):
        wl = Watchlist()
        wl.upsert(WatchlistEntry(ticker="MSFT", added_at="1"))
        wl.upsert(WatchlistEntry(ticker="AAPL", added_at="2"))
        wl.upsert(WatchlistEntry(ticker="MSFT", added_at="3"))
        assert wl.tickers() == ["AAPL", "MSFT"]
        assert wl.get("MSFT").added_at == "3"

    def test_sync_passes_both_gates_preserves_manual(self, tmp_path: Path,
                                                     monkeypatch):
        p = tmp_path / "wl.json"
        # Pre-existing manual entry survives sync.
        save_watchlist(Watchlist(entries=[
            WatchlistEntry(ticker="MANL", added_at="x", source="manual")]), p)

        def fake_gates(tickers):
            out = {}
            for t in tickers:
                if t == "GOOD":
                    out[t] = {
                        "rv_floor": {"verdict": "pass", "rv_now": 0.03,
                                     "floor": 0.02},
                        "rvol_gate": {"verdict": "pass", "rvol_now": 1.5,
                                      "floor": 1.1},
                    }
                else:
                    out[t] = {
                        "rv_floor": {"verdict": "drop", "rv_now": 0.001,
                                     "floor": 0.02},
                        "rvol_gate": {"verdict": "pass", "rvol_now": 1.5,
                                      "floor": 1.1},
                    }
            return out

        monkeypatch.setattr(wl_mod, "run_gates", fake_gates)
        wl = sync_watchlist(["GOOD", "BAD"], p)
        tickers = wl.tickers()
        assert "MANL" in tickers          # manual preserved
        assert "GOOD" in tickers          # both gates pass
        assert "BAD" in tickers           # recorded, but dropped
        good = wl.get("GOOD")
        assert good.rv_floor_verdict == "pass" and good.rvol_gate_verdict == "pass"
        bad = wl.get("BAD")
        assert bad.rv_floor_verdict == "drop"


# ---------------------------------------------------------------------------
# Trigger filter — dedupe + caps (W4/W9)
# ---------------------------------------------------------------------------


class TestTriggerFilter:
    def test_new_signals_flagged_once(self, tmp_cfg: WatchdogConfig):
        watchdog = Watchdog(tmp_cfg)
        now = datetime.now(UTC)
        out = StubRunOutput(signals=[StubCandidate("c1"), StubCandidate("c2")])
        triggers = watchdog._collect_triggers("TST", out, now)
        assert len(triggers) == 2
        paths = watchdog._write_flags("TST", triggers)
        assert len(paths) == 2
        assert all(p.exists() for p in paths)
        # Second evaluation of the same candidates → no new triggers.
        assert watchdog._collect_triggers("TST", out, now) == []

    def test_exit_candidate_dedupe(self, tmp_cfg: WatchdogConfig):
        watchdog = Watchdog(tmp_cfg)
        now = datetime.now(UTC)
        out = StubRunOutput(exits=[{"position_id": "p1", "bar_ts": "x"}])
        assert len(watchdog._collect_triggers("TST", out, now)) == 1
        watchdog._write_flags("TST", watchdog._collect_triggers("TST", out, now))
        assert watchdog._collect_triggers("TST", out, now) == []

    def test_regime_flip_dedupe(self, tmp_cfg: WatchdogConfig):
        watchdog = Watchdog(tmp_cfg)
        now = datetime.now(UTC)
        out = StubRunOutput(changes={"regime_flip": "TREND"})
        assert len(watchdog._collect_triggers("TST", out, now)) == 1
        watchdog._write_flags("TST",
                              watchdog._collect_triggers("TST", out, now))
        assert watchdog._collect_triggers("TST", out, now) == []

    def test_hourly_cap_blocks(self, tmp_cfg: WatchdogConfig):
        tmp_cfg.max_flags_per_hour = 2
        watchdog = Watchdog(tmp_cfg)
        now = datetime.now(UTC)
        ts = now.isoformat()
        # Pre-fill the hour with 2 flags.
        watchdog.bookkeeping.flag_times["TST"] = [ts, ts]
        out = StubRunOutput(signals=[StubCandidate("c9")])
        assert watchdog._collect_triggers("TST", out, now) == []

    def test_flag_file_shape(self, tmp_cfg: WatchdogConfig):
        watchdog = Watchdog(tmp_cfg)
        now = datetime.now(UTC)
        out = StubRunOutput(signals=[StubCandidate("c1")])
        triggers = watchdog._collect_triggers("TST", out, now)
        paths = watchdog._write_flags("TST", triggers)
        payload = json.loads(paths[0].read_text())
        assert payload["ticker"] == "TST"
        assert payload["trigger"] == "signal"
        assert payload["dedupe_key"] == "signal:c1"
        assert payload["state_path"].endswith("TST.json")
        assert payload["flag_id"].endswith("_TST_signal")


# ---------------------------------------------------------------------------
# State coordination (W2) — refresh_if_stale
# ---------------------------------------------------------------------------


class TestStateCoordination:
    def test_refresh_when_file_changed(self, tmp_path: Path):
        store_a = StateStore(tmp_path)
        store_b = StateStore(tmp_path)
        state = store_a.get("TST")
        state.market = {"spot": 1.0}
        store_a.touch("TST")
        store_a.flush(["TST"])
        # Simulate an external writer (MCP lane) mutating the file.
        state_b = store_b.get("TST")
        state_b.market = {"spot": 2.0}
        store_b.touch("TST")
        store_b.flush(["TST"])
        # store_a's cached copy is now stale.
        assert store_a.refresh_if_stale("TST") is True
        assert store_a.get("TST").market == {"spot": 2.0}
        # No change → no reload.
        assert store_a.refresh_if_stale("TST") is False

    def test_refresh_noop_uncached(self, tmp_path: Path):
        store = StateStore(tmp_path)
        assert store.refresh_if_stale("GHOST") is False


# ---------------------------------------------------------------------------
# End-to-end tick with a fake client (W2/W8)
# ---------------------------------------------------------------------------


class TestTickTicker:
    @pytest.fixture()
    def fake_client(self) -> FakeRhClient:
        rng = np.random.default_rng(7)
        # Clock-relative fixtures: 300 daily bars ending yesterday, 300
        # 5m bars ending at the most recent 5-min boundary — both inside
        # the daemon's 400d/30d backfill windows.
        daily = daily_ohlc(100.0 * np.exp(np.cumsum(
            rng.normal(0.0, 0.01, 300))))
        five = walk_5m(300, seed=3)
        return FakeRhClient(bars_from_df(daily), bars_from_df(five))

    def test_warmup_then_live_bars_one_at_a_time(
        self, tmp_cfg: WatchdogConfig, fake_client: FakeRhClient,
        monkeypatch,
    ):
        import asyncio

        asyncio.run(self._warmup_then_live_bars(
            tmp_cfg, fake_client, monkeypatch))

    async def _warmup_then_live_bars(
        self, tmp_cfg: WatchdogConfig, fake_client: FakeRhClient,
        monkeypatch,
    ) -> None:
        # Gates must not pause the fake ticker (no cached sqlite rows).
        monkeypatch.setattr(
            wl_mod, "run_gates",
            lambda tickers: {t: {
                "rv_floor": {"verdict": "pass"},
                "rvol_gate": {"verdict": "pass"},
            } for t in tickers},
        )
        # Spy on merge_bars to enforce the one-bar-at-a-time rule.
        real_merge = wd.merge_bars
        merge_calls: list[int] = []

        def spy_merge(existing, incoming, **kw):
            merge_calls.append(len(incoming))
            return real_merge(existing, incoming, **kw)

        monkeypatch.setattr(wd, "merge_bars", spy_merge)

        store = StateStore(tmp_cfg.state_dir)
        watchdog = Watchdog(tmp_cfg, client_factory=lambda: fake_client,
                            store=store)

        # Tick 1: warmup backfill (state starts empty).
        summary = await watchdog.tick_ticker(fake_client, "TST")
        assert summary["error"] is None
        assert summary["skipped"] is None
        state = store.get("TST")
        assert len(state.five_minute) >= tmp_cfg.min_5m_bars
        assert len(state.daily) >= tmp_cfg.min_daily_bars
        # State flushed to disk (sole-writer handoff).
        assert (tmp_cfg.state_dir / "TST.json").exists()

        # Tick 2: append 3 new bars → ingested one at a time.
        extra = walk_5m(3, seed=99)
        # Shift the extra walk past the fixture's tail (state indexes are
        # UTC after merge — convert before re-localizing to ET).
        tail = pd.Timestamp(state.five_minute.index[-1]).tz_convert(ET)
        extra.index = pd.date_range(tail + pd.Timedelta(minutes=5), periods=3,
                                    freq="5min", tz=ET)
        fake_client.five_minute.extend(bars_from_df(extra))
        merge_calls.clear()
        summary2 = await watchdog.tick_ticker(fake_client, "TST")
        assert summary2["bars_ingested"] == 3
        assert summary2["error"] is None
        # Every 5m merge carried exactly one bar (never batched).
        five_calls = [n for n in merge_calls if n >= 1]
        assert all(n == 1 for n in five_calls), merge_calls
        assert len(store.get("TST").runs) >= 1

    def test_paused_ticker_skipped(self, tmp_cfg: WatchdogConfig,
                                   fake_client: FakeRhClient,
                                   monkeypatch):
        import asyncio

        asyncio.run(self._paused_ticker_skipped(tmp_cfg, fake_client,
                                                monkeypatch))

    async def _paused_ticker_skipped(
        self, tmp_cfg: WatchdogConfig, fake_client: FakeRhClient,
        monkeypatch,
    ) -> None:
        monkeypatch.setattr(
            wl_mod, "run_gates",
            lambda tickers: {t: {
                "rv_floor": {"verdict": "drop"},
                "rvol_gate": {"verdict": "pass"},
            } for t in tickers},
        )
        watchdog = Watchdog(tmp_cfg, client_factory=lambda: fake_client)
        result = await watchdog.tick_once(["TST"])
        assert "gate-paused" in result["results"]["TST"]["skipped"]
        assert fake_client.calls == []  # no RH calls for paused tickers