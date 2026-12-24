"""Tests for the turtle-revol MCP daily state machine.

Covers the plan's test matrix (``.agents/plans/turtle_rev_mcp_plan.md``):

- ingest (D3): bounded-queue merge — trim at window bounds, correction
  replace on overlapping ts, gap append, interpolated flags.
- expiry rule (D6): weekday edges (Dec 23 → Dec 31; Friday run),
  ``next_trading_day`` hint handling (D12).
- run: candidates on burst/breakout conditions, ADX gate (trend/NaN),
  cooldown, slot exclusivity, changes diff.
- propose (D5): validation warnings (zero book, divergence, thin OI),
  blocking, state transitions.
- record_decision (D10): lifecycle transitions + events appended.
- StateStore (D11): lazy load, dirty tracking, flush-only-dirty, atomic
  write, shutdown flush hook, schema_version guard.
- speed: run < 100ms per ticker on 1,560 bars in-memory.

Fixtures are synthetic walks with truncation points chosen so the last
bar satisfies the signal condition (features are backward-looking, so
truncation preserves the signal-bar read). Daily fixtures are a smooth
sine (low ADX → RANGE) and a monotonic trend (ADX → 100 → TREND).
"""

from __future__ import annotations

import time
from datetime import date

import numpy as np
import pandas as pd
import pytest

from src.strategy.turtle_rev.daily import (
    evaluate_ticker,
    merge_bars,
    next_trading_day_default,
    resolve_target_expiry,
)
from src.strategy.turtle_rev.features import compute_oscillator_features
from src.strategy.turtle_rev.models import Position, TurtleConfig
from src.strategy.turtle_rev.store import (
    MAX_EVENTS,
    MAX_RUNS,
    StateSchemaError,
    StateStore,
)

ET = "America/New_York"

FREE_SLOTS = {
    "burst": False,
    "breakout": False,
    "underlying_breakout": False,
    "put_breakout": False,
    "hedge": False,
}


# ---------------------------------------------------------------------------
# Fixture builders
# ---------------------------------------------------------------------------


def walk_5m(n: int, seed: int, vol: float = 0.004) -> pd.DataFrame:
    """Synthetic 5m OHLCV walk (ET index, continuous 5min freq)."""
    rng = np.random.default_rng(seed)
    closes = 100.0 * np.exp(np.cumsum(rng.normal(0.0, vol, n)))
    idx = pd.date_range("2026-01-01", periods=n, freq="5min", tz=ET)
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


def _find_bar(n: int, seed: int, predicate) -> int:
    """First bar index (>= 250) satisfying ``predicate(feats.iloc[i])``."""
    df = walk_5m(n, seed)
    feats = compute_oscillator_features(df["close"].astype(float))
    for i in range(250, n):
        if predicate(feats.iloc[i]):
            return i
    raise AssertionError(f"no fixture bar found for seed {seed}")


def burst_bar(n: int = 800, seed: int = 1) -> int:
    """Bar where a burst fires within band with valid sigma."""
    return _find_bar(
        n,
        seed,
        lambda f: bool(f["burst"])
        and not bool(f["outside"])
        and f["sig_v"] == f["sig_v"]
        and f["sig_v"] > 0,
    )


def breakout_bar(n: int = 800, seed: int = 1) -> int:
    """Bar with >= 2 consecutive closes outside the bound."""
    return _find_bar(n, seed, lambda f: int(f["consec_outside"]) >= 2)


def daily_ohlc(closes: np.ndarray, start: str = "2025-11-01") -> pd.DataFrame:
    """Daily OHLCV frame from a close path (UTC date index).

    Starts in Nov 2025 so Wilder ADX(14) is valid (~bar 26) before the
    5m fixtures' Jan 2026 span — the mapped ADX must not be NaN.
    """
    c = pd.Series(closes)
    o = c.shift(1).fillna(closes[0])
    hi = pd.concat([o, c], axis=1).max(axis=1) * 1.001
    lo = pd.concat([o, c], axis=1).min(axis=1) * 0.999
    idx = pd.date_range(start, periods=len(closes), freq="1D", tz="UTC")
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


def sine_daily(n: int = 80) -> pd.DataFrame:
    """Smooth oscillation, no trend → low ADX → RANGE regime."""
    k = np.arange(n)
    return daily_ohlc(100.0 + 2.0 * np.sin(2 * np.pi * k / 10.0))


def trend_daily(n: int = 80) -> pd.DataFrame:
    """Monotonic +1%/day → ADX → 100 → TREND regime."""
    k = np.arange(n)
    return daily_ohlc(100.0 * (1.01 ** k))


def bars_from_df(df: pd.DataFrame) -> list[dict]:
    """Bar frame → RH-style wire records (for the ingest tool)."""
    out = df.reset_index(names="begins_at")
    out["begins_at"] = out["begins_at"].map(lambda ts: ts.isoformat())
    return out.to_dict("records")


def ingest_fixture(srv, ticker: str = "TST", five_minute=None, daily=None) -> None:
    """Ingest fixture bars through the server tool."""
    if five_minute is not None:
        srv.ingest_bars(ticker, "five_minute", bars_from_df(five_minute))
    if daily is not None:
        srv.ingest_bars(ticker, "daily", bars_from_df(daily))


# ---------------------------------------------------------------------------
# Ingest (D3) — bounded-queue merge
# ---------------------------------------------------------------------------


def _day_bars(dates: list[str], close0: float = 100.0) -> pd.DataFrame:
    """Two 5m bars per ET date (window logic counts distinct dates)."""
    idx = pd.to_datetime([f"{d}T14:00:00" for d in dates]).tz_localize(ET).union(
        pd.to_datetime([f"{d}T14:05:00" for d in dates]).tz_localize(ET)
    )
    idx = idx.sort_values()
    closes = np.linspace(close0, close0 + 10.0, len(idx))
    return pd.DataFrame(
        {
            "open": closes,
            "high": closes * 1.001,
            "low": closes * 0.999,
            "close": closes,
            "volume": np.full(len(idx), 1e4),
            "interpolated": False,
        },
        index=idx,
    )


class TestMergeBars:
    """D3: enqueue RH latest, dequeue oldest."""

    def test_trims_to_window_at_bounds(self):
        """25 trading days in → keep only the newest 20 distinct ET dates."""
        dates = [f"2026-01-{d:02d}" for d in range(1, 26)]  # 25 dates
        existing = _day_bars(dates)
        merged = merge_bars(
            existing.iloc[:0],  # empty
            bars_from_df(existing),
            interval="five_minute",
            window_5m_days=20,
            window_daily_bars=250,
        )
        et_dates = merged.index.tz_convert(ET).normalize().unique()
        assert len(et_dates) == 20
        # newest date retained, oldest 5 dequeued (Jan 1-5 gone, Jan 6+ kept)
        assert merged.index[-1] == existing.index[-1]
        assert merged.index[0] >= pd.Timestamp("2026-01-06", tz=ET)
        assert pd.Timestamp("2026-01-05", tz=ET) not in set(
            merged.index.tz_convert(ET).normalize()
        )

    def test_enqueue_latest_dequeue_oldest(self):
        """New bars append at the tail; the front dequeues past the window."""
        old_dates = [f"2026-01-{d:02d}" for d in range(1, 21)]  # 20 dates stored
        existing = _day_bars(old_dates)
        new_dates = [f"2026-01-{d:02d}" for d in range(26, 31)]  # 5 new dates
        incoming = _day_bars(new_dates, close0=200.0)
        merged = merge_bars(
            existing,
            bars_from_df(incoming),
            interval="five_minute",
            window_5m_days=20,
            window_daily_bars=250,
        )
        et_dates = merged.index.tz_convert(ET).normalize().unique()
        assert len(et_dates) == 20
        # oldest 5 dates dequeued, newest 5 appended
        assert merged.index[-1] == incoming.index[-1]
        assert pd.Timestamp("2026-01-05", tz=ET) not in set(
            merged.index.tz_convert(ET).normalize()
        )
        assert pd.Timestamp("2026-01-06", tz=ET) in set(
            merged.index.tz_convert(ET).normalize()
        )

    def test_correction_replaces_overlapping_ts(self):
        """Incoming bars replace existing timestamps (corrections win)."""
        existing = _day_bars(["2026-01-05", "2026-01-06"])
        incoming_records = bars_from_df(existing)
        # Correct the first bar's close.
        incoming_records[0]["close"] = 999.0
        incoming_records[0]["high"] = 999.0
        merged = merge_bars(
            existing,
            incoming_records,
            interval="five_minute",
            window_5m_days=20,
            window_daily_bars=250,
        )
        assert merged["close"].iloc[0] == 999.0
        assert len(merged) == len(existing)  # no duplicates

    def test_gap_case_appends_in_order(self):
        """A gap between existing tail and incoming head appends sorted."""
        existing = _day_bars(["2026-01-05"])
        incoming = _day_bars(["2026-01-09"], close0=200.0)
        merged = merge_bars(
            existing,
            bars_from_df(incoming),
            interval="five_minute",
            window_5m_days=20,
            window_daily_bars=250,
        )
        assert len(merged) == 4
        assert merged.index.is_monotonic_increasing
        assert merged.index[-1] == incoming.index[-1]

    def test_interpolated_flags_preserved(self):
        """5m interpolated flags survive the merge; daily has no such col."""
        existing = _day_bars(["2026-01-05", "2026-01-06"])
        incoming = bars_from_df(existing.iloc[2:])
        incoming[0]["interpolated"] = True
        merged = merge_bars(
            existing,
            incoming,
            interval="five_minute",
            window_5m_days=20,
            window_daily_bars=250,
        )
        assert bool(merged["interpolated"].iloc[2]) is True
        assert bool(merged["interpolated"].iloc[0]) is False

        daily = daily_ohlc(np.linspace(100, 110, 30))
        merged_day = merge_bars(
            daily.iloc[:0],
            bars_from_df(daily),
            interval="daily",
            window_5m_days=20,
            window_daily_bars=250,
        )
        assert "interpolated" not in merged_day.columns

    def test_daily_trim_to_250_bars(self):
        """Daily window is a bar count (250), newest retained."""
        daily = daily_ohlc(np.linspace(100, 200, 300))
        merged = merge_bars(
            daily,
            [],
            interval="daily",
            window_5m_days=20,
            window_daily_bars=250,
        )
        assert len(merged) == 250
        assert merged.index[-1] == daily.index[-1]

    def test_rejects_bad_interval(self):
        with pytest.raises(ValueError, match="interval"):
            merge_bars(
                _day_bars(["2026-01-05"]).iloc[:0],
                [],
                interval="hourly",
                window_5m_days=20,
                window_daily_bars=250,
            )


# ---------------------------------------------------------------------------
# Expiry resolution (D6 / D12)
# ---------------------------------------------------------------------------


class TestExpiryResolution:
    """D6: 2 DTE = first listed strictly after next trading day."""

    def test_dec23_example(self):
        """Dec 23 run: next td Dec 24 → first expiry after that = Dec 31."""
        expiry, rule = resolve_target_expiry(
            sleeve="burst",
            dte_target=2,
            listed_expirations=["2026-12-24", "2026-12-31", "2027-01-08"],
            as_of_date=date(2026, 12, 23),
            next_trading_day="2026-12-24",
        )
        assert expiry == "2026-12-31"
        assert rule == "range_2dte"

    def test_friday_run_skips_weekend(self):
        """Friday as_of, no hint → next td Monday; strictly after it."""
        expiry, _ = resolve_target_expiry(
            sleeve="burst",
            dte_target=2,
            listed_expirations=["2027-01-11", "2027-01-15"],
            as_of_date=date(2027, 1, 8),  # Friday
        )
        assert expiry == "2027-01-15"

    def test_hint_changes_resolution(self):
        """D12 hint (holiday discovery) overrides the weekend fallback."""
        listed = ["2027-01-12", "2027-01-15"]
        # No hint: next td = Mon Jan 11 → first after = Jan 12.
        expiry_no_hint, _ = resolve_target_expiry(
            sleeve="burst", dte_target=2, listed_expirations=listed,
            as_of_date=date(2027, 1, 8),
        )
        # Hint: Mon Jan 11 is a holiday → next td Tue Jan 12 → Jan 15.
        expiry_hint, _ = resolve_target_expiry(
            sleeve="burst", dte_target=2, listed_expirations=listed,
            as_of_date=date(2027, 1, 8), next_trading_day="2027-01-13",
        )
        assert expiry_no_hint == "2027-01-12"
        assert expiry_hint == "2027-01-15"

    def test_breakout_nearest_ge_target(self):
        """30 DTE breakout: nearest listed with DTE >= 30 (dry-run default)."""
        expiry, rule = resolve_target_expiry(
            sleeve="breakout",
            dte_target=30,
            listed_expirations=["2026-12-24", "2026-12-31", "2027-01-22", "2027-02-05"],
            as_of_date=date(2026, 12, 23),
        )
        assert expiry == "2027-01-22"  # exactly 30 days out
        assert rule == "nearest_ge_target"

    def test_no_listed_expirations_unresolved(self):
        expiry, rule = resolve_target_expiry(
            sleeve="burst", dte_target=2, listed_expirations=None,
            as_of_date=date(2026, 12, 23),
        )
        assert expiry is None
        assert rule == "range_2dte"

    def test_stock_sleeve_no_expiry(self):
        expiry, rule = resolve_target_expiry(
            sleeve="underlying_breakout", dte_target=0,
            listed_expirations=["2026-12-31"], as_of_date=date(2026, 12, 23),
        )
        assert expiry is None and rule is None

    def test_next_trading_day_default_weekdays(self):
        assert next_trading_day_default(date(2026, 12, 23)) == date(2026, 12, 24)  # Wed→Thu
        assert next_trading_day_default(date(2027, 1, 8)) == date(2027, 1, 11)  # Fri→Mon
        assert next_trading_day_default(date(2027, 1, 9)) == date(2027, 1, 11)  # Sat→Mon


# ---------------------------------------------------------------------------
# Engine: evaluate_ticker
# ---------------------------------------------------------------------------


def _eval(five_minute, daily, *, config=None, positions=None, slots=None,
          cooldowns=None, prev_run=None, listed_expirations=None,
          next_trading_day=None, now="2026-01-05T21:30:00+00:00"):
    return evaluate_ticker(
        ticker="TST",
        five_minute=five_minute,
        daily=daily,
        config=config or TurtleConfig(),
        positions=positions or [],
        slots=slots or dict(FREE_SLOTS),
        cooldowns=cooldowns if cooldowns is not None else {"burst_last_entry_ts": None},
        prev_run=prev_run,
        listed_expirations=listed_expirations,
        next_trading_day=next_trading_day,
        now=now,
    )


class TestEvaluateTicker:
    """Signal scan, gates, cooldowns, slots, changes diff."""

    def test_burst_candidate_emitted(self):
        """Burst within band + RANGE regime → burst call/put candidate."""
        i = burst_bar()
        fm = walk_5m(i + 1, 1)
        out = _eval(fm, sine_daily())
        assert len(out.signal_candidates) == 1
        c = out.signal_candidates[0]
        assert c.sleeve == "burst"
        assert c.instrument == "option"
        assert c.type in ("call", "put")
        assert c.pricing == "synthetic_bs"
        assert c.synthetic.premium_est > 0
        assert c.synthetic.contracts_est >= 1
        assert c.target_dte == 2
        # Cooldown set on emission (mirrors backtest entry).
        assert out.cooldowns["burst_last_entry_ts"] == out.market["as_of_bar"]
        assert any(e["type"] == "cooldown_set" for e in out.events)
        assert any(e["type"] == "signal" for e in out.events)

    def test_breakout_candidate_emitted(self):
        """>= 2 consecutive outside-bound closes + ADX >= 30 → breakout candidate."""
        i = breakout_bar()
        fm = walk_5m(i + 1, 1)
        out = _eval(fm, trend_daily())  # ADX → 100 ≥ breakout_adx_min
        assert out.regime["adx"] >= 30
        sleeves = [c.sleeve for c in out.signal_candidates]
        assert "breakout" in sleeves
        c = next(c for c in out.signal_candidates if c.sleeve == "breakout")
        assert c.target_dte == 30
        assert c.target_delta == 0.30

    def test_adx_gate_blocks_breakout_in_range(self):
        """Low ADX (sine → RANGE) blocks the breakout sleeve (gate >= 30)."""
        i = breakout_bar()
        fm = walk_5m(i + 1, 1)
        out = _eval(fm, sine_daily())
        assert out.regime["adx"] < 30
        assert not any(c.sleeve == "breakout" for c in out.signal_candidates)

    def test_adx_nan_blocks_breakout(self):
        """No daily bars → ADX NaN → breakout gated off (fails closed)."""
        i = breakout_bar()
        fm = walk_5m(i + 1, 1)
        out = _eval(fm, daily_ohlc(np.full(5, 100.0)).iloc[:0])
        assert out.regime["adx"] is None
        assert not any(c.sleeve == "breakout" for c in out.signal_candidates)

    def test_adx_gate_blocks_burst_in_trend(self):
        """Trend regime (ADX 100 ≥ 20) blocks the burst sleeve."""
        i = burst_bar()
        fm = walk_5m(i + 1, 1)
        out = _eval(fm, trend_daily())
        assert out.regime["class"] == "TREND"
        assert out.regime["adx"] >= 20
        assert not any(c.sleeve == "burst" for c in out.signal_candidates)

    def test_adx_nan_blocks_burst(self):
        """No daily bars → ADX NaN → regime UNKNOWN → burst gated off."""
        i = burst_bar()
        fm = walk_5m(i + 1, 1)
        out = _eval(fm, daily_ohlc(np.full(5, 100.0)).iloc[:0])
        assert out.regime["class"] == "UNKNOWN"
        assert out.regime["adx"] is None
        assert not any(c.sleeve == "burst" for c in out.signal_candidates)

    def test_cooldown_blocks_burst(self):
        """Burst within the cooldown window (12 bars) does not re-fire."""
        i = burst_bar()
        fm = walk_5m(i + 1, 1)
        recent = fm.index[-7]  # 6 bars back → inside cooldown
        out = _eval(fm, sine_daily(), cooldowns={"burst_last_entry_ts": str(recent)})
        assert not any(c.sleeve == "burst" for c in out.signal_candidates)

        old = fm.index[-14]  # 13 bars back → cooldown expired
        out2 = _eval(fm, sine_daily(), cooldowns={"burst_last_entry_ts": str(old)})
        assert any(c.sleeve == "burst" for c in out2.signal_candidates)

    def test_slot_exclusivity(self):
        """An occupied burst slot suppresses the burst candidate."""
        i = burst_bar()
        fm = walk_5m(i + 1, 1)
        slots = dict(FREE_SLOTS, burst=True)
        out = _eval(fm, sine_daily(), slots=slots)
        assert not any(c.sleeve == "burst" for c in out.signal_candidates)

    def test_insufficient_bars_raises(self):
        fm = walk_5m(100, 1)
        with pytest.raises(ValueError, match="insufficient 5m bars"):
            _eval(fm, sine_daily())

    def test_changes_diff_first_run(self):
        """First run: no slot/status diffs (no baseline)."""
        i = burst_bar()
        out = _eval(walk_5m(i + 1, 1), sine_daily())
        assert out.changes["slots_changed"] == []
        assert out.changes["positions_status_changed"] == []
        assert len(out.changes["new_signals"]) == len(out.signal_candidates)

    def test_changes_diff_second_run(self):
        """Second run diffs slots/statuses vs the previous run snapshot."""
        i = burst_bar()
        fm = walk_5m(i + 1, 1)
        out1 = _eval(fm, sine_daily())
        # Simulate a proposal landing between runs: slot reserved, position open.
        pos = Position(
            id="P1", ticker="TST", mode="burst", instrument="option", type="call",
            direction=1, strike=100.0, dte_target=2, target_expiry="2026-02-01",
            budget=2000, contracts_est=1, entry_ts=str(fm.index[-1]),
            entry_spot=100.0, status="open",
            synthetic={"spot": 100.0, "premium_est": 1.0, "contracts_est": 1,
                       "as_of_bar": str(fm.index[-1])},
            created_at="2026-01-05T21:30:00+00:00",
        )
        out2 = _eval(
            fm, sine_daily(),
            positions=[pos],
            slots=dict(FREE_SLOTS, burst=True),
            cooldowns=out1.cooldowns,
            prev_run=out1.run_entry,
        )
        assert out2.changes["slots_changed"] == ["burst"]
        assert out2.changes["positions_status_changed"] == ["P1"]
        assert out2.changes["new_signals"] == []  # cooldown blocks re-fire

    def test_exit_candidate_tp(self):
        """A position whose synthetic mark runs +70% emits a tp exit."""
        i = breakout_bar()
        fm = walk_5m(i + 1, 1)
        # Position entered 50 bars ago; force a big adverse→favorable move
        # by setting a low synthetic entry premium so any mark TPs.
        entry_ts = str(fm.index[-51])
        pos = Position(
            id="P2", ticker="TST", mode="burst", instrument="option", type="call",
            direction=1, strike=50.0, dte_target=2, target_expiry="2027-06-01",
            budget=2000, contracts_est=1, entry_ts=entry_ts,
            entry_spot=float(fm["close"].iloc[-51]), status="open",
            synthetic={"spot": 100.0, "premium_est": 0.01, "contracts_est": 1,
                       "as_of_bar": entry_ts},
            created_at="2026-01-05T21:30:00+00:00",
        )
        out = _eval(fm, sine_daily(), positions=[pos])
        reasons = [ec["reason"] for ec in out.exit_candidates]
        assert "tp" in reasons
        assert pos.exit_candidate is not None
        assert pos.exit_candidate["reason"] == "tp"
        assert any(e["type"] == "exit_candidate" for e in out.events)

    def test_breakout_position_no_bo_failed_exit(self):
        """Breakout options have no band-reentry exit — bo_failed never fires."""
        i = breakout_bar()
        fm = walk_5m(i + 1, 1)
        entry_ts = str(fm.index[-51])
        pos = Position(
            id="PBO", ticker="TST", mode="breakout", instrument="option",
            type="call", direction=1, strike=100.0, dte_target=30,
            target_expiry="2027-06-01", budget=5000, contracts_est=1,
            entry_ts=entry_ts, entry_spot=float(fm["close"].iloc[-51]),
            status="open",
            synthetic={"spot": 100.0, "premium_est": 26.0, "contracts_est": 1,
                       "as_of_bar": entry_ts},
            created_at="2026-01-05T21:30:00+00:00",
        )
        # Sanity: the oscillator DID re-enter the band after entry — the
        # old code would have emitted bo_failed on that bar.
        feats = compute_oscillator_features(fm["close"].astype(float))
        outside = feats["outside"].fillna(False).to_numpy(bool)
        entry_pos = int(fm.index.get_loc(pd.Timestamp(entry_ts)))
        assert (~outside[entry_pos + 1:]).any(), "fixture lacks a band re-entry"
        out = _eval(fm, sine_daily(), positions=[pos])
        reasons = [ec["reason"] for ec in out.exit_candidates]
        assert "bo_failed" not in reasons

    def test_breakout_trailing_stop_exit(self):
        """Breakout position marking up then down >15% from peak → trail_sl.

        Controlled path: noise warmup, ramp 100→132, decline →95. Deep-ITM
        call (strike 50) so the mark tracks spot; entry_ref 54 sits below
        the ramp peak (no tp at +70% = 91.8) and above the trail level.
        """
        rng = np.random.default_rng(42)
        n_warm, n_up, n_dn = 250, 50, 100
        warm = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.002, n_warm)))
        up = np.linspace(warm[-1], 132.0, n_up + 1)[1:]
        dn = np.linspace(132.0, 95.0, n_dn + 1)[1:]
        closes = np.concatenate([warm, up, dn])
        idx = pd.date_range("2026-01-01", periods=len(closes), freq="5min", tz=ET)
        fm = pd.DataFrame(
            {
                "open": closes, "high": closes * 1.001, "low": closes * 0.999,
                "close": closes, "volume": np.full(len(closes), 5e4),
                "interpolated": False,
            },
            index=idx,
        )
        entry_ts = str(fm.index[n_warm])
        pos = Position(
            id="PTR", ticker="TST", mode="breakout", instrument="option",
            type="call", direction=1, strike=50.0, dte_target=30,
            target_expiry="2027-06-01", budget=5000, contracts_est=1,
            entry_ts=entry_ts, entry_spot=float(fm["close"].iloc[n_warm]),
            status="open",
            synthetic={"spot": float(fm["close"].iloc[n_warm]),
                       "premium_est": 54.0, "contracts_est": 1,
                       "as_of_bar": entry_ts},
            created_at="2026-01-05T21:30:00+00:00",
        )
        out = _eval(fm, sine_daily(), positions=[pos])
        assert pos.exit_candidate is not None, "trail never fired"
        assert pos.exit_candidate["reason"] == "trail_sl"
        assert any(ec["reason"] == "trail_sl" for ec in out.exit_candidates)

    def test_exit_candidate_first_trigger_sticks(self):
        """Once an exit_candidate is set, later runs don't overwrite it."""
        i = breakout_bar()
        fm = walk_5m(i + 1, 1)
        pos = Position(
            id="P3", ticker="TST", mode="burst", instrument="option", type="call",
            direction=1, strike=50.0, dte_target=2, target_expiry="2027-06-01",
            budget=2000, contracts_est=1, entry_ts=str(fm.index[-51]),
            entry_spot=100.0, status="open",
            synthetic={"spot": 100.0, "premium_est": 0.01, "contracts_est": 1,
                       "as_of_bar": str(fm.index[-51])},
            created_at="2026-01-05T21:30:00+00:00",
        )
        _eval(fm, sine_daily(), positions=[pos])
        first = dict(pos.exit_candidate)
        out2 = _eval(fm, sine_daily(), positions=[pos],
                     now="2026-01-05T21:35:00+00:00")
        assert pos.exit_candidate == first  # unchanged
        # No new exit_candidate emitted for the same position.
        assert all(ec["position_id"] != "P3" for ec in out2.exit_candidates)


# ---------------------------------------------------------------------------
# Server flow: propose (D5) + record_decision (D10)
# ---------------------------------------------------------------------------


@pytest.fixture()
def srv(tmp_path, monkeypatch):
    """Server module with its store pointed at a temp dir."""
    from src.mcp import turtle_server

    monkeypatch.setattr(turtle_server, "store", StateStore(tmp_path / "state"))
    return turtle_server


@pytest.fixture()
def burst_candidate(srv):
    """Ingest + run a burst fixture; return (candidate dict, ticker)."""
    ticker = "BURST"
    i = burst_bar()
    ingest_fixture(srv, ticker, five_minute=walk_5m(i + 1, 1), daily=sine_daily())
    r = srv.run([ticker])
    cands = r["results"][ticker]["signal_candidates"]
    assert len(cands) >= 1, r["errors"]
    return cands[0], ticker


class TestPropose:
    """D5 validation: blocks vs warnings; state transitions."""

    def test_clean_quote_proposes_without_warnings(self, srv, burst_candidate):
        cand, ticker = burst_candidate
        prem = cand["synthetic"]["premium_est"]
        p = srv.propose(ticker, cand["id"], {
            "contract_id": "c1", "occ": "X", "mark": prem,
            "bid": prem * 0.98, "ask": prem * 1.02,
            "iv": 0.3, "delta": 0.4, "oi": 500, "volume": 100,
        })
        assert p["status"] == "proposed"
        assert p["live"]["warnings"] == []
        assert srv.store.get(ticker).slots["burst"] is True
        # Candidate consumed.
        assert srv.store.get(ticker).signal_candidates == []

    def test_zero_book_blocked(self, srv, burst_candidate):
        cand, ticker = burst_candidate
        r = srv.propose(ticker, cand["id"], {
            "contract_id": "c1", "mark": 1.0, "bid": 0.0, "ask": 1.2,
        })
        assert r["error"] == "blocked"
        assert any("book closed" in b for b in r["reasons"])
        assert srv.store.get(ticker).open_positions == []

    def test_untradable_blocked(self, srv, burst_candidate):
        cand, ticker = burst_candidate
        r = srv.propose(ticker, cand["id"], {
            "contract_id": "c1", "mark": 1.0, "bid": 0.9, "ask": 1.1,
            "tradable": False,
        })
        assert r["error"] == "blocked"
        assert any("tradability" in b for b in r["reasons"])

    def test_warnings_do_not_block(self, srv, burst_candidate):
        """Divergence, thin OI/volume, wide spread → warnings, not blocks."""
        cand, ticker = burst_candidate
        prem = cand["synthetic"]["premium_est"]
        p = srv.propose(ticker, cand["id"], {
            "contract_id": "c1", "mark": prem * 3.0,  # >50% divergence
            "bid": prem * 2.0, "ask": prem * 4.5,  # wide spread
            "oi": 10, "volume": 5,
        })
        assert p["status"] == "proposed"
        w = " ".join(p["live"]["warnings"])
        assert "divergence" in w
        assert "OI" in w
        assert "volume" in w
        assert "spread" in w

    def test_unknown_candidate_errors(self, srv, burst_candidate):
        _, ticker = burst_candidate
        r = srv.propose(ticker, "NOPE", {"contract_id": "c", "mark": 1, "bid": 1, "ask": 1})
        assert "error" in r and "unknown candidate" in r["error"]

    def test_propose_auto_flushes(self, srv, burst_candidate, tmp_path):
        """D13: propose persists the ticker immediately."""
        cand, ticker = burst_candidate
        prem = cand["synthetic"]["premium_est"]
        srv.propose(ticker, cand["id"], {
            "contract_id": "c1", "mark": prem, "bid": prem * 0.99,
            "ask": prem * 1.01, "oi": 500, "volume": 100,
        })
        assert (tmp_path / "state" / f"{ticker}.json").exists()


class TestRunTool:
    """run tool behavior: per-ticker isolation, knob application."""

    def test_bad_knobs_isolated_per_ticker(self, srv):
        """An invalid knob value errors that ticker only; others proceed."""
        i = burst_bar()
        fm = walk_5m(i + 1, 1)
        ingest_fixture(srv, "GOOD", five_minute=fm, daily=sine_daily())
        ingest_fixture(srv, "BAD", five_minute=fm, daily=sine_daily())
        r = srv.run(
            ["GOOD", "BAD"],
            knobs={"GOOD": {"bound_mult": 2.5}, "BAD": {"osc_span": "abc"}},
        )
        assert "GOOD" in r["results"]
        assert "BAD" in r["errors"]
        # GOOD's knobs applied and recorded.
        assert srv.store.get("GOOD").config.bound_mult == 2.5

    def test_knobs_changed_event_on_change(self, srv):
        """D8: a knob change raises a knobs_changed event."""
        i = burst_bar()
        fm = walk_5m(i + 1, 1)
        ingest_fixture(srv, "KNB", five_minute=fm, daily=sine_daily())
        srv.run(["KNB"], knobs={"KNB": {"osc_span": 24}})
        types = [e["type"] for e in srv.store.get("KNB").events]
        assert "knobs_changed" in types
        # Re-running with the same knobs → no second event.
        srv.run(["KNB"], knobs={"KNB": {"osc_span": 24}})
        types2 = [e["type"] for e in srv.store.get("KNB").events]
        assert types2.count("knobs_changed") == 1


class TestRecordDecision:
    """D10 lifecycle: approve/reject/close + events + slot release."""

    def _propose(self, srv, cand, ticker):
        prem = cand["synthetic"]["premium_est"]
        return srv.propose(ticker, cand["id"], {
            "contract_id": "c1", "mark": prem, "bid": prem * 0.99,
            "ask": prem * 1.01, "oi": 500, "volume": 100,
        })

    def test_approve_requires_fill(self, srv, burst_candidate):
        cand, ticker = burst_candidate
        p = self._propose(srv, cand, ticker)
        r = srv.record_decision(ticker, p["id"], "approve")
        assert "error" in r and "fill" in r["error"]

    def test_approve_opens_and_logs(self, srv, burst_candidate):
        cand, ticker = burst_candidate
        p = self._propose(srv, cand, ticker)
        r = srv.record_decision(ticker, p["id"], "approve",
                                {"premium": 1.23, "contracts": 2, "as_of": "t"})
        assert r["status"] == "open"
        assert r["fill"]["premium"] == 1.23
        types = [e["type"] for e in srv.store.get(ticker).events]
        assert "proposal" in types and "decision" in types and "opened" in types

    def test_approve_wrong_status_errors(self, srv, burst_candidate):
        cand, ticker = burst_candidate
        p = self._propose(srv, cand, ticker)
        srv.record_decision(ticker, p["id"], "approve", {"premium": 1.0})
        r = srv.record_decision(ticker, p["id"], "approve", {"premium": 1.0})
        assert "error" in r

    def test_reject_releases_slot(self, srv, burst_candidate):
        cand, ticker = burst_candidate
        p = self._propose(srv, cand, ticker)
        r = srv.record_decision(ticker, p["id"], "reject")
        assert r["status"] == "rejected"
        assert srv.store.get(ticker).slots["burst"] is False
        types = [e["type"] for e in srv.store.get(ticker).events]
        assert "decision" in types

    def test_close_requires_open(self, srv, burst_candidate):
        cand, ticker = burst_candidate
        p = self._propose(srv, cand, ticker)
        r = srv.record_decision(ticker, p["id"], "close", {"premium": 1.0})
        assert "error" in r  # proposed → cannot close

    def test_close_logs_reason_and_releases_slot(self, srv, burst_candidate):
        cand, ticker = burst_candidate
        p = self._propose(srv, cand, ticker)
        srv.record_decision(ticker, p["id"], "approve", {"premium": 1.0})
        r = srv.record_decision(ticker, p["id"], "close",
                                {"premium": 2.0, "contracts": 1})
        assert r["status"] == "closed"
        assert r["exit"]["reason"] == "manual"  # no exit candidate fired
        assert srv.store.get(ticker).slots["burst"] is False
        types = [e["type"] for e in srv.store.get(ticker).events]
        assert "closed" in types

    def test_decision_auto_flushes(self, srv, burst_candidate, tmp_path):
        cand, ticker = burst_candidate
        p = self._propose(srv, cand, ticker)
        srv.store._dirty.clear()  # isolate: only the decision should flush
        srv.record_decision(ticker, p["id"], "reject")
        assert (tmp_path / "state" / f"{ticker}.json").exists()


# ---------------------------------------------------------------------------
# StateStore (D11)
# ---------------------------------------------------------------------------


class TestStateStore:
    """Lazy load, dirty tracking, atomic flush, schema guard."""

    def test_lazy_load_fresh_state(self, tmp_path):
        store = StateStore(tmp_path / "state")
        st = store.get("NEW")
        assert st.ticker == "NEW"
        assert st.config == TurtleConfig()
        assert not (tmp_path / "state" / "NEW.json").exists()  # nothing written
        assert store.dirty_tickers() == []

    def test_dirty_tracking_and_flush_clears(self, tmp_path):
        store = StateStore(tmp_path / "state")
        store.get("AAA")
        store.touch("AAA")
        assert store.is_dirty("AAA")
        result = store.flush()
        assert result["flushed"] == ["AAA"]
        assert result["bytes"] > 0
        assert not store.is_dirty("AAA")
        assert (tmp_path / "state" / "AAA.json").exists()

    def test_flush_writes_only_dirty(self, tmp_path):
        store = StateStore(tmp_path / "state")
        store.get("AAA")
        store.get("BBB")
        store.touch("AAA")
        store.flush()
        assert (tmp_path / "state" / "AAA.json").exists()
        assert not (tmp_path / "state" / "BBB.json").exists()

    def test_atomic_write_no_tmp_leftovers(self, tmp_path):
        store = StateStore(tmp_path / "state")
        store.get("AAA")
        store.touch("AAA")
        store.flush()
        leftovers = list((tmp_path / "state").glob("*.tmp"))
        assert leftovers == []
        import json

        data = json.loads((tmp_path / "state" / "AAA.json").read_text())
        assert data["schema_version"] == 1
        assert data["ticker"] == "AAA"

    def test_schema_version_guard(self, tmp_path):
        import json

        d = tmp_path / "state"
        d.mkdir(parents=True)
        (d / "OLD.json").write_text(json.dumps({"ticker": "OLD", "schema_version": 999}))
        store = StateStore(d)
        with pytest.raises(StateSchemaError, match="schema_version"):
            store.get("OLD")

    def test_roundtrip_preserves_state(self, tmp_path):
        store = StateStore(tmp_path / "state")
        st = store.get("RT")
        st.config = TurtleConfig(bound_mult=2.5, osc_span=24)
        st.five_minute = walk_5m(300, 3)
        st.daily = sine_daily(40)
        st.open_positions = [
            Position(
                id="RT-1", ticker="RT", mode="burst", instrument="option",
                type="call", direction=1, strike=100.0, dte_target=2,
                target_expiry="2026-02-01", budget=2000, contracts_est=1,
                entry_ts="2026-01-02T15:00:00+00:00", entry_spot=100.0,
                status="proposed",
                synthetic={"spot": 100.0, "premium_est": 1.0, "contracts_est": 1,
                           "as_of_bar": "2026-01-02T15:00:00+00:00"},
                created_at="2026-01-02T15:00:00+00:00",
            )
        ]
        store.add_events("RT", [{"ts": "t", "bar_ts": None, "type": "ingest", "detail": {}}])
        store.add_run("RT", {"generated_at": "t", "spot": 100.0})
        store.touch("RT")
        store.flush()

        store2 = StateStore(tmp_path / "state")
        st2 = store2.get("RT")
        assert st2.config.bound_mult == 2.5
        assert st2.config.osc_span == 24
        assert len(st2.five_minute) == 300
        assert len(st2.daily) == 40
        assert st2.open_positions[0].id == "RT-1"
        assert st2.open_positions[0].status == "proposed"
        assert len(st2.events) == 1
        assert len(st2.runs) == 1
        assert st2.five_minute.index[-1] == st.five_minute.index[-1]

    def test_caps_enforced(self, tmp_path):
        store = StateStore(tmp_path / "state")
        for i in range(MAX_EVENTS + 50):
            store.add_events("CAP", [{"ts": f"t{i}", "type": "x", "detail": {}}])
        for i in range(MAX_RUNS + 10):
            store.add_run("CAP", {"generated_at": f"t{i}"})
        st = store.get("CAP")
        assert len(st.events) == MAX_EVENTS
        assert len(st.runs) == MAX_RUNS
        assert st.events[-1]["ts"] == f"t{MAX_EVENTS + 49}"  # newest kept

    def test_shutdown_flush_hook(self, srv, tmp_path):
        """shutdown_flush() persists dirty tickers (close hook)."""
        srv.store.get("SH")
        srv.store.touch("SH")
        result = srv.shutdown_flush()
        assert result["flushed"] == ["SH"]
        assert (tmp_path / "state" / "SH.json").exists()


# ---------------------------------------------------------------------------
# Speed (D7): run < 100ms per ticker on a full window
# ---------------------------------------------------------------------------


def test_run_speed_under_100ms():
    """evaluate_ticker on ~1,560 bars stays in the millisecond range."""
    fm = walk_5m(1560, 42, vol=0.003)
    daily = sine_daily(80)
    _eval(fm, daily)  # warm-up (pandas internals)
    t0 = time.perf_counter()
    _eval(fm, daily)
    dt = (time.perf_counter() - t0) * 1000
    assert dt < 100.0, f"run took {dt:.1f}ms (> 100ms budget, D7)"