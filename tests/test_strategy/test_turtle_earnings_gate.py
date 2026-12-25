"""Tests for the earnings blackout gate (src/strategy/turtle/earnings_gate.py).

Covers: trading-day distance, RH payload parsing (reported vs scheduled),
the both-sides blackout window, and the run() orchestration with injected
payloads (no RH auth in tests).
"""

from __future__ import annotations

from datetime import date

import pytest

from src.strategy.turtle.earnings_gate import (
    earnings_verdict,
    parse_entries,
    run,
    trading_days_between,
)

# A Wednesday — no holiday ambiguity inside the test windows.
TODAY = date(2026, 12, 23)  # Wednesday


def _payload(*entries: tuple[str, str | None]) -> dict:
    """Build a get_earnings_results payload: (date, actual_eps|None)."""
    return {"results": [
        {"symbol": "X", "eps": {"estimate": "1.0", "actual": actual},
         "report": {"date": d, "timing": "pm", "verified": actual is not None}}
        for d, actual in entries
    ]}


# ---------------------------------------------------------------------------
# trading_days_between

def test_trading_days_between_basic():
    assert trading_days_between(date(2026, 12, 21), date(2026, 12, 23)) == 2  # Mon->Wed
    assert trading_days_between(TODAY, TODAY) == 0
    assert trading_days_between(date(2026, 12, 23), date(2026, 12, 18)) == -3


def test_trading_days_between_skips_weekend():
    # Friday -> next Monday = 1 trading day
    assert trading_days_between(date(2026, 12, 18), date(2026, 12, 21)) == 1


# ---------------------------------------------------------------------------
# parse_entries

def test_parse_entries_splits_reported_and_scheduled():
    p = _payload(("2026-09-30", "33.42"), ("2026-12-17", "39.93"),
                 ("2027-03-17", None))
    last, nxt = parse_entries(p)
    assert last == date(2026, 12, 17)
    assert nxt == date(2027, 3, 17)


def test_parse_entries_only_reported():
    p = _payload(("2026-09-30", "33.42"), ("2026-12-17", "39.93"))
    last, nxt = parse_entries(p)
    assert last == date(2026, 12, 17)
    # No pending entry — next falls back to the latest date overall.
    assert nxt == date(2026, 12, 17)


def test_parse_entries_empty_and_malformed():
    assert parse_entries({}) == (None, None)
    assert parse_entries({"results": []}) == (None, None)
    last, nxt = parse_entries({"results": [
        {"report": {"date": "not-a-date"}, "eps": {"actual": None}},
        {"report": {"date": "2026-12-17"}, "eps": {"actual": "1.0"}},
    ]})
    assert last == date(2026, 12, 17)
    assert nxt == date(2026, 12, 17)


# ---------------------------------------------------------------------------
# earnings_verdict

def test_verdict_pass_clear():
    v = earnings_verdict(date(2026, 11, 20), date(2027, 3, 17), TODAY)
    assert v["verdict"] == "pass"
    assert v["reason"] == "clear"


def test_verdict_blacklist_upcoming_within_window():
    # Mon Dec 28 = 3 busdays ahead of Wed Dec 23 (busday_count ignores
    # holidays, so Dec 25 counts — the documented holiday caveat).
    v = earnings_verdict(date(2026, 11, 20), date(2026, 12, 28), TODAY)
    assert v["verdict"] == "blacklist"
    assert v["reason"] == "upcoming"
    assert v["days_to_next"] == 3  # inclusive bound

    # Report today -> 0 days ahead, still blacklisted.
    v2 = earnings_verdict(date(2026, 11, 20), TODAY, TODAY)
    assert v2["reason"] == "upcoming"
    assert v2["days_to_next"] == 0


def test_verdict_upcoming_outside_window():
    # Mon Jan 4 = 8 busdays ahead of Wed Dec 23 (holidays counted).
    v = earnings_verdict(date(2026, 11, 20), date(2027, 1, 4), TODAY)
    assert v["verdict"] == "pass"
    assert v["days_to_next"] == 8


def test_verdict_blacklist_recent():
    # Reported yesterday (Tue Dec 22) -> 1 trading day ago.
    v = earnings_verdict(date(2026, 12, 22), date(2027, 3, 17), TODAY)
    assert v["verdict"] == "blacklist"
    assert v["reason"] == "recent"
    assert v["days_since_last"] == 1

    # Reported today -> 0.
    v2 = earnings_verdict(TODAY, date(2027, 3, 17), TODAY)
    assert v2["verdict"] == "blacklist"
    assert v2["days_since_last"] == 0


def test_verdict_recent_inclusive_bound():
    # Reported 3 trading days ago (Fri Dec 18 -> Wed Dec 23 = 3) still blacklisted.
    v = earnings_verdict(date(2026, 12, 18), date(2027, 3, 17), TODAY)
    assert v["verdict"] == "blacklist"
    assert v["days_since_last"] == 3
    # 4 trading days ago (Thu Dec 17) clears.
    v2 = earnings_verdict(date(2026, 12, 17), date(2027, 3, 17), TODAY)
    assert v2["verdict"] == "pass"


def test_verdict_custom_blackout_days():
    v = earnings_verdict(date(2026, 12, 17), date(2027, 3, 17), TODAY,
                         blackout_days=5)
    assert v["verdict"] == "blacklist"  # 4 trading days ago, window now 5


def test_verdict_insufficient():
    v = earnings_verdict(None, None, TODAY)
    assert v["verdict"] == "insufficient"


# ---------------------------------------------------------------------------
# run() orchestration with injected payloads

def test_run_mixed():
    payloads = {
        "CLEAN": _payload(("2026-09-30", "1.0"), ("2027-03-17", None)),
        "REPORTED": _payload(("2026-12-22", "1.0"), ("2027-03-17", None)),
        "BROKEN": "error: boom",
        "MISSING": None,
    }
    results = run(["CLEAN", "REPORTED", "BROKEN", "MISSING"], today=TODAY,
                  payloads=payloads)
    by_t = {r["ticker"]: r for r in results}
    assert by_t["CLEAN"]["verdict"] == "pass"
    assert by_t["REPORTED"]["verdict"] == "blacklist"
    assert by_t["REPORTED"]["reason"] == "recent"
    assert by_t["BROKEN"]["verdict"] == "error"
    assert by_t["MISSING"]["verdict"] == "error"