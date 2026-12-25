"""Earnings blackout gate for the Turtle workflow — event-risk pre-screen.

Blacklists any name inside an earnings event window, in both directions:

- **upcoming** — the next earnings report lands within the next
  ``blackout_days`` trading days (default 3);
- **recent** — the last earnings report was within the last
  ``blackout_days`` trading days (the name stays blacklisted *until*
  ``blackout_days`` trading days after the report).

Why this gate exists separately from the RH scan: the scanner's
``fundamental.earningsYmd`` field is *forward-looking only* — most names
roll to the next scheduled quarter immediately after reporting (verified
2026-12-24 on MU/NKE/PAYX/GSHD), so the "just reported" half of the
blackout is invisible server-side. The RH scan
("Turtle RVOL 15D", scan_id ``f6e1dbf4-a4c0-4512-bffe-8c4b7245191e``)
carries the forward-side expression filter
(``abs(daysFromNow(fundamental.earningsYmd) - 2) > 5`` — a calendar-day
approximation of the trading-day window, safe around holidays); this gate
is the authoritative check for both sides and runs off live Robinhood
``get_earnings_results`` payloads.

Trading-day counting uses Mon-Fri business days (``np.busday_count``);
market holidays are NOT excluded, so around a holiday the window can be
one session short. The scan-side filter's calendar buffer covers the
forward direction; treat a ``recent`` verdict near a holiday as advisory.

Usage::

    python -m src.strategy.turtle.earnings_gate --tickers MP,HSAI,GNRC,BILI
    python -m src.strategy.turtle.earnings_gate --tickers MU --json
    python -m src.strategy.turtle.earnings_gate --tickers MU --blackout-days 5

Advisory only — never places orders (AGENTS.md). Requires Robinhood MCP
auth (reuses Pi's OAuth store read-only via :mod:`src.strategy.turtle_rev.rh_client`).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import date, datetime
from typing import Any, Optional

import numpy as np

from src.strategy.turtle_rev.rh_client import RhAuthError, RhMcpClient

DEFAULT_BLACKOUT_DAYS = 3   # trading days on each side of the report


# ---------------------------------------------------------------------------
# Pure logic (testable without RH)

def trading_days_between(a: date, b: date) -> int:
    """Number of business days in ``[a, b)`` — i.e. how many trading days
    after ``a`` the date ``b`` falls on.

    Mon-Fri counting only; US market holidays are not excluded (see module
    docstring). Negative when ``b`` precedes ``a``.

    Args:
        a: Earlier-or-equal reference date.
        b: Date to measure against.

    Returns:
        Signed business-day distance.
    """
    return int(np.busday_count(a.isoformat(), b.isoformat()))


def parse_entries(payload: Any) -> tuple[Optional[date], Optional[date]]:
    """Extract the last reported and next scheduled earnings dates.

    An RH ``get_earnings_results`` payload lists up to eight trailing
    quarters; ``eps.actual`` is null while a report is still in the
    future. The last *reported* date is the latest entry with a non-null
    actual; the next *scheduled* date is the latest entry without one
    (falling back to the latest date overall when nothing is pending).

    Args:
        payload: Parsed ``get_earnings_results`` structured content —
            either the bare ``{"results": [...]}`` body or wrapped in the
            client's ``{"data": ...}`` envelope.

    Returns:
        ``(last_reported, next_scheduled)`` — either may be None.
    """
    if isinstance(payload, dict) and isinstance(payload.get("data"), dict):
        payload = payload["data"]
    results = (payload or {}).get("results") or []
    reported: list[date] = []
    scheduled: list[date] = []
    for entry in results:
        report = entry.get("report") or {}
        raw = report.get("date")
        if not raw:
            continue
        try:
            d = date.fromisoformat(str(raw)[:10])
        except ValueError:
            continue
        eps = entry.get("eps") or {}
        if eps.get("actual") not in (None, "", "null"):
            reported.append(d)
        else:
            scheduled.append(d)
    last_reported = max(reported) if reported else None
    next_scheduled = max(scheduled) if scheduled else (max(reported) if reported else None)
    return last_reported, next_scheduled


def earnings_verdict(
    last_reported: Optional[date],
    next_scheduled: Optional[date],
    today: date,
    blackout_days: int = DEFAULT_BLACKOUT_DAYS,
) -> dict:
    """Classify a ticker against the earnings blackout window.

    Verdicts:

    - ``pass``         — outside the window on both sides
    - ``blacklist``    — report within ``blackout_days`` trading days ahead
                         (``reason="upcoming"``) or reported within the
                         last ``blackout_days`` trading days
                         (``reason="recent"``)
    - ``insufficient`` — no earnings history at all

    A report landing *today* counts on both sides (0 <= distance <=
    ``blackout_days``), covering pre-market and post-market timings.

    Args:
        last_reported: Date of the most recent completed report (or None).
        next_scheduled: Date of the next scheduled report (or None).
        today: Reference date (US/Eastern trading day).
        blackout_days: Window size in trading days per side.

    Returns:
        Dict with ``verdict``, ``reason``, ``last_reported``,
        ``next_scheduled``, ``days_since_last``, ``days_to_next``,
        ``blackout_days``.
    """
    out: dict = {
        "last_reported": last_reported.isoformat() if last_reported else None,
        "next_scheduled": next_scheduled.isoformat() if next_scheduled else None,
        "days_since_last": None,
        "days_to_next": None,
        "blackout_days": blackout_days,
    }
    if last_reported is None and next_scheduled is None:
        return {"verdict": "insufficient", "reason": "no_earnings_data", **out}

    if last_reported is not None:
        days_since = trading_days_between(last_reported, today)
        out["days_since_last"] = days_since
        if 0 <= days_since <= blackout_days:
            return {"verdict": "blacklist", "reason": "recent", **out}

    if next_scheduled is not None:
        days_to = trading_days_between(today, next_scheduled)
        out["days_to_next"] = days_to
        if 0 <= days_to <= blackout_days:
            return {"verdict": "blacklist", "reason": "upcoming", **out}

    return {"verdict": "pass", "reason": "clear", **out}


# ---------------------------------------------------------------------------
# RH fetch + orchestration

async def _fetch_all(tickers: list[str]) -> dict[str, Any]:
    """Fetch ``get_earnings_results`` for every ticker over one MCP session.

    Args:
        tickers: Uppercase symbols.

    Returns:
        ``{ticker: payload_or_exception_message}`` — a failing ticker maps
        to its error string and never kills the batch.
    """
    out: dict[str, Any] = {}
    async with RhMcpClient() as client:
        for ticker in tickers:
            try:
                out[ticker] = await client.call_tool(
                    "get_earnings_results", {"symbol": ticker})
            except RhAuthError:
                raise
            except Exception as exc:  # noqa: BLE001 — one bad ticker must not block
                out[ticker] = f"error: {exc}"
    return out


def run(
    tickers: list[str],
    blackout_days: int = DEFAULT_BLACKOUT_DAYS,
    today: Optional[date] = None,
    payloads: Optional[dict[str, Any]] = None,
) -> list[dict]:
    """Evaluate the earnings blackout for each ticker.

    Args:
        tickers: Uppercase ticker symbols.
        blackout_days: Trading-day window on each side of a report.
        today: Reference date (default: today, US Eastern local date).
        payloads: Pre-fetched ``get_earnings_results`` payloads (test
            hook); fetched from RH when omitted.

    Returns:
        List of per-ticker dicts: ``ticker`` plus the
        :func:`earnings_verdict` fields (plus ``error`` on failure).
    """
    today = today or datetime.now().date()
    tickers = [t.upper() for t in tickers]
    if payloads is None:
        try:
            payloads = asyncio.run(_fetch_all(tickers))
        except RhAuthError as exc:
            return [{"ticker": t, "verdict": "error", "error": str(exc)}
                    for t in tickers]
    results: list[dict] = []
    for ticker in tickers:
        payload = payloads.get(ticker)
        try:
            if isinstance(payload, str):  # error marker from _fetch_all
                raise RuntimeError(payload)
            if payload is None:
                raise RuntimeError("no payload")
            last_reported, next_scheduled = parse_entries(payload)
            v = earnings_verdict(last_reported, next_scheduled, today,
                                 blackout_days)
            results.append({"ticker": ticker, **v})
        except Exception as exc:  # noqa: BLE001
            results.append({"ticker": ticker, "verdict": "error",
                            "error": str(exc)})
    return results


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entry point — prints the verdict table + survivor list."""
    parser = argparse.ArgumentParser(
        description="Earnings blackout gate: drop names within "
                    "blackout_days trading days of a report (both sides).")
    parser.add_argument("--tickers", required=True,
                        help="Comma-separated candidate tickers")
    parser.add_argument("--blackout-days", type=int,
                        default=DEFAULT_BLACKOUT_DAYS,
                        help=f"Trading days per side (default "
                             f"{DEFAULT_BLACKOUT_DAYS})")
    parser.add_argument("--json", action="store_true",
                        help="Emit JSON instead of the report")
    args = parser.parse_args(argv)

    tickers = [t.strip().upper() for t in args.tickers.split(",") if t.strip()]
    if not tickers:
        print("error: --tickers is empty", file=sys.stderr)
        return 2

    results = run(tickers, blackout_days=args.blackout_days)

    if args.json:
        print(json.dumps(results, indent=2, default=float))
        return 0

    print(f"Earnings blackout: ±{args.blackout_days} trading days "
          f"(RH get_earnings_results)\n")
    for r in results:
        if r["verdict"] == "pass":
            line = (f"  {r['ticker']:<6} PASS  "
                    f"last={r['last_reported']} ({r['days_since_last']}d ago) "
                    f"next={r['next_scheduled']} (+{r['days_to_next']}d)")
        elif r["verdict"] == "blacklist":
            line = (f"  {r['ticker']:<6} BLACKLIST ({r['reason']}) "
                    f"last={r['last_reported']} next={r['next_scheduled']}")
        else:
            line = f"  {r['ticker']:<6} {r['verdict'].upper()} — {r.get('error', r.get('reason'))}"
        print(line)

    survivors = [r["ticker"] for r in results if r["verdict"] == "pass"]
    print(f"\nSurvivors ({len(survivors)}/{len(results)}): "
          + (", ".join(survivors) if survivors else "none"))
    return 0


if __name__ == "__main__":
    sys.exit(main())