"""Pre-Gate 0.1 CLI — run the multi-track pre-filtering screeners.

Runs selected Pre-Gate tracks (insider clusters, beaten-down value,
squeeze fuel, credit stress), merges the passing results into the
deduplicated ``pre_gate_watchlist`` table, and prints a 2-minute triage
table sorted by intersection priority (track hits, then recency).

Usage::

    python -m src.screening.pre_gate --auto                 # cadence-aware
    python -m src.screening.pre_gate --tracks 1,3           # weekly tracks
    python -m src.screening.pre_gate --tracks 2 --tickers GME,AMC --no-write
    python -m src.screening.pre_gate --watchlist            # show the list

Track map: 1 = insider_cluster (weekly) · 2 = beaten_value (monthly) ·
3 = squeeze_stabilize (weekly) · 4 = credit_stress (monthly).

``--auto`` computes due tracks from the ``pre_gate_runs`` table (T1/T3
when > 7d since last run, T2/T4 when > 30d) and forces T2/T4 when SPY or
QQQ is >= 5% off its 20-bar high (broad market drawdown).
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import logging
import sys
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

from src.config import settings

from .base import get_screener, run_screener
from .enrich import EnrichmentCache, EnrichmentMetrics, enrich_tickers
from .fetch import bulk_fetch_prices
from .models import Candidate, ScreenResult, UniverseEntry
from .universe import filter_common_equity
from .watchlist import PreGateStorage

logger = logging.getLogger(__name__)

# Nasdaq market-cap buckets spanning $100M–$10B (confirmed live values in
# universe.py: mega/large/mid/small/micro/nano). The exact band is applied
# client-side from UniverseEntry.market_cap.
_MCAP_BUCKETS = ("mid", "small", "micro", "nano")
_MIN_MCAP = 100_000_000.0
_MAX_MCAP = 10_000_000_000.0

# Index drawdown trigger for the monthly tracks.
_DRAWDOWN_TICKERS = ("SPY", "QQQ")
_DRAWDOWN_LOOKBACK = 20
_DRAWDOWN_THRESHOLD_PCT = 5.0

# Insider feed window (calendar days) for Track 1 aggregation.
_INSIDER_WINDOW_DAYS = 60


@dataclass(frozen=True)
class TrackSpec:
    """Static description of one Pre-Gate track.

    Attributes:
        number: Track number used on the CLI (``--tracks 1,3``).
        name: Screener module NAME (also the watchlist track label).
        cadence_days: Default rerun interval for ``--auto``.
    """

    number: int
    name: str
    cadence_days: int


TRACKS: dict[int, TrackSpec] = {
    1: TrackSpec(1, "insider_cluster", cadence_days=7),
    2: TrackSpec(2, "beaten_value", cadence_days=30),
    3: TrackSpec(3, "squeeze_stabilize", cadence_days=7),
    4: TrackSpec(4, "credit_stress", cadence_days=30),
}

_TRACK_BY_NAME = {spec.name: spec for spec in TRACKS.values()}


# ----------------------------------------------------------------------
# Universe builders
# ----------------------------------------------------------------------

def _apply_mcap_band(entries: list[UniverseEntry]) -> list[UniverseEntry]:
    """Keep only entries whose market cap is within $100M–$10B.

    Entries with an unknown market cap are dropped (the screeners would
    fail their ``no_market_cap`` gate anyway — dropping saves the price
    fetch).
    """
    return [
        e for e in entries
        if e.market_cap is not None and _MIN_MCAP <= e.market_cap <= _MAX_MCAP
    ]


def _nasdaq_universe(
    use_cache: bool = True,
    sector: Optional[str] = None,
    marketcap: Optional[str] = None,
) -> list[UniverseEntry]:
    """Pull the $100M–$10B universe from Nasdaq (cached).

    Args:
        use_cache: Pass through to the universe same-day cache.
        sector: Server-side sector filter (see KNOWN_SECTORS). None = all
            sectors.
        marketcap: Server-side market-cap bucket (see VALID_MARKETCAPS).
            None = the default $100M–$10B buckets (mid/small/micro/nano).

    Returns:
        Deduplicated, client-side market-cap-filtered entries.

    Raises:
        Exception: Propagates universe fetch failures (httpx/RuntimeError/
            ValueError) so the CLI can report them per track.
    """
    from .universe import fetch_universe

    buckets = (marketcap,) if marketcap else _MCAP_BUCKETS
    merged: dict[str, UniverseEntry] = {}
    for bucket in buckets:
        try:
            entries = fetch_universe(
                sector=sector, marketcap=bucket, use_cache=use_cache
            )
        except ValueError as exc:
            # An empty bucket (e.g. no 'nano' listings) is not fatal.
            logger.warning("Universe bucket %r empty or failed: %s", bucket, exc)
            continue
        for entry in entries:
            merged.setdefault(entry.ticker, entry)
    filtered = _apply_mcap_band(filter_common_equity(list(merged.values())))
    logger.info(
        "Pre-Gate universe: %d entries in $100M–$10B band (from %d pulled)",
        len(filtered), len(merged),
    )
    return filtered


def _insider_candidates(window_days: int) -> tuple[list[Candidate], dict]:
    """Build Track-1 candidates from the OpenInsider market-wide feed.

    Returns:
        Tuple of (candidates with ``insider`` enrichment attached,
        per-ticker InsiderClusterStats).
    """
    from src.openinsider.aggregate import aggregate_purchases
    from src.openinsider.models import parse_trade
    from src.openinsider.scraper import fetch_latest_purchases

    raw_rows = fetch_latest_purchases()
    trades = [t for t in (parse_trade(row) for row in raw_rows) if t is not None]
    stats = aggregate_purchases(trades, window_days=window_days)
    logger.info("Insider feed: %d tickers with purchases in last %dd",
                len(stats), window_days)

    entries = [UniverseEntry(ticker=ticker) for ticker in stats]
    module = get_screener("insider_cluster")
    candidates = bulk_fetch_prices(
        entries,
        period=getattr(module, "PERIOD", "1y"),
        min_days=getattr(module, "MIN_DAYS", 0),
    )
    enriched = [
        dataclasses.replace(
            c, enrichment={"insider": stats[c.entry.ticker]}
        )
        if c.entry.ticker in stats else c
        for c in candidates
    ]
    return enriched, stats


# ----------------------------------------------------------------------
# Track execution
# ----------------------------------------------------------------------

def run_track(
    spec: TrackSpec,
    use_cache: bool = True,
    insider_window_days: int = _INSIDER_WINDOW_DAYS,
    enrichment_cache: Optional[EnrichmentCache] = None,
    sector: Optional[str] = None,
    marketcap: Optional[str] = None,
) -> list[ScreenResult]:
    """Run one Pre-Gate track end-to-end.

    Args:
        spec: Track specification.
        use_cache: Pass through to the universe same-day cache.
        insider_window_days: Track-1 purchase lookback window.
        enrichment_cache: Shared Finnhub cache across tracks (default:
            a fresh cache on the configured DB).
        sector: Server-side sector filter for the Nasdaq pull (tracks
            2–4; track 1 uses the insider feed universe).
        marketcap: Server-side market-cap bucket for the Nasdaq pull.

    Returns:
        ScreenResults for the track (passers first).

    Raises:
        Exception: Propagates universe/feed/price-fetch failures.
    """
    module = get_screener(spec.name)
    period = getattr(module, "PERIOD", "6mo")
    min_days = getattr(module, "MIN_DAYS", 0)

    if spec.number == 1:
        candidates, _stats = _insider_candidates(insider_window_days)
        return run_screener(spec.name, candidates)

    entries = _nasdaq_universe(use_cache=use_cache, sector=sector, marketcap=marketcap)
    if not entries:
        logger.warning("Track %d: empty universe — nothing to screen", spec.number)
        return []
    candidates = bulk_fetch_prices(entries, period=period, min_days=min_days)
    tickers = [c.entry.ticker for c in candidates]
    enrichment = enrich_tickers(tickers, cache=enrichment_cache)
    enriched = [
        dataclasses.replace(
            c,
            enrichment={
                "valuation": enrichment.get(
                    c.entry.ticker, EnrichmentMetrics(ticker=c.entry.ticker)
                )
            },
        )
        for c in candidates
    ]
    return run_screener(spec.name, enriched)


# ----------------------------------------------------------------------
# Cadence (--auto)
# ----------------------------------------------------------------------

def index_drawdown_pct() -> Optional[float]:
    """Worst drawdown from the 20-bar high among SPY/QQQ, in percent.

    Returns:
        The largest positive % off the recent high across the index ETFs,
        or None when the check fails (treated as "no dip" by callers).
    """
    try:
        import pandas as pd
        import yfinance as yf

        frame = yf.download(
            tickers=list(_DRAWDOWN_TICKERS),
            period="1mo",
            interval="1d",
            group_by="ticker",
            auto_adjust=True,
            progress=False,
        )
        if frame is None or frame.empty:
            return None
        worst = 0.0
        for ticker in _DRAWDOWN_TICKERS:
            if isinstance(frame.columns, pd.MultiIndex):
                if ticker not in frame.columns.get_level_values(0):
                    continue
                closes = frame[ticker]["Close"].dropna()
            else:
                closes = frame["Close"].dropna()
            if len(closes) < 2:
                continue
            high = closes.tail(_DRAWDOWN_LOOKBACK).max()
            last = float(closes.iloc[-1])
            if high > 0:
                worst = max(worst, (high - last) / high * 100.0)
        return worst
    except Exception as exc:  # noqa: BLE001 — best-effort trigger
        logger.warning("Index drawdown check failed (%s) — treating as no dip", exc)
        return None


def select_auto_tracks(
    storage: PreGateStorage,
    today: Optional[date] = None,
    drawdown_pct: Optional[float] = None,
) -> list[int]:
    """Pick which track numbers are due for an ``--auto`` run.

    Rules:
        - weekly tracks (cadence 7) are due when > 7d since last run
          (or never run);
        - monthly tracks (cadence 30) are due when > 30d since last run;
        - a broad-market dip (SPY/QQQ >= 5% off the 20-bar high) forces
          the monthly tracks (2, 4) regardless of age.

    Args:
        storage: Pre-Gate storage (reads per-track last run dates).
        today: Reference date. Defaults to today (UTC).
        drawdown_pct: Worst index drawdown %; None = fetch live.

    Returns:
        Sorted list of due track numbers.
    """
    today = today or datetime.now(timezone.utc).date()
    if drawdown_pct is None:
        drawdown_pct = index_drawdown_pct() or 0.0
    dip = drawdown_pct >= _DRAWDOWN_THRESHOLD_PCT
    if dip:
        logger.info(
            "Broad-market drawdown %.1f%% >= %.1f%% — forcing monthly tracks",
            drawdown_pct, _DRAWDOWN_THRESHOLD_PCT,
        )

    due: list[int] = []
    for number, spec in TRACKS.items():
        last_raw = storage.last_run(spec.name)
        age_days = None
        if last_raw:
            try:
                age_days = (today - date.fromisoformat(last_raw)).days
            except ValueError:
                age_days = None
        if age_days is None or age_days >= spec.cadence_days:
            due.append(number)
        elif dip and spec.cadence_days >= 30 and number not in due:
            due.append(number)
    return sorted(due)


# ----------------------------------------------------------------------
# Output
# ----------------------------------------------------------------------

def _print_triage(
    batches: dict[str, list[ScreenResult]],
    storage: PreGateStorage,
    run_date: str,
) -> None:
    """Print the 2-minute triage table for this run's passers.

    Rows are watchlist entries (accumulated tracks + escalation flag) for
    every ticker that passed in this run, sorted by track count desc, then
    this run's best rank key.

    Args:
        batches: Per-track passing results from this run.
        storage: Pre-Gate storage (reads merged watchlist rows).
        run_date: This run's date (for the header).
    """
    passing = {r.ticker: r for track, rs in batches.items() for r in rs if r.passed}
    if not passing:
        print("\nNo candidates passed the Pre-Gate tracks.")
        return

    rows = storage.get_watchlist(tickers=list(passing))
    rows.sort(
        key=lambda row: (
            -row["track_count"],
            -(passing.get(row["ticker"]).rank_key if passing.get(row["ticker"]) else 0.0),
            row["ticker"],
        )
    )

    print(f"\nPre-Gate triage ({run_date}) — {len(rows)} tickers")
    header = (
        f"{'#':>3}  {'Ticker':<7} {'Tracks':<34} {'N':>2}  {'Esc':<3} "
        f"{'Price':>8} {'5yHi%':>6} {'$Vol':>9} {'SI%':>5}  Reason"
    )
    print(header)
    print("-" * len(header))
    for i, row in enumerate(rows, start=1):
        ticker = row["ticker"]
        result = passing.get(ticker)
        metrics = row.get("metrics") or {}

        def _fmt(value, spec_str: str) -> str:
            return format(value, spec_str) if isinstance(value, (int, float)) else "-"

        dollar_vol = metrics.get("adv_dollar_vol")
        print(
            f"{i:>3}  {ticker:<7} {'+'.join(row['tracks']):<34} "
            f"{row['track_count']:>2}  {'YES' if row['escalate'] else '':<3} "
            f"{_fmt(metrics.get('price'), '>8.2f')} "
            f"{_fmt(metrics.get('pct_off_5y_high'), '>6.1f')} "
            f"{_fmt(dollar_vol / 1e6 if isinstance(dollar_vol, (int, float)) else None, '>8.1f')}M "
            f"{_fmt(metrics.get('si_pct'), '>5.1f')}  "
            f"{result.reason if result else ''}"
        )


def _print_watchlist(storage: PreGateStorage, limit: int) -> None:
    """Print the full current watchlist sorted by priority."""
    rows = storage.get_watchlist(limit=limit)
    if not rows:
        print("pre_gate_watchlist is empty.")
        return
    print(f"\nPre-Gate watchlist — top {len(rows)} by priority")
    header = f"{'#':>3}  {'Ticker':<7} {'N':>2}  {'Esc':<3} {'First':>10} {'Last':>10}  Tracks"
    print(header)
    print("-" * len(header))
    for i, row in enumerate(rows, start=1):
        print(
            f"{i:>3}  {row['ticker']:<7} {row['track_count']:>2}  "
            f"{'YES' if row['escalate'] else '':<3} "
            f"{row['first_seen']:>10} {row['last_seen']:>10}  "
            f"{'+'.join(row['tracks'])}"
        )


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="python -m src.screening.pre_gate",
        description=(
            "Run Pre-Gate tracks (1=insider_cluster, 2=beaten_value, "
            "3=squeeze_stabilize, 4=credit_stress), merge into the "
            "deduplicated pre_gate_watchlist, print the triage table."
        ),
    )
    parser.add_argument(
        "--tracks",
        default=None,
        help="Comma-separated track numbers to run (e.g. 1,3). Default: --auto",
    )
    parser.add_argument(
        "--auto",
        action="store_true",
        help="Run only tracks that are due (cadence + index-drawdown aware)",
    )
    parser.add_argument(
        "--tickers",
        default=None,
        help="Comma-separated tickers — bypass universe selection (all tracks run on them)",
    )
    parser.add_argument(
        "--insider-window-days",
        type=int,
        default=_INSIDER_WINDOW_DAYS,
        help=f"Track-1 purchase lookback window in days. Default: {_INSIDER_WINDOW_DAYS}",
    )
    parser.add_argument(
        "--sector",
        default=None,
        help=(
            "Server-side Nasdaq sector filter for tracks 2–4 (e.g. one of "
            "technology, health_care, finance, consumer_discretionary, "
            "consumer_staples, industrials, real_estate, telecommunications). "
            "Default: all sectors"
        ),
    )
    parser.add_argument(
        "--marketcap",
        default=None,
        choices=("mega", "large", "mid", "small", "micro", "nano"),
        help=(
            "Server-side Nasdaq market-cap bucket for tracks 2–4. "
            "Default: all $100M–$10B buckets (mid/small/micro/nano)"
        ),
    )
    parser.add_argument(
        "--no-universe-cache",
        action="store_true",
        help="Force a live Nasdaq universe pull (bypass same-day cache)",
    )
    parser.add_argument(
        "--no-write",
        action="store_true",
        help="Run tracks and print triage without touching pre_gate_watchlist",
    )
    parser.add_argument(
        "--save",
        default=None,
        help=(
            "Write passing results to a file instead of the database "
            "(.csv or .json by extension, e.g. data/screens/pre_gate.csv)"
        ),
    )
    parser.add_argument(
        "--watchlist",
        action="store_true",
        help="Print the current watchlist and exit (no screening)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=50,
        help="Max rows for --watchlist output. Default: 50",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entry point.

    Args:
        argv: Command-line arguments (defaults to sys.argv[1:]).

    Returns:
        Process exit code (0 on success).
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = _build_parser().parse_args(argv)

    storage = PreGateStorage(settings.database.sqlite_path)
    run_date = datetime.now(timezone.utc).date().isoformat()

    if args.watchlist:
        _print_watchlist(storage, args.limit)
        return 0

    # Track selection.
    if args.tracks:
        try:
            numbers = [int(part) for part in args.tracks.split(",") if part.strip()]
        except ValueError:
            print("error: --tracks must be comma-separated numbers (e.g. 1,3)",
                  file=sys.stderr)
            return 2
        unknown = [n for n in numbers if n not in TRACKS]
        if unknown:
            print(f"error: unknown track number(s): {unknown}", file=sys.stderr)
            return 2
        selected = numbers
    elif args.auto:
        selected = select_auto_tracks(storage)
        print(f"--auto: due tracks: {selected or 'none'} "
              f"(1=insider, 2=value, 3=squeeze, 4=credit)")
    else:
        selected = sorted(TRACKS)  # default: everything

    if not selected:
        print("Nothing due — all tracks ran recently and no market dip detected.")
        return 0

    # Explicit tickers: run every selected track's screener directly on them
    # (still price-fetch + enrich, but skip universe selection).
    explicit: Optional[list[str]] = None
    if args.tickers:
        explicit = [t.strip().upper() for t in args.tickers.split(",") if t.strip()]

    batches: dict[str, list[ScreenResult]] = {}
    enrichment_cache = EnrichmentCache(settings.database.sqlite_path)
    use_cache = not args.no_universe_cache

    for number in selected:
        spec = TRACKS[number]
        print(f"\n=== Track {number}: {spec.name} ===")
        try:
            if explicit is not None:
                results = _run_explicit(spec, explicit, enrichment_cache)
            else:
                results = run_track(
                    spec,
                    use_cache=use_cache,
                    insider_window_days=args.insider_window_days,
                    enrichment_cache=enrichment_cache,
                    sector=args.sector,
                    marketcap=args.marketcap,
                )
        except Exception as exc:  # noqa: BLE001 — one track failing shouldn't kill the run
            logger.error("Track %d (%s) failed: %s", number, spec.name, exc)
            print(f"Track {number} FAILED: {exc}", file=sys.stderr)
            continue
        passed = [r for r in results if r.passed]
        batches[spec.name] = passed
        print(f"  passed {len(passed)}/{len(results)}")
        if not args.no_write:
            storage.record_run(spec.name, len(passed), run_date)

    if args.save:
        try:
            written = save_batches(batches, args.save, run_date)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(f"\nSaved {written} rows to {args.save}")
    elif not args.no_write:
        touched = storage.merge_results(batches, run_date)
        print(f"\nMerged {touched} tickers into pre_gate_watchlist")
        _print_triage(batches, storage, run_date)
    else:
        _print_dry_triage(batches)

    return 0


def save_batches(
    batches: dict[str, list[ScreenResult]],
    path: str,
    run_date: str,
) -> int:
    """Write per-track passing results to a CSV or JSON file.

    Args:
        batches: Per-track passing ScreenResults from this run.
        path: Output path; ``.json`` writes JSON, anything else CSV.
        run_date: ISO date recorded on every row.

    Returns:
        Number of rows written.

    Raises:
        ValueError: If the file extension is not .csv or .json.
    """
    suffix = Path(path).suffix.lower()
    if suffix not in (".csv", ".json"):
        raise ValueError(f"--save must end in .csv or .json (got {suffix or path!r})")

    records = [
        {
            "date": run_date,
            "track": track,
            "ticker": r.ticker,
            "score": r.rank_key,
            "reason": r.reason,
            "metrics": r.metrics,
        }
        for track, results in batches.items()
        for r in results
        if r.passed
    ]

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if suffix == ".json":
        Path(path).write_text(json.dumps(records, indent=2) + "\n")
    else:
        with open(path, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=["date", "track", "ticker", "score", "reason", "metrics_json"])
            writer.writeheader()
            for rec in records:
                writer.writerow({
                    "date": rec["date"],
                    "track": rec["track"],
                    "ticker": rec["ticker"],
                    "score": rec["score"],
                    "reason": rec["reason"],
                    "metrics_json": json.dumps(rec["metrics"]),
                })
    return len(records)


def _run_explicit(
    spec: TrackSpec,
    tickers: list[str],
    enrichment_cache: EnrichmentCache,
) -> list[ScreenResult]:
    """Run one track's screener over an explicit ticker list.

    Args:
        spec: Track specification.
        tickers: Ticker symbols to screen.
        enrichment_cache: Finnhub cache instance.

    Returns:
        ScreenResults for the track.
    """
    module = get_screener(spec.name)
    period = getattr(module, "PERIOD", "6mo")
    min_days = getattr(module, "MIN_DAYS", 0)
    entries = [UniverseEntry(ticker=t) for t in tickers]
    candidates = bulk_fetch_prices(entries, period=period, min_days=min_days)
    if spec.number == 1:
        # Insider stats can't be synthesized for explicit tickers — pull
        # per-ticker purchase history instead of the market-wide feed.
        from src.openinsider.aggregate import aggregate_purchases
        from src.openinsider.models import parse_trade
        from src.openinsider.scraper import fetch_trades

        stats: dict = {}
        for ticker in tickers:
            try:
                raw = fetch_trades(ticker)
            except Exception as exc:  # noqa: BLE001
                logger.warning("openinsider fetch failed for %s: %s", ticker, exc)
                continue
            trades = [t for t in (parse_trade(row) for row in raw) if t is not None]
            ticker_stats = aggregate_purchases(trades)
            stats.update(ticker_stats)
        import dataclasses as _dc

        candidates = [
            _dc.replace(c, enrichment={"insider": stats[c.entry.ticker]})
            if c.entry.ticker in stats else c
            for c in candidates
        ]
        return run_screener(spec.name, candidates)

    enrichment = enrich_tickers([c.entry.ticker for c in candidates], cache=enrichment_cache)
    candidates = [
        dataclasses.replace(
            c,
            enrichment={
                "valuation": enrichment.get(
                    c.entry.ticker, EnrichmentMetrics(ticker=c.entry.ticker)
                )
            },
        )
        for c in candidates
    ]
    return run_screener(spec.name, candidates)


def _print_dry_triage(batches: dict[str, list[ScreenResult]]) -> None:
    """Print per-track passers without watchlist state (--no-write mode)."""
    total = sum(len(rs) for rs in batches.values())
    print(f"\nPre-Gate dry run — {total} passes across {len(batches)} tracks")
    for track, results in batches.items():
        if not results:
            continue
        print(f"\n  {track}:")
        for r in results:
            print(f"    {r.ticker:<7} {r.rank_key:>10.2f}  {r.reason}")


if __name__ == "__main__":
    raise SystemExit(main())