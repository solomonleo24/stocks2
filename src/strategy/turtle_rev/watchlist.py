"""Turtle watchdog watchlist — auto-fed, human-editable (plan W5/W6).

``data/turtle_rev/watchlist.json`` is the watchdog's ticker list. It is
populated by ``/turtle-watch sync`` (or the CLI here) from the day's
screen passers, filtered through the turtle skill's hard gates — the RV
floor (step 2) and the RVOL gate (step 2b) — and stays a plain, readable
JSON file the human can hand-edit at any time. The watchdog re-reads it
every tick, so manual edits take effect on the next bar.

Usage::

    # Sync from the latest data/screens CSVs (or explicit tickers):
    python -m src.strategy.turtle_rev.watchlist --sync
    python -m src.strategy.turtle_rev.watchlist --sync --tickers AAPL,MSFT
    python -m src.strategy.turtle_rev.watchlist --sync --screen-csv data/screens/x.csv
    python -m src.strategy.turtle_rev.watchlist --show

Advisory only — never places orders (AGENTS.md).
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from src.strategy.turtle_rev import rvol_gate, rv_floor

#: Default watchlist location (hand-editable — keep it plain JSON).
DEFAULT_WATCHLIST_PATH = Path("data/turtle_rev/watchlist.json")

#: Default screens directory written by the stock-screen skill.
DEFAULT_SCREENS_DIR = Path("data/screens")

#: Gate tunables (turtle skill defaults).
GATE_KWARGS = {"no_fetch": True}


@dataclass
class WatchlistEntry:
    """One watchlist row.

    Attributes:
        ticker: Uppercase symbol.
        added_at: ISO UTC timestamp when the row was created.
        source: ``"sync"`` (gate-fed) or ``"manual"`` (human-added).
        rv_floor_verdict: Last RV floor verdict (``pass``/``drop``/
            ``insufficient``/``error``).
        rvol_gate_verdict: Last RVOL gate verdict (same vocabulary).
        gate_checked_at: ISO UTC timestamp of the last gate run.
        reason: Gate detail (e.g. ``rv20=0.021 floor=0.018``) or note.
    """

    ticker: str
    added_at: str
    source: str = "manual"
    rv_floor_verdict: str = ""
    rvol_gate_verdict: str = ""
    gate_checked_at: str = ""
    reason: str = ""


@dataclass
class Watchlist:
    """The whole watchlist file.

    Attributes:
        updated_at: ISO UTC timestamp of the last write.
        entries: Per-ticker rows (sorted by ticker).
    """

    updated_at: str = ""
    entries: list[WatchlistEntry] = field(default_factory=list)

    def tickers(self) -> list[str]:
        """Sorted ticker symbols in the watchlist."""
        return sorted(e.ticker for e in self.entries)

    def get(self, ticker: str) -> WatchlistEntry | None:
        """Return the row for ``ticker`` (case-insensitive), or None."""
        t = ticker.strip().upper()
        return next((e for e in self.entries if e.ticker == t), None)

    def upsert(self, entry: WatchlistEntry) -> None:
        """Insert or replace the row for ``entry.ticker``."""
        existing = self.get(entry.ticker)
        if existing is None:
            self.entries.append(entry)
        else:
            self.entries[self.entries.index(existing)] = entry
        self.entries.sort(key=lambda e: e.ticker)


def load_watchlist(path: Path | str = DEFAULT_WATCHLIST_PATH) -> Watchlist:
    """Load the watchlist JSON (missing file → empty watchlist).

    Args:
        path: Watchlist file location.

    Returns:
        Parsed :class:`Watchlist` (tolerant of unknown extra keys).
    """
    p = Path(path)
    if not p.exists():
        return Watchlist()
    data = json.loads(p.read_text())
    entries = [WatchlistEntry(**{k: v for k, v in row.items()
                                 if k in WatchlistEntry.__dataclass_fields__})
               for row in data.get("entries", [])]
    return Watchlist(updated_at=data.get("updated_at", ""), entries=entries)


def save_watchlist(watchlist: Watchlist, path: Path | str = DEFAULT_WATCHLIST_PATH) -> None:
    """Atomically write the watchlist JSON (tmp + replace).

    Args:
        watchlist: The watchlist to persist (``updated_at`` refreshed).
        path: Watchlist file location.
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    watchlist.updated_at = datetime.now(UTC).isoformat(timespec="seconds")
    payload = {
        "updated_at": watchlist.updated_at,
        "entries": [asdict(e) for e in watchlist.entries],
    }
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    tmp.replace(p)


def latest_screen_tickers(screens_dir: Path | str = DEFAULT_SCREENS_DIR,
                          max_age_days: int = 5) -> list[str]:
    """Collect tickers from the newest screen CSVs under ``screens_dir``.

    Reads every ``*.csv`` whose ``date`` column is within
    ``max_age_days`` of today (the stock-screen skill writes
    ``<date>_<screener>.csv`` with a ``ticker`` column) and unions their
    tickers.

    Args:
        screens_dir: Directory of screen result CSVs.
        max_age_days: Only files at most this many days old.

    Returns:
        Sorted, deduped uppercase tickers (empty when nothing is fresh).
    """
    d = Path(screens_dir)
    if not d.is_dir():
        return []
    today = datetime.now().date()
    tickers: set[str] = set()
    for csv_path in sorted(d.glob("*.csv")):
        try:
            with csv_path.open(newline="") as fh:
                rows = list(csv.DictReader(fh))
        except (OSError, csv.Error):
            continue
        if not rows:
            continue
        date_raw = rows[0].get("date", "")
        try:
            file_date = datetime.strptime(date_raw, "%Y-%m-%d").date()
        except ValueError:
            continue
        if (today - file_date).days > max_age_days or (today - file_date).days < 0:
            continue
        for row in rows:
            t = (row.get("ticker") or "").strip().upper()
            if t:
                tickers.add(t)
    return sorted(tickers)


def run_gates(tickers: list[str]) -> dict[str, dict]:
    """Run the RV floor + RVOL gate over ``tickers`` (cached data only).

    Args:
        tickers: Uppercase symbols.

    Returns:
        ``{ticker: {"rv_floor": verdict_dict, "rvol_gate": verdict_dict}}``
        — each verdict dict carries ``verdict``/``rv_now``/``floor`` etc.;
        a failing gate yields ``{"verdict": "error", "error": ...}``.
    """
    out: dict[str, dict] = {}
    for t in tickers:
        entry: dict = {}
        try:
            rv_rows = rv_floor.run([t], **GATE_KWARGS)
            entry["rv_floor"] = rv_rows[0] if rv_rows else {"verdict": "error",
                                                            "error": "no result"}
        except Exception as exc:  # noqa: BLE001 — one bad ticker must not block
            entry["rv_floor"] = {"verdict": "error", "error": str(exc)}
        try:
            rvol_rows = rvol_gate.run([t], **GATE_KWARGS)
            entry["rvol_gate"] = rvol_rows[0] if rvol_rows else {"verdict": "error",
                                                                 "error": "no result"}
        except Exception as exc:  # noqa: BLE001
            entry["rvol_gate"] = {"verdict": "error", "error": str(exc)}
        out[t] = entry
    return out


def sync_watchlist(
    tickers: list[str],
    path: Path | str = DEFAULT_WATCHLIST_PATH,
    preserve_manual: bool = True,
) -> Watchlist:
    """Rebuild the gate-fed portion of the watchlist from ``tickers``.

    Runs the RV floor + RVOL gate; only tickers that **pass both** become
    ``source="sync"`` entries. Dropped/insufficient names are recorded in
    the file with their verdicts (visible, not watched). Manual entries
    are preserved unless ``preserve_manual=False``.

    Args:
        tickers: Candidate symbols (screen passers).
        path: Watchlist file location.
        preserve_manual: Keep ``source="manual"`` rows across syncs.

    Returns:
        The saved :class:`Watchlist`.
    """
    now = datetime.now(UTC).isoformat(timespec="seconds")
    existing = load_watchlist(path)
    manual = {e.ticker: e for e in existing.entries if e.source == "manual"} \
        if preserve_manual else {}

    gates = run_gates(sorted(set(t.upper() for t in tickers)))
    entries: list[WatchlistEntry] = list(manual.values())
    for ticker, verdicts in sorted(gates.items()):
        rv = verdicts.get("rv_floor", {})
        rvol = verdicts.get("rvol_gate", {})
        rv_v = rv.get("verdict", "error")
        rvol_v = rvol.get("verdict", "error")
        passed = rv_v == "pass" and rvol_v == "pass"
        entries.append(
            WatchlistEntry(
                ticker=ticker,
                added_at=now,
                source="sync",
                rv_floor_verdict=rv_v,
                rvol_gate_verdict=rvol_v,
                gate_checked_at=now,
                reason=(
                    f"rv20={rv.get('rv_now')} floor={rv.get('floor')}; "
                    f"rvol20={rvol.get('rvol_now')} floor={rvol.get('floor')}"
                    if passed else
                    f"rv_floor={rv_v} rvol_gate={rvol_v}"
                ),
            )
        )
    watchlist = Watchlist(entries=entries)
    save_watchlist(watchlist, path)
    return watchlist


def main(argv: list[str] | None = None) -> int:
    """CLI entry point.

    Args:
        argv: Argument list (None → ``sys.argv``).

    Returns:
        Process exit code (0 ok).
    """
    parser = argparse.ArgumentParser(
        description="Turtle watchdog watchlist — sync from screen passers "
                    "through the RV floor + RVOL gate.")
    parser.add_argument("--sync", action="store_true",
                        help="rebuild gate-fed entries from screen passers")
    parser.add_argument("--tickers", default="",
                        help="comma-separated candidate tickers (default: "
                             "latest fresh data/screens CSVs)")
    parser.add_argument("--screen-csv", default="",
                        help="explicit screen CSV to read instead of the "
                             "screens directory")
    parser.add_argument("--path", default=str(DEFAULT_WATCHLIST_PATH),
                        help="watchlist JSON path")
    parser.add_argument("--show", action="store_true",
                        help="print the current watchlist and exit")
    args = parser.parse_args(argv)

    if args.show:
        wl = load_watchlist(args.path)
        print(json.dumps({"updated_at": wl.updated_at,
                          "entries": [asdict(e) for e in wl.entries]}, indent=2))
        return 0

    if not args.sync:
        parser.error("nothing to do — pass --sync (or --show)")

    if args.tickers:
        candidates = [t.strip().upper() for t in args.tickers.split(",") if t.strip()]
    elif args.screen_csv:
        with open(args.screen_csv, newline="") as fh:
            candidates = sorted({(r.get("ticker") or "").strip().upper()
                                 for r in csv.DictReader(fh)} - {""})
    else:
        candidates = latest_screen_tickers()
        if not candidates:
            print("no fresh screen passers found under data/screens/ — "
                  "run the stock-screen skill first or pass --tickers")
            return 1

    wl = sync_watchlist(candidates, args.path)
    watched = [e.ticker for e in wl.entries if e.rvol_gate_verdict == "pass"
               and e.rv_floor_verdict == "pass"]
    print(f"synced {len(candidates)} candidate(s) → {args.path}")
    print(f"watching ({len(watched)}): {', '.join(watched) or 'none'}")
    for e in wl.entries:
        if e.ticker not in watched:
            print(f"  dropped {e.ticker}: rv_floor={e.rv_floor_verdict} "
                  f"rvol_gate={e.rvol_gate_verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())