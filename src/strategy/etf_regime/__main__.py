"""ETF regime CLI — daily regime read + advisory sleeve proposals.

Fetches and stores option chains (building the forward chain corpus),
fits the 5y log-regression regime engine on cached price history, and
prints the regime table plus concrete sleeve proposals (strikes, DTE,
BS-estimated premiums). Writes the run's report JSON to the skill's
``state.json`` for the daily watch loop.

Usage::

    python -m src.strategy.etf_regime --tickers SPY
    python -m src.strategy.etf_regime --tickers SPY,QQQ --no-fetch --json

Advisory only — never places orders (AGENTS.md).
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np

from src.ingest.technical_storage import TechnicalStorage, get_technical_or_fetch
from src.strategy.etf_regime.planner import RegimeConfig, SleevePlanner
from src.strategy.etf_regime.regime import RegimeEngine
from src.technical.dataclass import Technical, TechnicalRaw
from src.technical.options_stats import OptionsSnapshot

DEFAULT_TICKERS = "SPY"
DEFAULT_SQLITE = "data/stocks.db"
DEFAULT_STATE = ".agents/skills/etf-regime/state.json"


def _load_snapshot(
    ticker: str, storage, spot_fallback: Optional[float] = None
) -> Optional[OptionsSnapshot]:
    """Load the stored chain snapshot for a ticker, or None.

    Args:
        ticker: Ticker symbol.
        storage: OptionsStorage instance.
        spot_fallback: Latest close, used when chain rows lack spot.

    Returns:
        OptionsSnapshot or None when no chains are stored.
    """
    try:
        return OptionsSnapshot.from_storage(storage, ticker, spot_fallback)
    except ValueError as e:
        print(f"  [warn] {e} — proposals will use RV+VRP pricing", file=sys.stderr)
        return None


def run_ticker(
    ticker: str,
    sqlite_path: str,
    config: RegimeConfig,
    fetch: bool = True,
    max_expirations: int = 4,
) -> dict:
    """Produce the regime report for one ticker.

    Args:
        ticker: ETF ticker (e.g. "SPY").
        sqlite_path: SQLite database path (prices + chains).
        config: Per-ETF tunables.
        fetch: Fetch + store fresh option chains first (side effect:
            grows the forward chain corpus).
        max_expirations: Expirations to fetch when ``fetch`` is True.

    Returns:
        JSON-friendly report dict (ticker, as_of, spot, z, regime,
        bands, vol stats, proposals).
    """
    from src.ingest.options import OptionsStorage, fetch_chains, select_expirations

    # 1) Chains: fetch fresh (forward corpus) or use what's stored.
    #    Expirations are selected by target DTE (regime spread windows),
    #    not "nearest first" — ETFs list dailies/weeklies ahead of the
    #    30-45 DTE monthlies the spread rules need.
    opt_storage = OptionsStorage(sqlite_path)
    if fetch:
        try:
            targets = [
                sum(config.pcs_dte_normal) / 2,
                sum(config.pcs_dte_tier1) / 2,
                sum(config.pcs_dte_dislocation) / 2,
            ]
            selected = select_expirations(ticker, targets)
            result = fetch_chains(ticker, max_expirations=max_expirations,
                                  storage=opt_storage, expirations=selected)
            print(f"  chains: {result['rows']} rows stored "
                  f"({len(result['expirations'])} expirations: "
                  f"{', '.join(e['expiration'] for e in result['expirations'])})")
        except Exception as e:  # network failures degrade to stored-only
            print(f"  [warn] chain fetch failed ({e}) — using stored chains",
                  file=sys.stderr)
    # 2) Prices first — the latest close is the spot fallback for the
    #    chain snapshot (Yahoo's info.currentPrice is often missing).
    rows = get_technical_or_fetch(ticker, sqlite_path)
    if not rows:
        raise ValueError(f"No price data for {ticker} (fetch failed and cache empty)")
    price_store = TechnicalStorage(sqlite_path)
    raw = TechnicalRaw.from_storage(price_store, ticker)
    last_close = float(raw.close[-1])
    snapshot = _load_snapshot(ticker, opt_storage, spot_fallback=last_close)
    technical = Technical.from_raw(raw, options=snapshot)

    # 3) Regime fit + classification.
    engine = RegimeEngine(
        window_years=config.window_years,
        extended_z=config.extended_z,
        normal_lo_z=config.normal_lo_z,
        tier1_z=config.tier1_z,
    )
    engine.fit(np.asarray(raw.dates), np.asarray(raw.close, dtype=float))
    price = float(raw.close[-1])
    state = engine.state(price)

    # 4) Sleeve proposals.
    rv = technical.realized_vol.rv_20 if technical.realized_vol else None
    proposals = SleevePlanner(config).plan(state, snapshot, rv, spot=price)

    return {
        "ticker": ticker.upper(),
        "as_of": str(raw.dates[-1]),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "spot": price,
        "z": round(state.z, 3),
        "regime": state.regime.value,
        "slope": state.slope,
        "bands": {k: round(v, 2) for k, v in state.bands.items()},
        "line": round(state.line, 2),
        "rv_20": _r(technical.realized_vol.rv_20 if technical.realized_vol else None),
        "rv_60": _r(technical.realized_vol.rv_60 if technical.realized_vol else None),
        "ibs": _r(technical.ibs),
        "atm_iv": _r(snapshot.atm_iv if snapshot else None),
        "iv30": _r(snapshot.iv30 if snapshot else None),
        "chains_as_of": snapshot.as_of if snapshot else None,
        "proposals": [p.to_dict() for p in proposals],
    }


def _r(v: Optional[float]) -> Optional[float]:
    """Round a float to 4 decimals, passing None through."""
    return round(v, 4) if v is not None else None


def _print_report(report: dict) -> None:
    """Print a human-readable regime report.

    Args:
        report: Dict from :func:`run_ticker`.
    """
    print(f"\n=== {report['ticker']} — {report['regime'].upper()} "
          f"(z = {report['z']:+.2f}) ===")
    print(f"  as_of {report['as_of']}  spot ${report['spot']:.2f}  "
          f"slope {report['slope']:.2e}/day")
    bands = report["bands"]
    print(f"  bands:  line ${report['line']:.2f} | "
          f"+1.5σ ${bands['+1.5']:.2f} | -1.5σ ${bands['-1.5']:.2f} | "
          f"-2.0σ ${bands['-2.0']:.2f} | -2.5σ ${bands['-2.5']:.2f}")
    print(f"  vol:    RV20 {_pct(report['rv_20'])}  RV60 {_pct(report['rv_60'])}  "
          f"ATM IV {_pct(report['atm_iv'])}  IV30 {_pct(report['iv30'])}  "
          f"IBS {_fmt(report['ibs'])}")
    if not report["proposals"]:
        print("  proposals: none")
        return
    print("  proposals:")
    for p in report["proposals"]:
        strike = f"${p['strike']:.2f}" if p["strike"] is not None else "—"
        prem = f"${p['est_premium']:.2f}" if p["est_premium"] is not None else "—"
        pop = f"{p['pop']:.0%}" if p["pop"] is not None else "—"
        exp = p["expiration"] or f"~{p['dte']:.0f}d"
        if p["structure"] == "put_credit_spread":
            kl = (f"${p['long_strike']:.2f}"
                  if p.get("long_strike") is not None else "—")
            ml = f"${p['max_loss']:.2f}" if p.get("max_loss") is not None else "—"
            pp = f"{p['pop_profit']:.0%}" if p.get("pop_profit") is not None else "—"
            print(f"    [put_credit_spread] short {strike} / long {kl}  exp {exp}  "
                  f"net credit {prem}  max loss {ml}  "
                  f"POP(credit) {pop}  POP(profit) {pp}  ({p['rationale']})")
        else:
            print(f"    [{p['structure']}] {strike} exp {exp}  prem {prem}  "
                  f"POP {pop}  Δ~{p['target_delta']}  ({p['rationale']})")
        if p["notes"]:
            print(f"        note: {p['notes']}")


def _pct(v: Optional[float]) -> str:
    """Format a decimal vol as a percentage string."""
    return f"{v:.1%}" if v is not None else "n/a"


def _fmt(v: Optional[float]) -> str:
    """Format an optional float with 2 decimals."""
    return f"{v:.2f}" if v is not None else "n/a"


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entry point.

    Args:
        argv: Argument list (default: sys.argv[1:]).

    Returns:
        Process exit code (0 ok, 1 on failure).
    """
    parser = argparse.ArgumentParser(
        prog="src.strategy.etf_regime",
        description="ETF regime read + advisory sleeve proposals",
    )
    parser.add_argument("--tickers", default=DEFAULT_TICKERS,
                        help=f"Comma-separated tickers (default {DEFAULT_TICKERS})")
    parser.add_argument("--window-years", type=float, default=5.0,
                        help="Log-regression window in years (default 5)")
    parser.add_argument("--sqlite-path", default=DEFAULT_SQLITE,
                        help=f"SQLite path (default {DEFAULT_SQLITE})")
    parser.add_argument("--state-path", default=DEFAULT_STATE,
                        help="Where to write the run report JSON "
                             f"(default {DEFAULT_STATE})")
    parser.add_argument("--max-expirations", type=int, default=6,
                        help="Chains expirations to fetch (default 6 — "
                             "reaches ~30-45 DTE monthlies for put credit "
                             "spread planning)")
    parser.add_argument("--no-fetch", action="store_true",
                        help="Skip chain fetch; use stored chains only")
    parser.add_argument("--json", action="store_true",
                        help="Print the report JSON instead of the table")
    parser.add_argument("--vrp", type=float, default=None,
                        help="Override variance-risk premium (decimal)")
    args = parser.parse_args(argv)

    config = RegimeConfig(window_years=args.window_years)
    if args.vrp is not None:
        config.vrp = args.vrp

    reports = []
    for ticker in [t.strip().upper() for t in args.tickers.split(",") if t.strip()]:
        print(f"{ticker}:")
        try:
            reports.append(run_ticker(ticker, args.sqlite_path, config,
                                      fetch=not args.no_fetch,
                                      max_expirations=args.max_expirations))
        except ValueError as e:
            print(f"  [error] {e}", file=sys.stderr)
            return 1

    if args.json:
        print(json.dumps(reports if len(reports) > 1 else reports[0], indent=2))
    else:
        for report in reports:
            _print_report(report)

    # Persist the latest run for the skill's daily watch loop.
    state_path = Path(args.state_path)
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(
        {"last_run": datetime.now(timezone.utc).isoformat(),
         "runs": reports},
        indent=2,
    ))
    print(f"\nstate written to {state_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())