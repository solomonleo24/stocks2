"""CLI: backfill multi-year 10-K fundamentals into the cache.

Enumerates 10-K filings on EDGAR for one or more tickers over a fiscal-year
range and upserts each fiscal year as its own ``fundamentals`` row, so the
PIT query (``src/fundamentals/pit.py``) has real history to choose from.

Rate-limit pacing follows SEC EDGAR guidance (max 10 requests/second);
this script paces conservatively with a sleep between filings.

Usage:
    python -m src.fundamentals.cli_backfill AAPL MSFT --years 10
    python -m src.fundamentals.cli_backfill AAPL --start-year 2019 --end-year 2024
"""

from __future__ import annotations

import argparse
import logging
import time
from datetime import date, datetime, timezone
from typing import Optional

from .dataclass import (
    CashFlowQuality,
    Fundamental,
    FinancialRaw,
    Profitability,
    Solvency,
    Efficiency,
)

logger = logging.getLogger(__name__)

# SEC EDGAR fair-access pacing: ≤10 requests/second. Be conservative.
REQUEST_PACING_SECONDS = 0.5


def _configure_identity() -> None:
    """Set the EDGAR user-agent identity from config (SEC requirement)."""
    try:
        from edgar import set_identity

        from src.config import settings

        if settings.edgar.user_email:
            set_identity(f"{settings.edgar.user_email} (stocks trading agent)")
    except ImportError:
        raise ImportError(
            "edgartools is required for backfill. Install with: "
            "pip install edgartools"
        )


def _fundamental_to_row_dict(f: Fundamental) -> dict:
    """Flatten a Fundamental into fundamentals-table column values.

    Args:
        f: Fully-populated Fundamental object.

    Returns:
        Dict keyed by column name (matches ``cache_filing_data`` columns
        minus the text blobs, which are skipped for backfilled rows).
    """
    raw = f.financials
    return {
        "ticker": f.ticker,
        "company_name": f.company_name,
        "cik": f.cik,
        "fiscal_year_end": f.fiscal_year_end,
        "filing_date": f.filing_date,
        "period_end_date": f.period_end_date,
        "revenue": raw.revenue,
        "net_income": raw.net_income,
        "operating_income": raw.operating_income,
        "free_cash_flow": raw.free_cash_flow,
        "total_debt": raw.total_debt,
        "cash_and_equivalents": raw.cash_and_cash_equivalents,
        "total_assets": raw.total_assets,
        "stockholders_equity": raw.stockholders_equity,
        "eps_diluted": raw.eps_diluted,
        "gross_margin": f.profitability.gross_margin,
        "operating_margin": f.profitability.operating_margin,
        "net_margin": f.profitability.net_margin,
        "roa": f.profitability.roa,
        "roe": f.profitability.roe,
        "roic": f.profitability.roic,
        "current_ratio": f.solvency.current_ratio,
        "quick_ratio": f.solvency.quick_ratio,
        "debt_to_equity": f.solvency.debt_to_equity,
        "debt_to_assets": f.solvency.debt_to_assets,
        "asset_turnover": f.efficiency.asset_turnover,
        "fcf_margin": f.cash_flow_quality.fcf_margin,
        "fcf_conversion": f.cash_flow_quality.fcf_conversion,
        "capex_pct_revenue": f.cash_flow_quality.capex_pct_revenue,
    }


def _store_row(row: dict, db_path: Optional[str] = None) -> None:
    """Insert one flattened fundamentals row, deriving empty keys.

    Args:
        row: Column dict from :func:`_fundamental_to_row_dict`.
        db_path: SQLite path. Defaults to data/stocks.db.

    Raises:
        ValueError: When the fiscal year and period end date are both empty
            (the unique key cannot be satisfied).
    """
    import sqlite3
    from pathlib import Path

    from src.ingest.db import FundamentalsStorage

    fy = (row.get("fiscal_year_end") or "").strip()
    period = (row.get("period_end_date") or "").strip()
    if not fy and len(period) >= 4 and period[:4].isdigit():
        fy = period[:4]
    row["fiscal_year_end"] = fy
    if not fy:
        raise ValueError(
            f"Cannot store {row.get('ticker')} row: no fiscal year and no "
            "period_end_date to derive one from"
        )

    path = Path(db_path) if db_path else Path("data") / "stocks.db"
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(path)) as conn:
        conn.execute(
            """
            INSERT INTO fundamentals (
                ticker, company_name, cik, fiscal_year_end, filing_date,
                period_end_date, revenue, net_income, operating_income,
                free_cash_flow, total_debt, cash_and_equivalents,
                total_assets, stockholders_equity, eps_diluted,
                gross_margin, operating_margin, net_margin, roa, roe, roic,
                current_ratio, quick_ratio, debt_to_equity, debt_to_assets,
                asset_turnover, fcf_margin, fcf_conversion, capex_pct_revenue
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                      ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(ticker, fiscal_year_end) DO UPDATE SET
                company_name = excluded.company_name,
                cik = excluded.cik,
                filing_date = excluded.filing_date,
                period_end_date = excluded.period_end_date,
                revenue = excluded.revenue,
                net_income = excluded.net_income,
                operating_income = excluded.operating_income,
                free_cash_flow = excluded.free_cash_flow,
                total_debt = excluded.total_debt,
                cash_and_equivalents = excluded.cash_and_equivalents,
                total_assets = excluded.total_assets,
                stockholders_equity = excluded.stockholders_equity,
                eps_diluted = excluded.eps_diluted,
                gross_margin = excluded.gross_margin,
                operating_margin = excluded.operating_margin,
                net_margin = excluded.net_margin,
                roa = excluded.roa,
                roe = excluded.roe,
                roic = excluded.roic,
                current_ratio = excluded.current_ratio,
                quick_ratio = excluded.quick_ratio,
                debt_to_equity = excluded.debt_to_equity,
                debt_to_assets = excluded.debt_to_assets,
                asset_turnover = excluded.asset_turnover,
                fcf_margin = excluded.fcf_margin,
                fcf_conversion = excluded.fcf_conversion,
                capex_pct_revenue = excluded.capex_pct_revenue,
                stored_at = CURRENT_TIMESTAMP
            """,
            tuple(row.get(k) for k in (
                "ticker", "company_name", "cik", "fiscal_year_end",
                "filing_date", "period_end_date", "revenue", "net_income",
                "operating_income", "free_cash_flow", "total_debt",
                "cash_and_equivalents", "total_assets",
                "stockholders_equity", "eps_diluted", "gross_margin",
                "operating_margin", "net_margin", "roa", "roe", "roic",
                "current_ratio", "quick_ratio", "debt_to_equity",
                "debt_to_assets", "asset_turnover", "fcf_margin",
                "fcf_conversion", "capex_pct_revenue",
            )),
        )
        conn.commit()


def backfill_ticker(
    ticker: str,
    start_year: int,
    end_year: int,
    db_path: Optional[str] = None,
) -> int:
    """Backfill 10-K fiscal-year history for one ticker.

    Enumerates 10-Ks year by year via edgartools and stores each fiscal
    year as its own fundamentals row. Per-year failures are logged and
    skipped (a ticker may not have filed in every year).

    Args:
        ticker: Stock ticker symbol.
        start_year: Earliest fiscal year (inclusive).
        end_year: Latest fiscal year (inclusive).
        db_path: SQLite path. Defaults to data/stocks.db.

    Returns:
        Number of filings stored.

    Raises:
        ImportError: When edgartools is not installed.
        ValueError: When the ticker has no 10-K filings in the range.
    """
    from edgar import Company

    _configure_identity()

    company = Company(ticker.upper())
    stored = 0
    for year in range(start_year, end_year + 1):
        try:
            filings = company.get_filings(form="10-K", year=year, amendments=False)
            if filings is None or len(list(filings)) == 0:
                logger.debug("No 10-K for %s in %d — skipping", ticker, year)
                continue
            tenk = filings.latest().obj()
            financials = tenk.financials
            if financials is None:
                logger.warning("No XBRL financials for %s FY%d — skipping", ticker, year)
                continue

            raw = FinancialRaw.from_financials(financials, ticker=ticker.upper())
            if raw.free_cash_flow is None and raw.operating_cash_flow is not None:
                raw.free_cash_flow = raw.operating_cash_flow - (raw.capital_expenditures or 0)

            period_end = ""
            pod = getattr(tenk, "period_of_report", None)
            if pod is not None and str(pod).lower() not in ("none", "nan"):
                period_end = str(pod)
            filing_date = ""
            fd = getattr(tenk, "filing_date", None)
            if fd is not None and str(fd).lower() not in ("none", "nan"):
                filing_date = str(fd)
            # Normalize datetime-ish strings to YYYY-MM-DD for the PIT filter.
            if isinstance(fd, (date, datetime)):
                filing_date = (fd.date() if isinstance(fd, datetime) else fd).isoformat()
            if isinstance(pod, (date, datetime)):
                period_end = (pod.date() if isinstance(pod, datetime) else pod).isoformat()

            fundamental = Fundamental(
                ticker=ticker.upper(),
                company_name=str(getattr(company, "name", "") or ""),
                cik=str(getattr(company, "cik", "") or ""),
                fiscal_year_end=period_end[:4] if period_end else str(year),
                filing_date=filing_date,
                period_end_date=period_end,
                financials=raw,
                profitability=Profitability.from_raw(raw),
                solvency=Solvency.from_raw(raw),
                efficiency=Efficiency.from_raw(raw),
                cash_flow_quality=CashFlowQuality.from_raw(raw),
            )
            _store_row(_fundamental_to_row_dict(fundamental), db_path=db_path)
            stored += 1
            logger.info("Backfilled %s FY%s (filed %s)", ticker, year, filing_date or "?")
        except Exception as e:  # noqa: BLE001 — per-year EDGAR failures vary
            logger.warning("Backfill failed for %s FY%d: %s", ticker, year, e)
        time.sleep(REQUEST_PACING_SECONDS)

    if stored == 0:
        raise ValueError(f"No 10-K filings stored for {ticker} in {start_year}-{end_year}")
    return stored


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments.

    Args:
        argv: Argument list (defaults to sys.argv[1:]).

    Returns:
        Parsed arguments namespace.
    """
    parser = argparse.ArgumentParser(
        description="Backfill multi-year 10-K fundamentals from EDGAR",
    )
    parser.add_argument("tickers", nargs="+", help="Ticker symbols to backfill")
    parser.add_argument(
        "--years", type=int, default=10,
        help="Number of trailing fiscal years to fetch (default 10)",
    )
    parser.add_argument("--start-year", type=int, default=None,
                        help="Explicit start year (overrides --years)")
    parser.add_argument("--end-year", type=int, default=None,
                        help="Explicit end year (default: current year)")
    parser.add_argument("--db", default=None,
                        help="SQLite database path (default data/stocks.db)")
    parser.add_argument("--debug", action="store_true", help="Debug logging")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> None:
    """Run the fundamentals backfill CLI.

    Args:
        argv: Argument list (defaults to sys.argv[1:]).
    """
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    current_year = datetime.now(timezone.utc).year
    end_year = args.end_year or current_year
    start_year = args.start_year or (end_year - args.years + 1)

    total = 0
    for ticker in args.tickers:
        try:
            n = backfill_ticker(ticker.upper(), start_year, end_year, db_path=args.db)
            print(f"{ticker.upper()}: {n} filings stored ({start_year}-{end_year})")
            total += n
        except Exception as e:  # noqa: BLE001 — per-ticker failures vary
            print(f"{ticker.upper()}: FAILED — {e}")
    print(f"Total filings stored: {total}")


if __name__ == "__main__":
    main()