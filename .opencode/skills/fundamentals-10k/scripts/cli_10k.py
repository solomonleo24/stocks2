#!/usr/bin/env python3
"""CLI entry point for extracting 10-K fundamentals.

Usage:
    python cli_10k.py --ticker AAPL
    python cli_10k.py --ticker AAPL --year 2020
    python cli_10k.py --ticker AAPL --year 2020 --nlp --output report.json
    python cli_10k.py --ticker MSFT --print
    python cli_10k.py --ticker INTC --db
    python cli_10k.py --ticker INTC --year 2023 --db --print
"""

import argparse
import json
import logging
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stderr)],
)
logger = logging.getLogger(__name__)

INSERT_SQL = """
INSERT INTO fundamentals (
    ticker, company_name, cik, fiscal_year_end, filing_date, period_end_date,
    revenue, net_income, operating_income, free_cash_flow,
    total_debt, cash_and_equivalents, total_assets, stockholders_equity, eps_diluted,
    gross_margin, operating_margin, net_margin, roa, roe, roic,
    current_ratio, quick_ratio, debt_to_equity, debt_to_assets,
    asset_turnover, fcf_margin, fcf_conversion, capex_pct_revenue,
    stored_at
) VALUES (
    :ticker, :company_name, :cik, :fiscal_year_end, :filing_date, :period_end_date,
    :revenue, :net_income, :operating_income, :free_cash_flow,
    :total_debt, :cash_and_equivalents, :total_assets, :stockholders_equity, :eps_diluted,
    :gross_margin, :operating_margin, :net_margin, :roa, :roe, :roic,
    :current_ratio, :quick_ratio, :debt_to_equity, :debt_to_assets,
    :asset_turnover, :fcf_margin, :fcf_conversion, :capex_pct_revenue,
    :stored_at
)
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
    stored_at = excluded.stored_at
"""


def store_to_db(report: dict, db_path: Path) -> None:
    """Store fundamental report into SQLite database."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    f = report["financials"]
    p = report["profitability"]
    s = report["solvency"]
    e = report["efficiency"]
    c = report["cash_flow_quality"]

    row = {
        "ticker": report["ticker"],
        "company_name": report["company_name"],
        "cik": report["cik"],
        "fiscal_year_end": report["fiscal_year_end"],
        "filing_date": report["filing_date"],
        "period_end_date": report["period_end_date"],
        "revenue": f.get("revenue"),
        "net_income": f.get("net_income"),
        "operating_income": f.get("operating_income"),
        "free_cash_flow": f.get("free_cash_flow"),
        "total_debt": f.get("total_debt"),
        "cash_and_equivalents": f.get("cash_and_equivalents"),
        "total_assets": f.get("total_assets"),
        "stockholders_equity": f.get("stockholders_equity"),
        "eps_diluted": f.get("eps_diluted"),
        "gross_margin": p.get("gross_margin"),
        "operating_margin": p.get("operating_margin"),
        "net_margin": p.get("net_margin"),
        "roa": p.get("roa"),
        "roe": p.get("roe"),
        "roic": p.get("roic"),
        "current_ratio": s.get("current_ratio"),
        "quick_ratio": s.get("quick_ratio"),
        "debt_to_equity": s.get("debt_to_equity"),
        "debt_to_assets": s.get("debt_to_assets"),
        "asset_turnover": e.get("asset_turnover"),
        "fcf_margin": c.get("fcf_margin"),
        "fcf_conversion": c.get("fcf_conversion"),
        "capex_pct_revenue": c.get("capex_pct_revenue"),
        "stored_at": datetime.now(timezone.utc).isoformat(),
    }

    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(INSERT_SQL, row)
    logger.info("Stored %s FY %s in %s", row["ticker"], row["fiscal_year_end"], db_path)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Extract fundamental metrics from a 10-K filing.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  %(prog)s --ticker AAPL\n"
            "  %(prog)s --ticker AAPL --year 2020\n"
            "  %(prog)s --ticker AAPL --year 2020 --nlp\n"
            "  %(prog)s --ticker MSFT --output msft_2023.json\n"
            "  %(prog)s --ticker INTC --db\n"
            "  %(prog)s --ticker INTC --year 2023 --db --print\n"
            "  %(prog)s --ticker BX --validate\n"
        ),
    )
    parser.add_argument(
        "--ticker",
        required=True,
        help="Stock ticker symbol (e.g., AAPL, MSFT, GOOGL)",
    )
    parser.add_argument(
        "--year",
        type=int,
        default=None,
        help=(
            "Fiscal year to extract 10-K data for. "
            "Defaults to the most recent 10-K if not specified."
        ),
    )
    parser.add_argument(
        "--nlp",
        action="store_true",
        default=False,
        help="Enable NLP strategy extraction from 10-K text sections.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Write JSON output to this file path.",
    )
    parser.add_argument(
        "--print",
        action="store_true",
        default=False,
        dest="print_output",
        help="Print JSON output to stdout.",
    )
    parser.add_argument(
        "--db",
        action="store_true",
        default=False,
        help="Store results in the SQLite database (skips stdout unless --print is also set).",
    )
    parser.add_argument(
        "--db-path",
        type=str,
        default=None,
        help="Path to SQLite database (defaults to data/stocks.db).",
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        default=False,
        help="Run data validation check after extraction. Exits with code 1 if critical fields are missing.",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    ticker = args.ticker.upper()

    # Import here to keep CLI lightweight
    try:
        from src.fundamentals.extraction import FundamentalExtractor
    except ImportError:
        logger.error(
            "Failed to import FundamentalExtractor. "
            "Ensure the stocks project is installed or on the Python path."
        )
        sys.exit(1)

    try:
        if args.year is not None:
            logger.info("Fetching 10-K for %s, year %d ...", ticker, args.year)
            fundamental = FundamentalExtractor.from_year(
                ticker=ticker,
                year=args.year,
                nlp=args.nlp,
            )
        else:
            logger.info("Fetching latest 10-K for %s ...", ticker)
            fundamental = FundamentalExtractor.from_company(
                ticker=ticker,
            )
    except ValueError as e:
        logger.error("Error: %s", e)
        sys.exit(1)
    except Exception as e:
        logger.error("Unexpected error: %s", e)
        sys.exit(1)

    # Build output
    report = fundamental.to_dict()
    report["_metadata"] = {
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "ticker": ticker,
        "year_requested": args.year,
        "year_actual": report.get("period_end_date", ""),
        "nlp_enabled": args.nlp,
        "filing_date": report.get("filing_date", ""),
    }

    # === DATA VALIDATION CHECKPOINT ===
    validation = fundamental.validate()
    missing_pct = validation["missing_pct"]

    if validation["missing_critical"]:
        logger.warning(
            "VALIDATION FAILED — %s: %d/%d fields are None (%.1f%% missing). "
            "Missing critical: %s",
            ticker, len(validation["missing_all"]), validation["total_fields"],
            missing_pct, validation["missing_critical"],
        )
        if args.validate:
            logger.error(
                "Aborting storage. Add fallback keywords to _from_statement calls "
                "in src/fundamentals/dataclass.py for the missing fields, then re-run."
            )
            sys.exit(1)

    if missing_pct > 0:
        logger.info(
            "VALIDATION: %s — %d/%d fields None (%.1f%%). %s",
            ticker, len(validation["missing_all"]), validation["total_fields"],
            missing_pct,
            "PASS" if validation["pass"] else "FAIL (missing critical fields)",
        )

    json_str = json.dumps(report, indent=2, default=str)

    # Database output
    if args.db:
        db_path = Path(args.db_path) if args.db_path else Path("data/stocks.db")
        store_to_db(report, db_path)

    # Stdout output — only if --print is set or no other output was chosen
    should_print = args.print_output or (not args.output and not args.db)
    if should_print:
        print(json_str)

    return 0


if __name__ == "__main__":
    sys.exit(main())
