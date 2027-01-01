"""10-Q ingestion: quarterly XBRL values + MD&A text into stocks.db.

Complements the 10-K path (:mod:`src.fundamentals.cli_backfill`) with quarter
granularity so TTM multiples can distinguish a *dislocated* stock (earnings
falling while price holds) from one going through a genuine revaluation
(earnings rising faster than price). Data lands in the ``quarterly_fundamentals``
table of data/stocks.db — same database as the annual rows, separate table, so
existing annual-only PIT queries are unaffected. See pit.get_filings_as_of for
the unified point-in-time read path.

XBRL period handling (verified against edgartools >= 5.58): income-statement
and balance-sheet frames carry explicit per-period columns named like
``2026-06-27 (Q3)`` (single quarter) and ``2026-06-27 (YTD)`` (year-to-date);
we store BOTH bases per filing, so downstream code can derive standalone
quarters (diff YTD rows) or true TTM (sum four single-quarter rows).
CASH-FLOW statements expose YTD-only columns in practice — ``operating_cash_flow``,
``capital_expenditures`` and the derived ``free_cash_flow`` are therefore stored
on the YTD basis (q-basis when a filer does expose one), and single-quarter FCF
is recovered as current-YTD minus prior-fiscal-year-same-period-YTD.

Text sections stored per filing: Part I Item 2 (MD&A) and Part II Item 1A
(risk-factor updates) — the two sections that actually change each quarter.

Usage::

    # One ticker's full quarterly history:
    python -m src.fundamentals.cli_backfill_quarters AAPL --start-year 2015

    # Or programmatically:
    from src.fundamentals.quarterly import backfill_quarters_ticker
    n = backfill_quarters_ticker("AAPL", start_year=2015, end_year=2026)
"""
from __future__ import annotations

import logging
import re
import time
from datetime import date, datetime
from typing import Optional

logger = logging.getLogger(__name__)

# SEC EDGAR fair-access pacing: <=10 requests/second. Be conservative.
REQUEST_PACING_SECONDS = 0.5

# Statement column name patterns produced by edgartools, e.g. "2026-06-27 (Q3)".
_Q_COL_RE = re.compile(r"^(\d{4}-\d{2}-\d{2}) \(Q([1-4])\)$")
_YTD_COL_RE = re.compile(r"^(\d{4}-\d{2}-\d{2}) \(YTD\)$")

# XBRL concept preferences per metric: first match wins, scanned in order.
_CONCEPTS: dict[str, list[str]] = {
    "revenue": [
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "Revenues",
        "SalesRevenueNet",
        "Revenue",
    ],
    "operating_income": ["OperatingIncomeLoss"],
    "net_income": ["NetIncomeLoss", "ProfitLoss"],
    "eps_diluted": ["EarningsPerShareDiluted", "DilutedEPS"],
    "shares_outstanding": ["WeightedAverageNumberOfDilutedSharesOutstanding"],
    "total_assets": ["Assets"],                      # exact us-gaap_Assets handled separately
    "cash_and_equivalents": ["CashAndCashEquivalentsAtCarryingValue"],
    "stockholders_equity": ["StockholdersEquity"],   # excludes attributable-to-parent variants via fallback
    "current_assets": ["AssetsCurrent"],
    "current_liabilities": ["LiabilitiesCurrent"],
    "long_term_debt": [
        "DebtLongtermAndShorttermCombinedAmount",
        "LongTermDebtNoncurrent",
        "LongTermDebtAndCapitalLeaseObligations",
    ],
    "short_term_debt": ["ShortTermBorrowings", "LongTermDebtCurrent", "DebtCurrent"],
    "operating_cash_flow": ["NetCashProvidedByUsedInOperatingActivities"],
    # PaymentsToAcquireProductiveAssets covers filers using the older tag
    # (NVDA et al.); acquisition/securities patterns deliberately excluded.
    "capital_expenditures": [
        "PaymentsToAcquirePropertyPlantAndEquipment",
        "PaymentsToAcquireProductiveAssets",
    ],
    # ── 10-K parity additions (shared raw rows; ratios derived at storage) ──
    "gross_profit": ["GrossProfit"],
    "cost_of_revenue": [
        "CostOfRevenue",
        "CostOfGoodsAndServicesSold",
        "CostOfGoodsSold",
    ],
    "inventories": ["InventoryNet", "Inventories"],
    "accounts_receivable_net": [
        "AccountsReceivableNetCurrent",
        "AccountsReceivableNet",
    ],
    "operating_leases_noncurrent": [
        "OperatingLeaseLiabilityNoncurrent",
        "OperatingLeaseLiabilityNoncurrentAndOtherLongTermLiabilities",
    ],
    "finance_leases_current": [
        "FinanceLeaseLiabilityCurrent",
        "FinanceLeaseLiabilityCurrentAndNoncurrent",
    ],
    "finance_leases_noncurrent": ["FinanceLeaseLiabilityNoncurrent"],
}


def parse_period_columns(columns: list[str]) -> tuple[Optional[str], Optional[str], Optional[str]]:
    """Pick the newest single-quarter and YTD period columns from a statement frame.

    edgartools names statement DataFrame columns ``YYYY-MM-DD (Qn)`` /
    ``YYYY-MM-DD (YTD)``; earlier-period duplicates appear later in column
    order, so the FIRST match of each kind is the most recent reported basis.
    Balance-sheet (instant) rows can be read from either column — we return
    whichever appears first as ``quarter_col`` for uniform handling.

    Args:
        columns: Statement DataFrame column names.

    Returns:
        Tuple ``(quarter_col, ytd_col, quarter_end_date_iso)`` where any element
        may be None when the filing's statements lack that basis. The date is
        parsed out of the quarter-column header for cross-checking against
        ``period_of_report``.
    """
    q_col = ytd_col = q_date = None
    for col in columns:
        if q_col is None:
            m = _Q_COL_RE.match(str(col).strip())
            if m:
                q_col, q_date = str(col), m.group(1)
                continue
        if ytd_col is None and _YTD_COL_RE.match(str(col).strip()):
            ytd_col = str(col)
        if q_col and ytd_col:
            break
    # Fall back: some filings only expose YTD — reuse it as the instant column
    # source too (balance-sheet values are identical across bases).
    return q_col, ytd_col, q_date


def _first_value(df, patterns: list[str], col: Optional[str]) -> Optional[float]:
    """First numeric value whose XBRL concept contains one of ``patterns``.

    Exact-match preference first (e.g. us-gaap_Assets must not match
    AssetsCurrent), then substring fallback. Returns None when nothing matches
    or the cell is empty.

    Args:
        df: Statement DataFrame with a 'concept' column.
        patterns: Ordered concept-name fragments to try.
        col: Period column to read values from (may be None → skip).

    Returns:
        Float value or None.
    """
    if df is None or col is None or "concept" not in getattr(df, "columns", ()):
        return None
    concepts = df["concept"].astype(str)
    has_breakdown = "is_breakdown" in df.columns
    for pat in patterns:
        exact = df[concepts == f"us-gaap_{pat}"]
        candidates = exact
        if candidates.empty:
            candidates = df[concepts.str.contains(pat, case=False, na=False, regex=False)]
        # Prefer CONSOLIDATED rows: dimensional/breakdown duplicates (segment,
        # subsidiary equity lines) must not win over the total line.
        if has_breakdown and not candidates.empty:
            breakdown_flags = candidates["is_breakdown"].fillna(False).astype(bool)
            flat = candidates[~breakdown_flags]
            if not flat.empty:
                candidates = flat
        for _, rrow in candidates.iterrows():
            val = rrow.get(col)
            if val is not None:
                try:
                    f = float(val)
                except (TypeError, ValueError):
                    continue
                # NaN guard
                if f == f:  # noqa: PLR0124 — explicit NaN check
                    return f
    return None


def _normalize_date(value) -> str:
    """Normalize date/datetime/str to YYYY-MM-DD ('' when unusable)."""
    if value is None:
        return ""
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    text = str(value).strip()
    if not text or text.lower() in ("none", "nan"):
        return ""
    for sep in ("T", " "):
        if sep in text:
            text = text.split(sep, 1)[0]
    return text


def _section_text(report, *keys: str) -> str:
    """Best-effort section text from a TenQ report; '' on any failure.

    Tries each lookup key via the non-raising ``get`` API and unwraps edgar
    element objects that carry ``.text`` (mirrors nlp.extractor._collect_text).
    """
    getter = getattr(report, "get", None)
    if getter is None:
        return ""
    for key in keys:
        try:
            attr = getter(key, "")
            if attr is None:
                continue
            txt = getattr(attr, "text", attr)
            if isinstance(txt, str) and txt.strip():
                return txt
        except Exception:  # noqa: BLE001 — item lookups vary by filer
            logger.debug("Section %r lookup failed on %s", key, type(report).__name__)
    return ""


def extract_quarter_row(tenq, ticker: str, company_name: str = "", cik: str = "") -> Optional[dict]:
    """Flatten one edgartools TenQ object into a quarterly_fundamentals row dict.

    Reads single-quarter AND YTD bases off the income-statement / cash-flow
    frames, balance-sheet instants from either frame column, derives FCF per
    basis, and grabs MD&A + risk-factor-update text sections.

    Args:
        tenq: edgar ``TenQ`` instance (``filing.obj()`` of a 10-Q).
        ticker: Ticker symbol (stored uppercased).
        company_name: Company display name (optional enrichment).
        cik: CIK number (optional enrichment).

    Returns:
        Row dict ready for :meth:`src.ingest.db.FundamentalsStorage.upsert_quarterly`,
        or None when the filing exposes no period columns at all (unusable).
    """
    # The underlying EntityFiling carries authoritative metadata; the
    # CompanyReport wrapper properties degrade to None when EDGAR's SGML
    # fetch falls back to the homepage (large inline-XBRL filings).
    entity_filing = getattr(tenq, "_filing", None)
    period_end = _normalize_date(
        getattr(entity_filing, "period_of_report", None)
        or getattr(tenq, "period_of_report", None)
    )
    filing_date = _normalize_date(
        getattr(entity_filing, "filing_date", None) or getattr(tenq, "filing_date", None)
    )
    if not period_end:
        logger.warning("10-Q for %s has no usable period_of_report — skipping", ticker)
        return None

    fin = getattr(tenq, "financials", None)
    row: dict = {
        "ticker": ticker.upper(),
        "company_name": company_name,
        "cik": str(cik or "") or (str(getattr(getattr(tenq, "_filing", None), "cik", "") or "")),
        "form": str(getattr(tenq, "form", "") or "10-Q"),
        "filing_date": filing_date,
        "period_end_date": period_end,
        "fiscal_year": period_end[:4],
    }

    accession = str(getattr(entity_filing, "accession_no", "") or "")
    if accession and accession.lower() != "none":
        row["accession_no"] = accession
        cik_padded = row["cik"].zfill(10)
        row["raw_filing_url"] = (
            f"https://www.sec.gov/Archives/edgar/data/{cik_padded}/{accession}/"
            f"{accession.replace('-', '')}.index.htm"
        )

    if fin is not None:
        try:
            inc_df = fin.income_statement().to_dataframe()
            q_col, ytd_col, _ = parse_period_columns(list(inc_df.columns))
            # Storage keeps single-quarter values for these five; *_ytd twins
            # exist only for the three that have dedicated DB columns.
            for metric in ("revenue", "operating_income", "net_income",
                           "gross_profit", "cost_of_revenue"):
                row[metric] = _first_value(inc_df, _CONCEPTS[metric], q_col)
                if metric in ("revenue", "operating_income", "net_income"):
                    row[f"{metric}_ytd"] = _first_value(inc_df, _CONCEPTS[metric], ytd_col)
            row["eps_diluted"] = _first_value(inc_df, _CONCEPTS["eps_diluted"], q_col or ytd_col)
            row["shares_outstanding"] = _first_value(
                inc_df, _CONCEPTS["shares_outstanding"], q_col or ytd_col
            )
        except Exception as e:  # noqa: BLE001 — malformed statements vary
            logger.warning("Income statement parse failed for %s %s: %s", ticker, period_end, e)

        try:
            bs_df = fin.balance_sheet().to_dataframe()
            # Balance sheets are instants: prefer a Q/YTD period column, else
            # fall back to ANY date-headed column (some filings name them bare).
            bs_q, bs_ytd, _ = parse_period_columns(list(bs_df.columns))
            inst_col = bs_q or bs_ytd
            if inst_col is None:
                inst_col = next(
                    (str(c) for c in bs_df.columns if re.match(r"^\d{4}-\d{2}-\d{2}", str(c).strip())),
                    None,
                )
            instant = {k: v for k, v in (
                ("total_assets", ["Assets"]),
                ("cash_and_equivalents", ["CashAndCashEquivalentsAtCarryingValue"]),
                ("stockholders_equity", ["StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
                                          "StockholdersEquity"]),
                ("current_assets", ["AssetsCurrent"]),
                ("current_liabilities", ["LiabilitiesCurrent"]),
                ("long_term_debt", _CONCEPTS["long_term_debt"]),
                ("short_term_debt", _CONCEPTS["short_term_debt"]),
                # 10-K parity raw rows (ratios derived at storage time):
                ("inventories", _CONCEPTS["inventories"]),
                ("accounts_receivable_net", _CONCEPTS["accounts_receivable_net"]),
                ("operating_leases_noncurrent", _CONCEPTS["operating_leases_noncurrent"]),
                ("finance_leases_current", _CONCEPTS["finance_leases_current"]),
                ("finance_leases_noncurrent", _CONCEPTS["finance_leases_noncurrent"]),
            )}
            # Exact-match first for Assets/StockholdersEquity to avoid catching
            # their Abstract/Current siblings; _first_value already prefers exact.
            for key, pats in instant.items():
                row[key] = _first_value(bs_df, pats, inst_col)
        except Exception as e:  # noqa: BLE001
            logger.warning("Balance sheet parse failed for %s %s: %s", ticker, period_end, e)

        try:
            cf_df = fin.cash_flow_statement().to_dataframe()
            q_col, ytd_col, _ = parse_period_columns(list(cf_df.columns))
            opcf_q = _first_value(cf_df, _CONCEPTS["operating_cash_flow"], q_col)
            capex_q = _first_value(cf_df, _CONCEPTS["capital_expenditures"], q_col)
            opcf_y = _first_value(cf_df, _CONCEPTS["operating_cash_flow"], ytd_col)
            capex_y = _first_value(cf_df, _CONCEPTS["capital_expenditures"], ytd_col)
            # NOTE: 10-Q cash-flow statements expose YTD-only columns in
            # practice (verified NVDA/AAPL) — store whichever basis parsed so
            # callers never mistake a present figure for missing data.
            row["operating_cash_flow"] = opcf_q if opcf_q is not None else opcf_y
            row["capital_expenditures"] = capex_q if capex_q is not None else capex_y
            if opcf_q is not None and capex_q is not None:
                row["free_cash_flow"] = opcf_q - abs(capex_q)
            elif opcf_y is not None and capex_y is not None:
                row["free_cash_flow"] = opcf_y - abs(capex_y)  # YTD FCF (basis noted by caller)
        except Exception as e:  # noqa: BLE001
            logger.warning("Cash flow parse failed for %s %s: %s", ticker, period_end, e)

    # Guarantee every storage column exists (None when not extractable) so
    # callers can trust row-key presence regardless of which parses succeeded.
    from src.ingest.db import QUARTERLY_COLUMNS

    for col in QUARTERLY_COLUMNS:
        row.setdefault(col, None)

    # quarter_label from the XBRL income-statement column header ("Q3") when available
    label_match = None
    if fin is not None:
        try:
            cols = list(fin.income_statement().to_dataframe().columns)
            m = next((m for m in (_Q_COL_RE.match(str(c).strip()) for c in cols) if m), None)
            if m:
                label_match = f"Q{m.group(2)}"
        except Exception:  # noqa: BLE001
            pass
    row["quarter_label"] = label_match

    # Text sections: MD&A (Part I Item 2) + risk-factor updates (Part II Item 1A)
    row["management_discussion_text"] = _section_text(tenq, "Item 2")
    row["risk_update_text"] = _section_text(tenq, "1A")

    return row


def cached_quarter_periods(ticker: str, db_path: Optional[str] = None) -> set[str]:
    """Period-end dates (YYYY-MM-DD) already stored for a ticker.

    Args:
        ticker: Stock ticker symbol.
        db_path: SQLite path. Defaults to data/stocks.db.

    Returns:
        Set of ISO period-end date strings; empty when nothing is cached.
    """
    import sqlite3
    from pathlib import Path

    path = Path(db_path) if db_path else Path("data") / "stocks.db"
    if not path.exists():
        return set()
    with sqlite3.connect(str(path)) as conn:
        rows = conn.execute(
            "SELECT period_end_date FROM quarterly_fundamentals WHERE ticker = ?",
            (ticker.upper(),),
        ).fetchall()
    return {str(r[0]) for r in rows if r[0]}


def backfill_quarters_ticker(
    ticker: str,
    start_year: int = 2000,
    end_year: Optional[int] = None,
    db_path: Optional[str] = None,
    skip_cached: bool = True,
    include_text: bool = True,
) -> int:
    """Backfill 10-Q history for one ticker into ``quarterly_fundamentals``.

    Fetches the company's full 10-Q list in ONE request (period filtering is
    done locally — cheaper and more accurate than per-year EDGAR queries since
    fiscal years span calendar years), then parses each filing's XBRL statements
    + text sections. Per-filing failures are logged and skipped.

    Args:
        ticker: Stock ticker symbol.
        start_year: Earliest period-end calendar year (inclusive).
        end_year: Latest period-end calendar year (inclusive); defaults to now.
        db_path: SQLite path. Defaults to data/stocks.db.
        skip_cached: Skip periods already present (idempotent reruns).
        include_text: When False, store empty MD&A/risk-update blobs (faster).

    Returns:
        Number of filings stored.

    Raises:
        ImportError: When edgartools is not installed.
        ValueError: When no 10-Q was stored in the range.
    """
    from edgar import Company

    try:
        from src.fundamentals.cli_backfill import _configure_identity
        _configure_identity()
    except ImportError as e:
        raise ImportError("edgartools is required for quarterly backfill") from e

    end_year = end_year or datetime.now().year
    company = Company(ticker.upper())
    filings = company.get_filings(form="10-Q", amendments=False)

    from src.ingest.db import FundamentalsStorage
    storage = FundamentalsStorage(str(db_path) if db_path else None)

    have = cached_quarter_periods(ticker, db_path=db_path) if skip_cached else set()
    stored = 0
    for filing in filings:
        period_end = _normalize_date(getattr(filing, "period_of_report", None))
        if not period_end or not period_end[:4].isdigit():
            continue
        year = int(period_end[:4])
        if not (start_year <= year <= end_year):
            continue
        if period_end in have:
            logger.debug("%s %s already cached — skipping", ticker, period_end)
            continue
        try:
            tenq = filing.obj()
            row = extract_quarter_row(
                tenq, ticker=ticker.upper(),
                company_name=str(getattr(company, "name", "") or ""),
                cik=str(getattr(company, "cik", "") or ""),
            )
            if row is None:
                continue
            if not include_text:
                row["management_discussion_text"] = ""
                row["risk_update_text"] = ""
            storage.upsert_quarterly(row)
            have.add(period_end)
            stored += 1
            logger.info("Stored 10-Q %s %s (%s)", ticker, period_end, row.get("quarter_label") or "?")
        except Exception as e:  # noqa: BLE001 — per-filing EDGAR failures vary
            logger.warning("Quarterly backfill failed for %s %s: %s", ticker, period_end, e)
        time.sleep(REQUEST_PACING_SECONDS)

    if stored == 0:
        raise ValueError(f"No 10-Q filings stored for {ticker} in {start_year}-{end_year}")
    return stored


def main(argv: Optional[list[str]] = None) -> None:
    """CLI entry point: ``python -m src.fundamentals.cli_backfill_quarters AAPL ...``."""
    import argparse

    parser = argparse.ArgumentParser(description="Backfill 10-Q quarterly fundamentals from EDGAR")
    parser.add_argument("tickers", nargs="+", help="Ticker symbols to backfill")
    parser.add_argument("--start-year", type=int, default=2000)
    parser.add_argument("--end-year", type=int, default=None)
    parser.add_argument("--db", default=None, help="SQLite path (default data/stocks.db)")
    parser.add_argument("--no-text", action="store_true", help="Skip MD&A / risk-update text storage")
    parser.add_argument("--force", action="store_true", help="Re-fetch even cached periods")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    total = 0
    for tk in args.tickers:
        try:
            n = backfill_quarters_ticker(
                tk.upper(), start_year=args.start_year, end_year=args.end_year,
                db_path=args.db, skip_cached=not args.force, include_text=not args.no_text,
            )
            print(f"{tk.upper()}: {n} quarterly filings stored")
            total += n
        except Exception as e:  # noqa: BLE001 — per-ticker failures vary
            print(f"{tk.upper()}: FAILED — {e}")
    print(f"Total quarterly filings stored: {total}")


if __name__ == "__main__":
    main()