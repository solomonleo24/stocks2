"""Extract and calculate all fundamentals from a 10-K filing."""

import logging
from typing import Optional

from ..config import settings
from .cache import get_cached_fundamental, cache_filing_data
from .dataclass import (
    Fundamental,
    FinancialRaw,
    Profitability,
    Solvency,
    Efficiency,
    CashFlowQuality,
    StrategySummary,
)
from . import calculations as calc

logger = logging.getLogger(__name__)


class FundamentalExtractor:
    """Extract and calculate all fundamentals from a 10-K filing."""

    @classmethod
    def from_company(cls, ticker: str) -> Fundamental:
        """Fetch latest 10-K from edgartools, extract + calculate everything.

        Checks local SQLite cache first — if a matching filing exists, returns
        cached data immediately without hitting EDGAR.

        Args:
            ticker: Stock ticker symbol (e.g., "AAPL")

        Returns:
            Fundamental object with all raw financials, derived metrics,
            and optional NLP strategy extraction

        Raises:
            ValueError: If no financial data found for the ticker
        """
        try:
            from edgar import Company, set_identity
        except ImportError:
            raise ImportError(
                "edgar package is required. Install with: pip install edgartools"
            )

        # Configure edgar with Edgar user agent from settings
        if settings.edgar.user_email:
            set_identity(f"{settings.edgar.user_email} (stocks trading agent)")

        company = Company(ticker)
        cik = str(company.cik)

        # --- Cache check: look for existing cached filing ---
        cached = get_cached_fundamental(ticker, cik=cik)
        if cached is not None:
            logger.info("Cache HIT: using cached 10-K for %s (CIK=%s, period=%s)",
                       ticker, cached["cik"], cached["period_end_date"])
            return cls._fundamental_from_cache(cached)

        logger.info("Cache MISS: fetching 10-K from EDGAR for %s (CIK=%s)", ticker, cik)

        financials = company.get_financials()
        if financials is None:
            raise ValueError(f"No financial data found for {ticker}")

        raw = FinancialRaw.from_financials(financials)

        # Calculate free cash flow if not directly available
        if raw.free_cash_flow is None and raw.operating_cash_flow is not None:
            raw.free_cash_flow = raw.operating_cash_flow - (
                raw.capital_expenditures or 0
            )

        # Get period info from latest TenK
        period_end_date = ""
        filing_date = ""
        filing_url = ""
        try:
            tenk = company.latest_tenk
            if tenk:
                pod = tenk.period_of_report if hasattr(tenk, "period_of_report") else None
                fd = tenk.filing_date if hasattr(tenk, "filing_date") else None
                # Convert string "None" → None, then to empty string
                period_end_date = "" if not pod or str(pod).lower() in ("none", "nan") else str(pod)
                filing_date = "" if not fd or str(fd).lower() in ("none", "nan") else str(fd)
                # Build filing URL from accession number (accession_no is on tenk._filing)
                filing_obj = getattr(tenk, '_filing', None)
                if filing_obj and hasattr(filing_obj, 'accession_no'):
                    accession = str(filing_obj.accession_no)
                    if accession:
                        cik_padded = str(company.cik).zfill(10)
                        filing_url = f"https://www.sec.gov/Archives/edgar/data/{cik_padded}/{accession}/{accession[-6:]}.htm"
        except Exception:
            pass

        # Fallback: try extracting from Financials reporting_periods
        if not period_end_date:
            if hasattr(financials, "reporting_periods") and financials.reporting_periods:
                period_end_date = str(financials.reporting_periods[0]) if financials.reporting_periods else ""
                if not period_end_date or str(period_end_date).lower() in ("none", "nan"):
                    period_end_date = ""
            elif hasattr(financials, "period_views") and financials.period_views:
                period_end_date = financials.period_views[0].get("name", "")
                if not period_end_date or str(period_end_date).lower() in ("none", "nan"):
                    period_end_date = ""

        fiscal_year_end = period_end_date[:4] if period_end_date else ""

        fundamental = Fundamental(
            ticker=ticker,
            company_name=company.name,
            cik=cik,
            fiscal_year_end=fiscal_year_end,
            filing_date=filing_date,
            period_end_date=period_end_date,
            financials=raw,
            profitability=Profitability.from_raw(raw),
            solvency=Solvency.from_raw(raw),
            efficiency=Efficiency.from_raw(raw),
            cash_flow_quality=CashFlowQuality.from_raw(raw),
        )

        # Optional NLP extraction
        try:
            tenk = company.latest_tenk
            if tenk:
                strategy, business_text, mda_text, risk_text = cls._extract_strategy(tenk, ticker, period_end_date)
                fundamental.strategy = strategy
                fundamental.business_description_text = business_text
                fundamental.management_discussion_text = mda_text
                fundamental.risk_factors_text = risk_text
        except Exception as e:
            logger.warning(
                "Strategy extraction failed for %s: %s", ticker, e
            )

        # Cache the result for future lookups
        try:
            cls._cache_result(fundamental, filing_url)
        except Exception as e:
            logger.warning("Failed to cache fundamental for %s: %s", ticker, e)

        return fundamental

    @classmethod
    def _fundamental_from_cache(cls, cached: dict) -> Fundamental:
        """Reconstruct a Fundamental object from cached database row."""
        raw = FinancialRaw(
            revenue=cached.get("revenue"),
            cost_of_revenue=cached.get("cost_of_revenue"),
            gross_profit=cached.get("gross_profit"),
            operating_income=cached.get("operating_income"),
            operating_expenses=cached.get("operating_expenses"),
            net_income=cached.get("net_income"),
            eps_basic=cached.get("eps_basic"),
            eps_diluted=cached.get("eps_diluted"),
            operating_cash_flow=cached.get("operating_cash_flow"),
            capital_expenditures=cached.get("capital_expenditures"),
            free_cash_flow=cached.get("free_cash_flow"),
            financing_cash_flow=cached.get("financing_cash_flow"),
            investing_cash_flow=cached.get("investing_cash_flow"),
            total_debt=cached.get("total_debt"),
            short_term_debt=cached.get("short_term_debt"),
            long_term_debt=cached.get("long_term_debt"),
            cash_and_cash_equivalents=cached.get("cash_and_equivalents"),
            total_assets=cached.get("total_assets"),
            total_liabilities=cached.get("total_liabilities"),
            stockholders_equity=cached.get("stockholders_equity"),
            weighted_average_shares_diluted=cached.get("shares_outstanding"),
        )

        return Fundamental(
            ticker=cached["ticker"],
            company_name=cached["company_name"],
            cik=cached["cik"],
            fiscal_year_end=cached["fiscal_year_end"],
            filing_date=cached["filing_date"],
            period_end_date=cached["period_end_date"],
            financials=raw,
            profitability=Profitability.from_raw(raw),
            solvency=Solvency.from_raw(raw),
            efficiency=Efficiency.from_raw(raw),
            cash_flow_quality=CashFlowQuality.from_raw(raw),
            business_description_text=cached.get("business_description_text", ""),
            risk_factors_text=cached.get("risk_factors_text", ""),
            management_discussion_text=cached.get("management_discussion_text", ""),
        )

    @classmethod
    def _cache_result(cls, fundamental: Fundamental, filing_url: str) -> None:
        """Store fundamental data in SQLite cache."""
        raw = fundamental.financials
        data = {
            "ticker": fundamental.ticker,
            "company_name": fundamental.company_name,
            "cik": fundamental.cik,
            "fiscal_year_end": fundamental.fiscal_year_end,
            "filing_date": fundamental.filing_date,
            "period_end_date": fundamental.period_end_date,
            "revenue": raw.revenue,
            "cost_of_revenue": raw.cost_of_revenue,
            "gross_profit": raw.gross_profit,
            "operating_income": raw.operating_income,
            "operating_expenses": raw.operating_expenses,
            "net_income": raw.net_income,
            "eps_basic": raw.eps_basic,
            "eps_diluted": raw.eps_diluted,
            "operating_cash_flow": raw.operating_cash_flow,
            "capital_expenditures": raw.capital_expenditures,
            "free_cash_flow": raw.free_cash_flow,
            "financing_cash_flow": raw.financing_cash_flow,
            "investing_cash_flow": raw.investing_cash_flow,
            "total_debt": raw.total_debt,
            "short_term_debt": raw.short_term_debt,
            "long_term_debt": raw.long_term_debt,
            "cash_and_equivalents": raw.cash_and_cash_equivalents,
            "total_assets": raw.total_assets,
            "total_liabilities": raw.total_liabilities,
            "stockholders_equity": raw.stockholders_equity,
            "shares_outstanding": (
                raw.weighted_average_shares_diluted
                or raw.weighted_average_shares_basic
            ),
            "gross_margin": fundamental.profitability.gross_margin if fundamental.profitability else None,
            "operating_margin": fundamental.profitability.operating_margin if fundamental.profitability else None,
            "net_margin": fundamental.profitability.net_margin if fundamental.profitability else None,
            "roa": fundamental.profitability.roa if fundamental.profitability else None,
            "roe": fundamental.profitability.roe if fundamental.profitability else None,
            "roic": fundamental.profitability.roic if fundamental.profitability else None,
            "current_ratio": fundamental.solvency.current_ratio if fundamental.solvency else None,
            "quick_ratio": fundamental.solvency.quick_ratio if fundamental.solvency else None,
            "debt_to_equity": fundamental.solvency.debt_to_equity if fundamental.solvency else None,
            "debt_to_assets": fundamental.solvency.debt_to_assets if fundamental.solvency else None,
            "asset_turnover": fundamental.efficiency.asset_turnover if fundamental.efficiency else None,
            "fcf_margin": fundamental.cash_flow_quality.fcf_margin if fundamental.cash_flow_quality else None,
            "fcf_conversion": fundamental.cash_flow_quality.fcf_conversion if fundamental.cash_flow_quality else None,
            "capex_pct_revenue": fundamental.cash_flow_quality.capex_pct_revenue if fundamental.cash_flow_quality else None,
            "business_description_text": fundamental.business_description_text or "",
            "risk_factors_text": fundamental.risk_factors_text or "",
            "management_discussion_text": fundamental.management_discussion_text or "",
            "raw_filing_url": filing_url,
        }
        cache_filing_data(data)

    @classmethod
    def _extract_strategy(
        cls, tenk, ticker: str, period_end_date: str
    ) -> tuple[Optional[StrategySummary], str, str, str]:
        """Extract NLP-based strategy summary from a TenK object.

        Calls the StrategyExtractor to produce a StrategySummary (8 LLM calls),
        then extracts raw text sections for storage alongside the summary.

        Args:
            tenk: edgar TenK object
            ticker: Stock ticker
            period_end_date: Fiscal period end date

        Returns:
            Tuple of (StrategySummary or None, business_text, mda_text, risk_text)
        """
        try:
            from .nlp.extractor import StrategyExtractor

            extractor = StrategyExtractor()
            summary = extractor.from_tenk(
                tenk, ticker=ticker, period_end_date=period_end_date
            )
            raw = extractor._collect_text(tenk)
            return summary, raw.get("business", ""), raw.get("mda", ""), raw.get("risk_factors", "")
        except Exception as e:
            logger.warning("Strategy extraction failed: %s", e)
            return None, "", "", ""

    @classmethod
    def from_year(
        cls,
        ticker: str,
        year: int,
        nlp: bool = False,
    ) -> Fundamental:
        """Fetch 10-K for a specific fiscal year from edgar.

        Uses company.get_filings() to find 10-K filings for the requested year,
        extracts the matching TenK object, and builds a Fundamental with all
        derived metrics. If NLP is enabled, also extracts strategy insights
        from the filing text.

        Args:
            ticker: Stock ticker symbol (e.g., "AAPL")
            year: Fiscal year to extract (e.g., 2020)
            nlp: Whether to extract NLP-based strategy summary from filing text

        Returns:
            Fundamental object with all raw financials, derived metrics,
            and optional NLP strategy extraction

        Raises:
            ValueError: If no 10-K filing found for the specified year
        """
        try:
            from edgar import Company, set_identity
        except ImportError:
            raise ImportError(
                "edgar package is required. Install with: pip install edgartools"
            )

        if settings.edgar.user_email:
            set_identity(f"{settings.edgar.user_email} (stocks trading agent)")

        company = Company(ticker)

        # Get all 10-K filings for the requested year
        filings = company.get_filings(form="10-K", year=year, amendments=False)
        if filings is None or len(list(filings)) == 0:
            # List available years to help the user
            all_filings = company.get_filings(form="10-K", amendments=False)
            available_years = sorted(set(
                f.period_end_date[:4] if f.period_end_date else ""
                for f in all_filings
                if f.period_end_date
            ))
            raise ValueError(
                f"No 10-K found for {ticker} in year {year}. "
                f"Available years: {available_years if available_years else 'unknown'}"
            )

        # Get the latest (most relevant) filing for that year
        tenk = filings.latest()
        if tenk is None:
            raise ValueError(f"No 10-K found for {ticker} in year {year}")

        tenk = tenk.obj()
        financials = tenk.financials
        if financials is None:
            raise ValueError(f"No XBRL financial data found for {ticker} in year {year}")

        raw = FinancialRaw.from_financials(financials)

        # Calculate free cash flow if not directly available
        if raw.free_cash_flow is None and raw.operating_cash_flow is not None:
            raw.free_cash_flow = raw.operating_cash_flow - (
                raw.capital_expenditures or 0
            )

        # Get period info from the filing
        pod = tenk.period_of_report if hasattr(tenk, "period_of_report") else None
        period_end_date = "" if not pod or str(pod).lower() in ("none", "nan") else str(pod)
        fd = tenk.filing_date if hasattr(tenk, "filing_date") else None
        filing_date = "" if not fd or str(fd).lower() in ("none", "nan") else str(fd)

        fundamental = Fundamental(
            ticker=ticker,
            company_name=company.name,
            cik=str(company.cik),
            fiscal_year_end=period_end_date[:4] if period_end_date else "",
            filing_date=filing_date,
            period_end_date=period_end_date,
            financials=raw,
            profitability=Profitability.from_raw(raw),
            solvency=Solvency.from_raw(raw),
            efficiency=Efficiency.from_raw(raw),
            cash_flow_quality=CashFlowQuality.from_raw(raw),
        )

        # Optional NLP extraction
        if nlp:
            try:
                strategy, business_text, mda_text, risk_text = cls._extract_strategy(tenk, ticker, period_end_date)
                fundamental.strategy = strategy
                fundamental.business_description_text = business_text
                fundamental.management_discussion_text = mda_text
                fundamental.risk_factors_text = risk_text
            except Exception as e:
                logger.warning("Strategy extraction failed for %s: %s", ticker, e)

        return fundamental

    @classmethod
    def from_years(
        cls,
        ticker: str,
        start_year: int,
        end_year: int,
        nlp: bool = False,
    ) -> list[Fundamental]:
        """Fetch 10-K filings for a range of fiscal years.

        Returns a list of Fundamental objects, one per year, ordered
        from oldest to newest. Used to calculate historical CAGRs
        for scenario default values.

        Args:
            ticker: Stock ticker symbol (e.g., "AAPL")
            start_year: Earliest fiscal year to fetch (inclusive)
            end_year: Latest fiscal year to fetch (inclusive)
            nlp: Whether to extract NLP-based strategy summary

        Returns:
            List of Fundamental objects, oldest first

        Raises:
            ValueError: If no 10-K filings found for any year in range
        """
        results: list[Fundamental] = []
        for year in range(start_year, end_year + 1):
            try:
                fundamental = cls.from_year(ticker, year, nlp=nlp)
                results.append(fundamental)
            except ValueError:
                pass
        return results

    @classmethod
    def from_financials(
        cls,
        ticker: str,
        financials,
        company_name: str = "",
        cik: str = "",
        fiscal_year_end: str = "",
        period_end_date: str = "",
    ) -> Fundamental:
        """Build Fundamental from an already-fetched Financials object.

        Args:
            ticker: Stock ticker symbol
            financials: edgar Financials object (already fetched)
            company_name: Company display name
            cik: CIK number
            fiscal_year_end: Fiscal year end date
            period_end_date: Period end date

        Returns:
            Fundamental object with all calculated metrics
        """
        raw = FinancialRaw.from_financials(financials, ticker=ticker)

        # Calculate free cash flow if not directly available
        if raw.free_cash_flow is None and raw.operating_cash_flow is not None:
            raw.free_cash_flow = raw.operating_cash_flow - (
                raw.capital_expenditures or 0
            )

        return Fundamental(
            ticker=ticker,
            company_name=company_name,
            cik=cik,
            fiscal_year_end=fiscal_year_end,
            filing_date="",
            period_end_date=period_end_date,
            financials=raw,
            profitability=Profitability.from_raw(raw),
            solvency=Solvency.from_raw(raw),
            efficiency=Efficiency.from_raw(raw),
            cash_flow_quality=CashFlowQuality.from_raw(raw),
        )
