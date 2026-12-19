"""Valuation multiples and simplified DCF summary.

ValuationMultiples handles market-based multiples (P/E, EV/EBITDA, P/FCF).
ValuationSummary combines EPS + FCF DCF valuations across bear/base/bull
scenarios. Each scenario has one fair value per method (no horizons).

Structure:
    scenarios = {
        "bear": {"eps": DCFResult, "fcf": DCFResult},
        "base": {"eps": DCFResult, "fcf": DCFResult},
        "bull": {"eps": DCFResult, "fcf": DCFResult},
    }
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .dataclass import Fundamental
from .dcf import DCFResult, calculate_all
from .scenarios import Scenario, bear_scenario, base_scenario, bull_scenario


@dataclass
class ValuationMultiples:
    """Market valuation multiples derived from Fundamental + stock price."""

    stock_price: float
    shares_outstanding: float
    market_cap: float
    enterprise_value: float

    pe_ratio: Optional[float] = None
    pb_ratio: Optional[float] = None
    ev_ebitda: Optional[float] = None
    ev_revenue: Optional[float] = None
    pfcf: Optional[float] = None
    fcf_yield: Optional[float] = None
    dividend_yield: Optional[float] = None
    payout_ratio: Optional[float] = None

    @classmethod
    def from_fundamental(
        cls, fundamental: Fundamental, stock_price: float
    ) -> "ValuationMultiples":
        """Calculate all valuation multiples from Fundamental + stock price."""
        raw = fundamental.financials
        shares = (
            raw.weighted_average_shares_basic
            or raw.weighted_average_shares_diluted
        )
        if not shares or shares == 0:
            raise ValueError("Cannot calculate valuation without shares outstanding")

        market_cap = stock_price * shares
        ev = market_cap + (raw.total_debt or 0) - (raw.cash_and_cash_equivalents or 0)

        pe = None
        if raw.eps_diluted and raw.eps_diluted != 0:
            pe = stock_price / raw.eps_diluted

        book_value_per_share = (
            raw.stockholders_equity / shares if raw.stockholders_equity else None
        )
        pb = None
        if book_value_per_share and book_value_per_share != 0:
            pb = stock_price / book_value_per_share

        ev_ebitda = None
        if raw.operating_income and ev:
            ev_ebitda = ev / raw.operating_income

        ev_revenue = None
        if raw.revenue and ev:
            ev_revenue = ev / raw.revenue

        fcf_per_share = (raw.free_cash_flow or 0) / shares
        pfcf = None
        if fcf_per_share and fcf_per_share != 0:
            pfcf = stock_price / fcf_per_share

        fcf_yield = None
        if stock_price and stock_price > 0:
            fcf_yield = fcf_per_share / stock_price

        dividend_yield = None
        if raw.dividends_paid is not None and shares:
            annual_dividend_per_share = raw.dividends_paid / shares
            if stock_price != 0:
                dividend_yield = annual_dividend_per_share / stock_price

        payout_ratio = None
        if (
            raw.net_income is not None
            and raw.dividends_paid is not None
            and raw.net_income != 0
        ):
            payout_ratio = raw.dividends_paid / raw.net_income

        return cls(
            stock_price=stock_price,
            shares_outstanding=shares,
            market_cap=market_cap,
            enterprise_value=ev,
            pe_ratio=pe,
            pb_ratio=pb,
            ev_ebitda=ev_ebitda,
            ev_revenue=ev_revenue,
            pfcf=pfcf,
            fcf_yield=fcf_yield,
            dividend_yield=dividend_yield,
            payout_ratio=payout_ratio,
        )


@dataclass
class ValuationSummary:
    """Simplified DCF across bear/base/bull scenarios.

    Each scenario has one fair value per method (eps / fcf).
    No horizons — the model uses m=∞ perpetual terminal.

    Attributes:
        ticker: Stock ticker symbol
        company_name: Company display name
        current_price: Current stock price
        scenarios: Dict of scenario_name → method → DCFResult
    """

    ticker: str
    company_name: str
    current_price: float
    scenarios: dict[str, dict[str, DCFResult]]

    @classmethod
    def from_fundamental(
        cls,
        fundamental: Fundamental,
        price: float,
        scenarios: Optional[dict[str, Scenario]] = None,
        **kwargs,
    ) -> "ValuationSummary":
        """Run DCF for bear/base/bull scenarios.

        Auto-generates scenarios from historical EPS/FCF CAGRs
        if none are provided.

        Args:
            fundamental: Fundamental analysis object
            price: Current stock price
            scenarios: Optional pre-built scenario dict.
                If None, bear/base/bull are generated with
                historical CAGR multipliers.

        Returns:
            ValuationSummary with all scenario results.
        """
        if scenarios is None:
            # Only pass kwargs that the new Scenario accepts
            _scenario_kwargs = {k: v for k, v in kwargs.items()
                                if k in ("terminal_growth_rate", "discount_rate", "n_years")}
            scenarios = {
                "bear": bear_scenario(fundamental, **_scenario_kwargs),
                "base": base_scenario(fundamental, **_scenario_kwargs),
                "bull": bull_scenario(fundamental, **_scenario_kwargs),
            }

        # Set historical CAGRs on each scenario
        # FCF uses EBITDA/share CAGR (more stable than FCF/share)
        eps_cagr, ebitda_ps_cagr = _historical_cagrs(fundamental)
        for sc in scenarios.values():
            sc.set_cagr(eps_cagr, ebitda_ps_cagr)

        results: dict[str, dict[str, DCFResult]] = {}
        for name, sc in scenarios.items():
            results[name] = calculate_all(fundamental, sc, price)

        return cls(
            ticker=fundamental.ticker,
            company_name=fundamental.company_name,
            current_price=price,
            scenarios=results,
        )

    def to_dict(self) -> dict:
        """Return as a flat dictionary."""
        return {
            "ticker": self.ticker,
            "company_name": self.company_name,
            "current_price": self.current_price,
            "scenarios": {
                name: {
                    method: result.to_dict()
                    for method, result in methods.items()
                }
                for name, methods in self.scenarios.items()
            },
        }


def _historical_cagrs(
    fundamental: Fundamental,
) -> tuple[Optional[float], Optional[float]]:
    """Estimate 10-year EPS and EBITDA/share CAGRs from historical EDGAR filings.

    Uses FundamentalExtractor.from_years to fetch past 10 years of 10-Ks,
    then calculates CAGR from the oldest to the most recent.

    The second value (EBITDA/share CAGR) is used as the growth rate proxy
    for the FCF valuation method — EBITDA/share is more stable than
    FCF/share because it excludes capex volatility.

    Args:
        fundamental: Current-year Fundamental object.

    Returns:
        Tuple of (eps_cagr, ebitda_per_share_cagr) as decimals, or None.
    """
    try:
        from .extraction import FundamentalExtractor as _FE

        fiscal_year = fundamental.fiscal_year_end
        if not fiscal_year or str(fiscal_year).lower() in ('none', 'nan', ''):
            # Try deriving from filing_date (10-K filed ~Jan-Feb after FY end)
            filing_date = fundamental.filing_date
            if filing_date and str(filing_date).lower() not in ('none', 'nan', ''):
                try:
                    import datetime
                    fd = datetime.datetime.strptime(str(filing_date), "%Y-%m-%d")
                    end_year = fd.year - 1  # Most 10-Ks filed in Jan/Feb for prior calendar year
                except (ValueError, TypeError):
                    return None, None
            else:
                return None, None
        else:
            try:
                end_year = int(fiscal_year)
            except (ValueError, TypeError):
                return None, None

        start_year = max(end_year - 10, 2010)
        years = _FE.from_years(fundamental.ticker, start_year, end_year)

        if len(years) < 2:
            return None, None

        eps_vals = []
        ebitda_ps_vals = []
        for y in years:
            raw = y.financials
            eps = raw.eps_diluted or raw.eps_basic
            shares = raw.weighted_average_shares_diluted or raw.weighted_average_shares_basic or 1
            ebitda_ps = raw.operating_income / shares if raw.operating_income else None

            if eps and eps > 0:
                eps_vals.append(eps)
            if ebitda_ps and ebitda_ps > 0:
                ebitda_ps_vals.append(ebitda_ps)

        eps_cagr = _cagr(eps_vals) if len(eps_vals) >= 2 else None
        ebitda_ps_cagr = _cagr(ebitda_ps_vals) if len(ebitda_ps_vals) >= 2 else None

        return eps_cagr, ebitda_ps_cagr

    except Exception as e:
        # Non-critical — will fall back to 5% defaults
        return None, None


def _cagr(values: list[float]) -> float:
    """Calculate CAGR from oldest to newest value."""
    if len(values) < 2 or values[0] <= 0:
        return 0.0
    n = len(values) - 1
    return (values[-1] / values[0]) ** (1 / n) - 1
