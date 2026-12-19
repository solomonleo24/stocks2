#!/usr/bin/env python3
"""CLI entry point for DCF/FCF and P/E valuation.

Runs discounted cash flow, free cash flow multiple, and P/E multiple
valuations on a ticker using fundamentals from the SQLite database
and market data from yfinance.

Usage::

    # Refresh 10-K data then value
    python -m src.fundamentals.cli_valuation --ticker NVDA --refresh

    # Value using existing DB data
    python -m src.fundamentals.cli_valuation --ticker AAPL

    # Custom horizons, scenarios, and multiples
    python -m src.fundamentals.cli_valuation --ticker MSFT \
        --horizons 3 5 10 \
        --base-multiple 8 --bull-multiple 15 \
        --pe-only

    # Output as JSON
    python -m src.fundamentals.cli_valuation --ticker GOOGL --json
    python -m src.fundamentals.cli_valuation --ticker GOOGL --json > val.json

    # Override growth assumptions
    python -m src.fundamentals.cli_valuation --ticker TSLA \
        --base-growth 0.15,0.12,0.10 \
        --bull-growth 0.25,0.20,0.15
"""

import argparse
import json
import logging
import sys
from typing import Optional

import yfinance as yf

from src.fundamentals.dataclass import (
    Fundamental, FinancialRaw, Profitability, Solvency,
    Efficiency, CashFlowQuality,
)
from src.fundamentals.scenarios import Scenario
from src.fundamentals.dcf import (
    calculate_dcf, calculate_fcf_multiple, project_fcf_and_eps,
)
from src.fundamentals.extraction import FundamentalExtractor
from src.ingest.db import FundamentalsStorage

logger = logging.getLogger(__name__)

# Default growth assumptions (5 years)
DEFAULT_BASE_GROWTH = [0.25, 0.22, 0.18, 0.15, 0.12]
DEFAULT_BULL_GROWTH = [0.35, 0.30, 0.25, 0.20, 0.15]


def _load_fundamental(ticker: str, db_path: str = "data/stocks.db") -> Fundamental:
    """Load fundamental data from SQLite database.

    Args:
        ticker: Stock ticker symbol.
        db_path: Path to SQLite database.

    Returns:
        Fundamental object.

    Raises:
        ValueError: If no data found for ticker.
    """
    db = FundamentalsStorage(db_path)
    row = db.query(ticker=ticker, limit=1)
    if not row:
        raise ValueError(
            f"No fundamental data found for {ticker} in {db_path}. "
            f"Run with --refresh to fetch from EDGAR first."
        )

    data = row[0]
    shares = data["net_income"] / data["eps_diluted"] if data["eps_diluted"] else None

    raw = FinancialRaw(
        revenue=data["revenue"],
        net_income=data["net_income"],
        operating_income=data["operating_income"],
        free_cash_flow=data["free_cash_flow"],
        total_debt=data["total_debt"],
        cash_and_cash_equivalents=data["cash_and_equivalents"],
        total_assets=data["total_assets"],
        stockholders_equity=data["stockholders_equity"],
        eps_diluted=data["eps_diluted"],
        weighted_average_shares_diluted=shares,
        weighted_average_shares_basic=None,
        eps_basic=None,
        operating_cash_flow=None,
        capital_expenditures=None,
        dividends_paid=None,
        stock_repurchased=None,
        total_liabilities=None,
        current_assets=None,
        current_liabilities=None,
        accounts_receivable=None,
        inventory=None,
        property_plant_equipment_net=None,
        goodwill=None,
        intangible_assets=None,
        accounts_payable=None,
        short_term_debt=None,
        long_term_debt=None,
        retained_earnings=None,
        short_term_investments=None,
        fiscal_period=None,
        filing_date=data["filing_date"],
    )

    profitability = Profitability(
        gross_margin=data.get("gross_margin"),
        operating_margin=data.get("operating_margin"),
        net_margin=data.get("net_margin"),
        roa=data.get("roa"),
        roe=data.get("roe"),
        roic=data.get("roic"),
    )

    solvency = Solvency(
        current_ratio=data.get("current_ratio"),
        quick_ratio=data.get("quick_ratio"),
        debt_to_equity=data.get("debt_to_equity"),
        debt_to_assets=data.get("debt_to_assets"),
    )

    efficiency = Efficiency(
        asset_turnover=data.get("asset_turnover"),
        inventory_turnover=data.get("inventory_turnover"),
        receivables_turnover=data.get("receivables_turnover"),
        dso=data.get("dso"),
        dio=data.get("dio"),
        dpo=data.get("dpo"),
        cash_conversion_cycle=data.get("cash_conversion_cycle"),
    )

    cash_flow_quality = CashFlowQuality(
        fcf_margin=data.get("fcf_margin"),
        fcf_conversion=data.get("fcf_conversion"),
        capex_pct_revenue=data.get("capex_pct_revenue"),
    )

    return Fundamental(
        ticker=ticker,
        company_name=data["company_name"],
        cik=data["cik"],
        fiscal_year_end=data["fiscal_year_end"],
        filing_date=data["filing_date"],
        period_end_date=data["period_end_date"],
        financials=raw,
        profitability=profitability,
        solvency=solvency,
        efficiency=efficiency,
        cash_flow_quality=cash_flow_quality,
    )


def _fetch_market_data(ticker: str) -> dict:
    """Fetch current market data from yfinance.

    Args:
        ticker: Stock ticker symbol.

    Returns:
        Dict with price, beta, market cap, P/E ratios, and 5-year history.
    """
    t = yf.Ticker(ticker)
    info = t.info
    hist = t.history(period="5y")

    return {
        "price": info.get("currentPrice") or info.get("regularMarketPrice"),
        "beta": info.get("beta") or 1.0,
        "market_cap": info.get("marketCap"),
        "forward_pe": info.get("forwardPE"),
        "trailing_pe": info.get("trailingPE"),
        "revenue_ttm": info.get("totalRevenue"),
        "profit_margin": info.get("profitMargins"),
        "hist": {
            "start": hist["Close"].iloc[0] if len(hist) > 0 else None,
            "end": hist["Close"].iloc[-1] if len(hist) > 0 else None,
            "high": hist["High"].max() if len(hist) > 0 else None,
            "low": hist["Low"].min() if len(hist) > 0 else None,
        },
    }


def _calc_market_fcf_multiple(fundamental: Fundamental, price: float) -> float:
    """Calculate the FCF multiple the market currently implies.

    Args:
        fundamental: Fundamental analysis with FCF data.
        price: Current stock price.

    Returns:
        Current P/FCF multiple.
    """
    raw = fundamental.financials
    shares = (
        raw.weighted_average_shares_diluted
        or raw.weighted_average_shares_basic
        or 1
    )
    fcf_per_share = (raw.free_cash_flow or 0) / shares
    if fcf_per_share <= 0:
        return 15.0
    return price / fcf_per_share


def _build_scenario(
    fundamental: Fundamental,
    horizon: int,
    name: str,
    target_multiple: float,
    is_bull: bool = False,
    growth_rates: Optional[list] = None,
) -> Scenario:
    """Build a valuation scenario.

    Args:
        fundamental: Fundamental analysis object.
        horizon: Projection horizon in years.
        name: Scenario name ("base" or "bull").
        target_multiple: Target P/E or FCF multiple.
        is_bull: If True, use bull case parameters (buybacks, margin expansion).
        growth_rates: Custom year-by-year revenue growth rates.

    Returns:
        Scenario object configured for the valuation.
    """
    current_margin = fundamental.profitability.net_margin or 0.55
    fcf_conv = fundamental.cash_flow_quality.fcf_conversion or 0.80
    capex_pct = fundamental.cash_flow_quality.capex_pct_revenue or 0.03

    if growth_rates is not None:
        rev_growth = growth_rates[:horizon]
        while len(rev_growth) < horizon:
            rev_growth.append(rev_growth[-1] * 0.8 if rev_growth[-1] > 0 else 0.05)
    elif not is_bull:
        rev_growth = [0.25, 0.22, 0.18, 0.15, 0.12][:horizon]
        while len(rev_growth) < horizon:
            rev_growth.append(0.08)
    else:  # bull
        rev_growth = [0.35, 0.30, 0.25, 0.20, 0.15][:horizon]
        while len(rev_growth) < horizon:
            rev_growth.append(0.08)

    # Scenario parameters
    base_params = {
        "target_net_margin": current_margin,
        "margin_transition_years": 0,
        "share_count_growth_rates": [0.0] * horizon,
        "risk_free_rate": 4.5,
        "market_risk_premium": 5.5,
        "cost_of_debt": 5.0,
        "terminal_growth_rate": 2.5,
        "fcf_conversion_rate": fcf_conv,
        "capex_pct_revenue": capex_pct,
    }

    bull_params = {
        "target_net_margin": min(current_margin + 0.03, 0.58),
        "margin_transition_years": 3,
        "share_count_growth_rates": [-0.04] * horizon,
        "risk_free_rate": 4.0,
        "market_risk_premium": 5.0,
        "cost_of_debt": 4.5,
        "terminal_growth_rate": 3.5,
        "fcf_conversion_rate": min(fcf_conv * 1.15, 1.25),
        "capex_pct_revenue": capex_pct,
    }

    params = bull_params if is_bull else base_params

    return Scenario(
        name=name,
        horizon=horizon,
        revenue_growth_rates=rev_growth,
        tax_rate=None,
        beta=None,
        target_fcf_multiple=target_multiple,
        **params,
    )


def _calculate_pe_valuation(
    fundamental: Fundamental,
    horizon: int,
    scenario: Scenario,
    price: float,
    target_pe: float,
) -> dict:
    """Calculate P/E-based valuation.

    Projects EPS year-by-year using scenario assumptions, then applies
    the target P/E multiple to the final year's EPS.

    Args:
        fundamental: Fundamental analysis object.
        horizon: Projection horizon in years.
        scenario: Scenario with growth and margin assumptions.
        price: Current stock price.
        target_pe: Target P/E multiple.

    Returns:
        Dict with fair value, upside, projections, and EPS CAGR.
    """
    projections = project_fcf_and_eps(fundamental, horizon, scenario)
    raw = fundamental.financials

    final_eps = projections[-1].eps
    current_eps = raw.eps_diluted or 0

    fair_value = target_pe * final_eps
    upside = (fair_value - price) / price if price > 0 else 0

    if current_eps > 0 and final_eps > 0:
        eps_cagr = (final_eps / current_eps) ** (1 / horizon) - 1
    else:
        eps_cagr = 0.0

    return {
        "fair_value_per_share": fair_value,
        "upside_percent": upside,
        "final_eps": final_eps,
        "projections": [p.to_dict() for p in projections],
        "eps_cagr": eps_cagr,
        "target_pe": target_pe,
    }


def _format_currency(val):
    """Format a dollar value with B/M suffix."""
    if val is None:
        return "N/A"
    if abs(val) >= 1e9:
        return f"${val/1e9:,.2f}B"
    elif abs(val) >= 1e6:
        return f"${val/1e6:,.2f}M"
    return f"${val:,.2f}"


def _format_pct(val):
    """Format a decimal as percentage."""
    if val is None:
        return "N/A"
    return f"{val*100:.2f}%"


def _print_market_data(market: dict):
    """Print current market data."""
    print(f"\n  Current Price:      ${market['price']:.2f}")
    print(f"  Beta:               {market['beta']:.2f}")
    mc = market['market_cap']
    print(f"  Market Cap:         {_format_currency(mc) if mc else 'N/A'}")
    fpe = market['forward_pe']
    print(f"  Forward P/E:        {f'{fpe:.2f}x' if fpe else 'N/A'}")
    tpe = market['trailing_pe']
    print(f"  Trailing P/E:       {f'{tpe:.2f}x' if tpe else 'N/A'}")


def _print_fundamentals(fund: Fundamental):
    """Print key fundamentals."""
    print(f"\n  Revenue:            {_format_currency(fund.financials.revenue)}")
    print(f"  Net Income:         {_format_currency(fund.financials.net_income)}")
    print(f"  Free Cash Flow:     {_format_currency(fund.financials.free_cash_flow)}")
    print(f"  EPS (Diluted):      ${fund.financials.eps_diluted:.2f}")
    print(f"  Net Margin:         {_format_pct(fund.profitability.net_margin)}")
    print(f"  FCF Margin:         {_format_pct(fund.cash_flow_quality.fcf_margin)}")
    print(f"  FCF Conversion:     {_format_pct(fund.cash_flow_quality.fcf_conversion)}")
    print(f"  Total Debt:         {_format_currency(fund.financials.total_debt)}")
    print(f"  Cash:               {_format_currency(fund.financials.cash_and_cash_equivalents)}")
    shares = fund.financials.weighted_average_shares_diluted or 0
    print(f"  Shares (Diluted):   {shares/1e9:.2f}B")


def _print_pe_results(method: str, result: dict, price: float):
    """Print P/E valuation results."""
    print(f"\n  [{method}] Fair Value: ${result['fair_value_per_share']:.2f}  |  "
          f"Upside: {result['upside_percent']*100:+.1f}%  |  "
          f"EPS CAGR: {result['eps_cagr']*100:+.1f}%")
    print(f"\n  {'Year':>4}  {'Revenue':>14}  {'Net Income':>14}  {'EPS':>10}  {'Shares':>10}")
    for p in result['projections']:
        print(f"  {p['year']:>4}  {_format_currency(p['revenue']):>14}  "
              f"{_format_currency(p['net_income']):>14}  "
              f"${p['eps']:>8.2f}  {p['shares_outstanding']/1e9:>8.2f}B")


def _run_valuation(args: argparse.Namespace) -> dict:
    """Run the full valuation analysis.

    Args:
        args: Parsed CLI arguments.

    Returns:
        Dict with all valuation results (for JSON output).
    """
    ticker = args.ticker.upper()
    horizons = args.horizons
    json_only = args.json_output

    # Load or refresh fundamentals
    if args.refresh:
        logger.info("Fetching latest 10-K for %s ...", ticker)
        try:
            fund = FundamentalExtractor.from_company(ticker)
            db = FundamentalsStorage(args.sqlite_path)
            db.upsert_fundamental(fund)
            logger.info("Stored %s in database", ticker)
        except Exception as e:
            logger.error("Failed to fetch 10-K: %s", e)
            sys.exit(1)
    else:
        fund = _load_fundamental(ticker, args.sqlite_path)

    # Fetch market data
    market = _fetch_market_data(ticker)
    price = market["price"]

    # Calculate market-implied FCF multiple (used as base when requested)
    market_fcf_multiple = _calc_market_fcf_multiple(fund, price)

    # Determine base/bull multiples
    if args.auto_multiple:
        # Base = market-implied FCF multiple; Bull = 1.37x (37% premium)
        base_multiple = market_fcf_multiple
        bull_multiple = market_fcf_multiple * 1.37
    else:
        base_multiple = args.base_multiple
        bull_multiple = args.bull_multiple

    # Build output structure
    output = {
        "ticker": ticker,
        "company_name": fund.company_name,
        "current_price": price,
        "beta": market["beta"],
        "market_data": {
            "forward_pe": market["forward_pe"],
            "trailing_pe": market["trailing_pe"],
            "market_cap": market["market_cap"],
        },
        "fundamentals": fund.to_dict(),
        "valuations": {},
    }

    if not json_only:
        print_header(f"{ticker} VALUATION ANALYSIS")
        _print_market_data(market)
        _print_fundamentals(fund)

    scenarios_cfg = []
    if args.pe_only:
        scenarios_cfg.extend([
            ("base", base_multiple, DEFAULT_BASE_GROWTH if args.base_growth is None else None),
            ("bull", bull_multiple, DEFAULT_BULL_GROWTH if args.bull_growth is None else None),
        ])
    else:
        scenarios_cfg.extend([
            ("base_dcf", "DCF (Base)", DEFAULT_BASE_GROWTH if args.base_growth is None else None),
            ("base_fcf", f"FCF Mult ({base_multiple:.1f}x)", DEFAULT_BASE_GROWTH if args.base_growth is None else None),
            ("bull_dcf", "DCF (Bull)", DEFAULT_BULL_GROWTH if args.bull_growth is None else None),
            ("bull_fcf", f"FCF Mult ({bull_multiple:.1f}x)", DEFAULT_BULL_GROWTH if args.bull_growth is None else None),
        ])

    all_results = {}

    for horizon in horizons:
        horizon_results = {}
        for sc_key, sc_label, growth_override in scenarios_cfg:
            is_bull = "bull" in sc_key
            is_dcf = "dcf" in sc_key
            is_fcf = "fcf" in sc_key
            is_pe = args.pe_only

            target = base_multiple if not is_bull else bull_multiple

            scenario = _build_scenario(
                fund, horizon, "base" if not is_bull else "bull",
                target, is_bull=is_bull, growth_rates=growth_override,
            )

            if is_pe:
                result = _calculate_pe_valuation(fund, horizon, scenario, price, target)
                label = f"PE ({target}x)"
                if not json_only:
                    _print_pe_results(label, result, price)
            elif is_dcf:
                dcf_result = calculate_dcf(fund, horizon, scenario, price)
                result = dcf_result.to_dict()
                if not json_only:
                    print(f"\n  [DCF] WACC: {dcf_result.wacc*100:.2f}%  |  "
                          f"EV: {_format_currency(dcf_result.enterprise_value)}  |  "
                          f"Fair Value: ${dcf_result.fair_value_per_share:.2f}  |  "
                          f"Upside: {dcf_result.upside_percent*100:+.1f}%")
                    print(f"  EPS CAGR: {dcf_result.eps_cagr*100:+.1f}%")
            else:
                fcf_result = calculate_fcf_multiple(fund, horizon, scenario, price)
                result = fcf_result.to_dict()
                if not json_only:
                    print(f"\n  [FCF Mult] WACC: {fcf_result.wacc*100:.2f}%  |  "
                          f"EV: {_format_currency(fcf_result.enterprise_value)}  |  "
                          f"Fair Value: ${fcf_result.fair_value_per_share:.2f}  |  "
                          f"Upside: {fcf_result.upside_percent*100:+.1f}%")
                    print(f"  Implied Multiple: {fcf_result.implied_multiple:.2f}x" if fcf_result.implied_multiple else "")
                    print(f"  EPS CAGR: {fcf_result.eps_cagr*100:+.1f}%")

            horizon_results[sc_key] = result

        all_results[horizon] = horizon_results
        output["valuations"][f"{horizon}yr"] = horizon_results

    return output


def print_header(title: str):
    """Print a section header."""
    width = 70
    print(f"\n{'='*width}")
    print(f"  {title}")
    print(f"{'='*width}")


def parse_args(argv=None):
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="DCF/FCF/P/E valuation for stock tickers.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  %(prog)s --ticker NVDA --refresh\n"
            "  %(prog)s --ticker AAPL --horizons 2 5\n"
            "  %(prog)s --ticker MSFT --pe-only --base-multiple 8 --bull-multiple 15\n"
            "  %(prog)s --ticker TSLA --base-growth 0.15,0.12,0.10 --bull-growth 0.25,0.20,0.15\n"
            "  %(prog)s --ticker GOOGL --json > val.json\n"
        ),
    )
    parser.add_argument(
        "--ticker",
        required=True,
        help="Stock ticker symbol (e.g., AAPL, MSFT, NVDA)",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        default=False,
        help="Fetch latest 10-K from EDGAR before valuing",
    )
    parser.add_argument(
        "--horizons",
        nargs="+",
        type=int,
        default=[2, 5],
        help="Projection horizons in years (default: 2 5)",
    )
    parser.add_argument(
        "--base-multiple",
        type=float,
        default=8.0,
        help="Target P/E or FCF multiple for base case (default: 8)",
    )
    parser.add_argument(
        "--bull-multiple",
        type=float,
        default=15.0,
        help="Target P/E or FCF multiple for bull case (default: 15)",
    )
    parser.add_argument(
        "--auto-multiple",
        action="store_true",
        default=False,
        help="Use market-implied FCF multiple as base; bull = 1.37x base",
    )
    parser.add_argument(
        "--pe-only",
        action="store_true",
        default=False,
        help="Use P/E multiple valuation instead of DCF/FCF",
    )
    parser.add_argument(
        "--base-growth",
        type=str,
        default=None,
        help="Comma-separated revenue growth rates for base case (e.g., 0.20,0.15,0.10)",
    )
    parser.add_argument(
        "--bull-growth",
        type=str,
        default=None,
        help="Comma-separated revenue growth rates for bull case (e.g., 0.30,0.25,0.20)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        default=False,
        dest="json_output",
        help="Output results as JSON to stdout (replaces formatted output)",
    )
    parser.add_argument(
        "--sqlite-path",
        default=None,
        help="Path to SQLite database (default: data/stocks.db)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        default=False,
        help="Enable verbose logging",
    )

    return parser.parse_args(argv)


def main(argv=None):
    """CLI entry point."""
    args = parse_args(argv)

    if args.verbose:
        logging.basicConfig(level=logging.DEBUG)
    else:
        logging.basicConfig(level=logging.WARNING)

    # Parse growth rates
    if args.base_growth:
        args.base_growth = [float(x.strip()) for x in args.base_growth.split(",")]
    if args.bull_growth:
        args.bull_growth = [float(x.strip()) for x in args.bull_growth.split(",")]

    db_path = args.sqlite_path or "data/stocks.db"

    try:
        output = _run_valuation(args)
    except ValueError as e:
        logger.error("Error: %s", e)
        sys.exit(1)
    except Exception as e:
        logger.error("Unexpected error: %s", e)
        sys.exit(1)

    if args.json_output:
        print(json.dumps(output, indent=2, default=str))
    elif args.json_output and not args.pe_only:
        # Full JSON output even for DCF/FCF
        print(json.dumps(output, indent=2, default=str))


if __name__ == "__main__":
    sys.exit(main())
