"""Pure calculation functions for fundamental analysis metrics.

Each function handles None inputs gracefully and returns None if
any required input is missing or would cause division by zero.
"""

from typing import Optional
from .dataclass import FinancialRaw


def _safe_divide(numerator: Optional[float], denominator: Optional[float]) -> Optional[float]:
    """Safely divide two numbers, returning None on any issue."""
    if numerator is None or denominator is None or denominator == 0:
        return None
    return numerator / denominator


def calc_gross_margin(raw: FinancialRaw) -> Optional[float]:
    """Gross Margin = Gross Profit / Revenue."""
    return _safe_divide(raw.gross_profit, raw.revenue)


def calc_operating_margin(raw: FinancialRaw) -> Optional[float]:
    """Operating Margin = Operating Income / Revenue."""
    return _safe_divide(raw.operating_income, raw.revenue)


def calc_net_margin(raw: FinancialRaw) -> Optional[float]:
    """Net Margin = Net Income / Revenue."""
    return _safe_divide(raw.net_income, raw.revenue)


def calc_roa(raw: FinancialRaw) -> Optional[float]:
    """Return on Assets = Net Income / Total Assets."""
    return _safe_divide(raw.net_income, raw.total_assets)


def calc_roe(raw: FinancialRaw) -> Optional[float]:
    """Return on Equity = Net Income / Stockholders' Equity."""
    return _safe_divide(raw.net_income, raw.stockholders_equity)


def calc_roic(raw: FinancialRaw) -> Optional[float]:
    """ROIC = NOPAT / Invested Capital.

    NOPAT = Operating Income * (1 - Effective Tax Rate)
    Invested Capital = Total Equity + Total Debt - Cash
    """
    if raw.operating_income is None:
        return None

    tax_rate = raw.effective_tax_rate if raw.effective_tax_rate is not None else 0.0
    nopat = raw.operating_income * (1 - tax_rate)

    equity = raw.stockholders_equity or 0
    debt = raw.total_debt or 0
    cash = raw.cash_and_cash_equivalents or 0
    invested_capital = equity + debt - cash

    if invested_capital == 0:
        return None

    return nopat / invested_capital


def calc_current_ratio(raw: FinancialRaw) -> Optional[float]:
    """Current Ratio = Current Assets / Current Liabilities."""
    return _safe_divide(raw.current_assets, raw.current_liabilities)


def calc_quick_ratio(raw: FinancialRaw) -> Optional[float]:
    """Quick Ratio = (Current Assets - Inventory) / Current Liabilities."""
    if raw.current_assets is None or raw.inventory is None or raw.current_liabilities is None:
        return None
    quick_assets = raw.current_assets - raw.inventory
    return _safe_divide(quick_assets, raw.current_liabilities)


def calc_debt_to_equity(raw: FinancialRaw) -> Optional[float]:
    """Debt-to-Equity = Total Debt / Stockholders' Equity."""
    return _safe_divide(raw.total_debt, raw.stockholders_equity)


def calc_debt_to_assets(raw: FinancialRaw) -> Optional[float]:
    """Debt-to-Assets = Total Debt / Total Assets."""
    return _safe_divide(raw.total_debt, raw.total_assets)


def calc_asset_turnover(raw: FinancialRaw) -> Optional[float]:
    """Asset Turnover = Revenue / Total Assets."""
    return _safe_divide(raw.revenue, raw.total_assets)


def calc_inventory_turnover(raw: FinancialRaw) -> Optional[float]:
    """Inventory Turnover = Cost of Revenue / Inventory."""
    return _safe_divide(raw.cost_of_revenue, raw.inventory)


def calc_receivables_turnover(raw: FinancialRaw) -> Optional[float]:
    """Receivables Turnover = Revenue / Accounts Receivable."""
    return _safe_divide(raw.revenue, raw.accounts_receivable)


def calc_dso(raw: FinancialRaw) -> Optional[float]:
    """Days Sales Outstanding = 365 / Receivables Turnover."""
    receivables_turnover = calc_receivables_turnover(raw)
    if receivables_turnover is None or receivables_turnover == 0:
        return None
    return 365 / receivables_turnover


def calc_dio(raw: FinancialRaw) -> Optional[float]:
    """Days Inventory Outstanding = 365 / Inventory Turnover."""
    inventory_turnover = calc_inventory_turnover(raw)
    if inventory_turnover is None or inventory_turnover == 0:
        return None
    return 365 / inventory_turnover


def calc_dpo(raw: FinancialRaw) -> Optional[float]:
    """Days Payable Outstanding = 365 / (COGS / Accounts Payable)."""
    if raw.cost_of_revenue is None or raw.accounts_payable is None:
        return None
    payables_turnover = _safe_divide(raw.cost_of_revenue, raw.accounts_payable)
    if payables_turnover is None or payables_turnover == 0:
        return None
    return 365 / payables_turnover


def calc_cash_conversion_cycle(raw: FinancialRaw) -> Optional[float]:
    """CCC = DSO + DIO - DPO."""
    dso = calc_dso(raw)
    dio = calc_dio(raw)
    dpo = calc_dpo(raw)
    if dso is None or dio is None or dpo is None:
        return None
    return dso + dio - dpo


def calc_fcf_margin(raw: FinancialRaw) -> Optional[float]:
    """FCF Margin = Free Cash Flow / Revenue."""
    return _safe_divide(raw.free_cash_flow, raw.revenue)


def calc_fcf_conversion(raw: FinancialRaw) -> Optional[float]:
    """FCF Conversion = FCF / Net Income."""
    return _safe_divide(raw.free_cash_flow, raw.net_income)


def calc_capex_pct_revenue(raw: FinancialRaw) -> Optional[float]:
    """CapEx as % of Revenue = CapEx / Revenue."""
    return _safe_divide(raw.capital_expenditures, raw.revenue)


def calc_dilution_rate(
    current_raw: FinancialRaw,
    stock_price: Optional[float] = None,
) -> Optional[float]:
    """Annual dilution rate from stock-based compensation.

    Estimates new shares issued for SBC as a % of diluted share count.
    Uses SBC / Market Cap as the primary proxy. For large-cap companies
    where SBC/MktCap is very low (< 0.5%), uses a fallback based on
    SBC / Net Income (capped at realistic levels), since SBC expense
    is recognized over vesting periods and doesn't immediately hit
    the share count.

    Args:
        current_raw: Current year's raw financial data
        stock_price: Current stock price (optional, used to calculate dilution)

    Returns:
        Dilution rate as a positive fraction (e.g., 0.02 = 2% annual dilution)
        Returns None if insufficient data.
    """
    # Get SBC from cash flow statement
    sbc = getattr(current_raw, 'stock_based_compensation', None)
    if sbc is None or sbc <= 0:
        return None

    shares = (
        current_raw.weighted_average_shares_diluted
        or current_raw.weighted_average_shares_basic
    )
    if shares is None or shares <= 0:
        return None

    # Use stock price if provided, otherwise estimate from EPS
    if stock_price is not None and stock_price > 0:
        price = stock_price
    else:
        eps = current_raw.eps_diluted
        if eps is None or eps <= 0:
            return None
        # Estimate price from typical PE multiples (15-30x)
        # Use 20x as a reasonable default
        price = eps * 20

    market_cap = price * shares

    # Primary: SBC / Market Cap
    dilution = sbc / market_cap

    # For large-cap companies where dilution is tiny, use SBC / Net Income
    # as a fallback (SBC is expensed over vesting period, so this
    # better approximates annual share issuance impact)
    if dilution < 0.005:  # Less than 0.5%
        net_income = current_raw.net_income
        if net_income is not None and net_income > 0:
            fallback = sbc / net_income
            # Cap at reasonable dilution levels (1-3% for tech)
            dilution = min(fallback, 0.03)
            if dilution < 0.005:
                return None  # Still too low, no meaningful dilution

    # Sanity check: typical dilution is 0.5-5%
    if dilution < 0.005 or dilution > 0.10:
        return None

    return dilution


def calc_nopat(raw: FinancialRaw) -> Optional[float]:
    """NOPAT = Operating Income × (1 - Effective Tax Rate).

    Also known as EBIT(1 - t). Represents the profit a company would generate
    if it had no debt and held only operating assets.

    Args:
        raw: Raw financial data

    Returns:
        NOPAT in dollars, or None if inputs are missing
    """
    if raw.operating_income is None:
        return None
    tax_rate = raw.effective_tax_rate if raw.effective_tax_rate is not None else 0.0
    return raw.operating_income * (1 - tax_rate)


def calc_working_capital(raw: FinancialRaw) -> Optional[float]:
    """Non-cash working capital = (Current Assets - Cash) - (Current Liabilities - Short-term debt).

    This represents the working capital actually tied up in operations,
    excluding cash holdings and short-term debt (which are financing activities).

    Args:
        raw: Raw financial data

    Returns:
        Non-cash working capital in dollars, or None if inputs are missing
    """
    if raw.current_assets is None or raw.current_liabilities is None:
        return None

    cash = raw.cash_and_cash_equivalents or 0
    st_debt = raw.short_term_debt or 0

    non_cash_current_assets = raw.current_assets - cash
    non_debt_current_liabilities = raw.current_liabilities - st_debt

    return non_cash_current_assets - non_debt_current_liabilities


def calc_reinvestment_rate(
    current_raw: FinancialRaw,
    previous_raw: Optional[FinancialRaw] = None,
) -> Optional[float]:
    """Reinvestment rate = (CapEx - Depreciation + ΔWorking Capital) / NOPAT.

    This measures what fraction of operating profits a company reinvests back
    into the business. A negative value means the company is a net cash generator
    (e.g., returning capital via buybacks/dividends).

    ΔWorking Capital is calculated from consecutive balance sheets if
    `previous_raw` is provided; otherwise it defaults to 0.

    Args:
        current_raw: Current year's raw financial data
        previous_raw: Previous year's raw financial data (for ΔWC calculation)

    Returns:
        Reinvestment rate as a fraction (e.g., 0.15 = 15%), or None if inputs are missing
    """
    nopat = calc_nopat(current_raw)
    if nopat is None or nopat == 0:
        return None

    capex = current_raw.capital_expenditures or 0
    depreciation = current_raw.depreciation_and_amortization or 0

    # ΔWorking Capital from balance sheet change
    delta_wc = 0.0
    if previous_raw is not None:
        current_wc = calc_working_capital(current_raw)
        previous_wc = calc_working_capital(previous_raw)
        if current_wc is not None and previous_wc is not None:
            delta_wc = current_wc - previous_wc

    reinvestment = capex - depreciation + delta_wc

    # Guard against NOPAT >> reinvestment giving absurd rates
    if abs(reinvestment) / nopat > 10:
        return None

    return reinvestment / nopat


def calc_sustainable_growth_rate(
    current_raw: FinancialRaw,
    previous_raw: Optional[FinancialRaw] = None,
) -> Optional[float]:
    """Sustainable growth rate = Reinvestment Rate × ROIC.

    The maximum growth rate a company can achieve without increasing its
    financial leverage (i.e., from organic operations only).

    Args:
        current_raw: Current year's raw financial data
        previous_raw: Previous year's raw financial data (for ΔWC calculation)

    Returns:
        Sustainable growth rate as a decimal (e.g., 0.05 = 5% per year),
        or None if inputs are missing

    Raises:
        ValueError: If growth rate exceeds 50% (likely data error)
    """
    reinvestment_rate = calc_reinvestment_rate(current_raw, previous_raw)
    if reinvestment_rate is None:
        return None

    roic = calc_roic(current_raw)
    if roic is None:
        return None

    g = reinvestment_rate * roic

    # Sanity check: growth rates > 50% are almost certainly data errors
    if g > 0.50:
        raise ValueError(
            f"Implausible sustainable growth rate: {g:.1%} "
            f"(reinvestment={reinvestment_rate:.1%}, ROIC={roic:.1%}). "
            f"Check inputs."
        )

    return g
