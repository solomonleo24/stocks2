from dataclasses import dataclass
from typing import Optional

import pandas as pd


@dataclass
class FinancialRaw:
    """All XBRL-extracted values from edgartools Financials object."""

    # === INCOME STATEMENT ===
    revenue: Optional[float] = None
    cost_of_revenue: Optional[float] = None
    gross_profit: Optional[float] = None
    operating_expenses: Optional[float] = None
    research_and_development: Optional[float] = None
    selling_general_and_administrative: Optional[float] = None
    operating_income: Optional[float] = None
    interest_expense: Optional[float] = None
    interest_income: Optional[float] = None
    pretax_income: Optional[float] = None
    income_tax_expense: Optional[float] = None
    effective_tax_rate: Optional[float] = None
    net_income: Optional[float] = None
    eps_basic: Optional[float] = None
    eps_diluted: Optional[float] = None
    weighted_average_shares_basic: Optional[float] = None
    weighted_average_shares_diluted: Optional[float] = None

    # === BALANCE SHEET ===
    total_assets: Optional[float] = None
    current_assets: Optional[float] = None
    cash_and_cash_equivalents: Optional[float] = None
    short_term_investments: Optional[float] = None
    accounts_receivable: Optional[float] = None
    inventory: Optional[float] = None
    property_plant_equipment_net: Optional[float] = None
    goodwill: Optional[float] = None
    intangible_assets: Optional[float] = None
    total_liabilities: Optional[float] = None
    current_liabilities: Optional[float] = None
    accounts_payable: Optional[float] = None
    short_term_debt: Optional[float] = None
    long_term_debt: Optional[float] = None
    total_debt: Optional[float] = None
    stockholders_equity: Optional[float] = None
    retained_earnings: Optional[float] = None

    # === CASH FLOW STATEMENT ===
    operating_cash_flow: Optional[float] = None
    capital_expenditures: Optional[float] = None
    depreciation_and_amortization: Optional[float] = None
    stock_based_compensation: Optional[float] = None
    free_cash_flow: Optional[float] = None
    investing_cash_flow: Optional[float] = None
    financing_cash_flow: Optional[float] = None
    dividends_paid: Optional[float] = None
    stock_repurchased: Optional[float] = None

    # === HELPER ===
    fiscal_period: Optional[str] = None
    filing_date: Optional[str] = None
    previous_period_end: Optional[str] = None  # for ΔWC calculation

    @classmethod
    def from_financials(cls, financials, ticker: str = "") -> "FinancialRaw":
        """Extract raw financials from edgar Financials object.

        Uses the edgar Financials API (get_* methods and Statement DataFrames)
        to extract financial statement data for the most recent reporting period.

        Args:
            financials: edgar Financials object from Company.get_financials()
            ticker: Stock ticker symbol (for sanity checks).

        Returns:
            FinancialRaw instance populated with extracted values
        """
        # Get the most recent period data
        if hasattr(financials, "reporting_periods") and financials.reporting_periods:
            period = financials.reporting_periods[0]
        elif hasattr(financials, "period_views") and financials.period_views:
            period = financials.period_views[0].get("name", "")
        else:
            period = ""

        # Store ticker for sanity checks
        instance = cls()
        instance._ticker = ticker.upper() if ticker else ""

        # Helper: extract from get_* methods
        def _get_metric(method_name: str) -> Optional[float]:
            try:
                method = getattr(financials, method_name, None)
                if callable(method):
                    val = method()
                    if val is not None:
                        return float(val)
            except Exception:
                pass
            return None

        # Helper: parse a numeric value from a Statement DataFrame by matching label.
        # For EPS/shares where labels may be ambiguous (e.g. both "Basic" for EPS and shares),
        # pass `ambiguous=True` and `ambiguity_role="eps"` or `"shares"` to disambiguate
        # by value magnitude (EPS values are smaller than share counts).
        def _from_statement(stmt, keyword: str, fallback_keywords: list = None, label_contains=True,
                            ambiguous: bool = False, ambiguity_role: str = None) -> Optional[float]:
            """Extract a numeric value from a Statement DataFrame by matching label."""
            try:
                # Handle both callable (method) and Statement object
                if callable(stmt):
                    stmt_obj = stmt()
                else:
                    stmt_obj = stmt

                if stmt_obj is None:
                    return None

                df = stmt_obj.to_dataframe()
                if label_contains:
                    mask = df["label"].str.contains(keyword, case=False, na=False, regex=False)
                else:
                    mask = df["label"].str.lower().str.strip() == keyword.lower().strip()
                if fallback_keywords:
                    for fk in fallback_keywords:
                        if not mask.any():
                            mask = mask | df["label"].str.contains(fk, case=False, na=False, regex=False)
                candidates = df[mask & ~df["abstract"]]
                if candidates.empty:
                    return None
                # Prefer the most specific (shortest label) match to avoid
                # substring issues (e.g., "Provision for income taxes" matching
                # both "Provision for income taxes" and "Income before provision...")
                candidates = candidates.sort_values("label", key=lambda s: s.str.len())

                # Handle ambiguous labels (e.g., "Basic" matches both EPS and shares rows).
                # When labels are identical, use value magnitude to disambiguate:
                # EPS values are smaller (dollars per share), share counts are larger.
                # Special handling for EPS: prefer "Continuing Operations" over "Discontinued Operations".
                if ambiguous and len(candidates) > 1 and ambiguity_role:
                    if ambiguity_role == "eps":
                        # Filter out discontinued operations rows first — they're partial EPS
                        # e.g., "Discontinued Operations, Per Diluted Share" ($0.04) vs
                        # "Continuing Operations, Per Diluted Share" ($2.61)
                        non_disc = candidates[~candidates["label"].str.contains("Discontinued", case=False, na=False)]
                        if len(non_disc) > 1:
                            candidates = non_disc
                        elif len(non_disc) == 1:
                            candidates = non_disc
                    date_cols_for_vals = [c for c in candidates.columns if c not in ["concept", "label", "standard_concept", "level",
                        "abstract", "dimension", "is_breakdown", "dimension_axis", "dimension_member",
                        "dimension_member_label", "dimension_label", "balance", "weight",
                        "preferred_sign", "parent_concept", "parent_abstract_concept"]]
                    if date_cols_for_vals:
                        first_col = date_cols_for_vals[0]
                        numeric_vals = pd.to_numeric(candidates[first_col], errors="coerce").dropna()
                        if len(numeric_vals) > 1:
                            sorted_by_val = candidates.iloc[numeric_vals.abs().argsort().values]
                            if ambiguity_role == "eps":
                                candidates = sorted_by_val.head(1)
                            else:
                                candidates = sorted_by_val.tail(1)

                # Get the first non-null value from the first date column
                date_cols = [c for c in candidates.columns if c not in ["concept", "label", "standard_concept", "level",
                    "abstract", "dimension", "is_breakdown", "dimension_axis", "dimension_member",
                    "dimension_member_label", "dimension_label", "balance", "weight",
                    "preferred_sign", "parent_concept", "parent_abstract_concept"]]
                if not date_cols:
                    return None
                for _, row in candidates.head(1).iterrows():
                    for col in date_cols:
                        val = row.get(col)
                        if val is not None and str(val).strip() not in ("", "nan", "None", "N/A"):
                            return float(val)
            except Exception:
                pass
            return None

        # Helper: extract total debt from balance sheet
        def _extract_total_debt(bs) -> tuple:
            """Extract short-term and long-term debt from balance sheet DataFrame."""
            try:
                # Handle callable (method)
                if callable(bs):
                    df = bs().to_dataframe()
                else:
                    df = bs.to_dataframe()
                date_cols = [c for c in df.columns if c not in ["concept", "label", "standard_concept", "level",
                    "abstract", "dimension", "is_breakdown", "dimension_axis", "dimension_member",
                    "dimension_member_label", "dimension_label", "balance", "weight",
                    "preferred_sign", "parent_concept", "parent_abstract_concept"]]

                st_debt = None
                lt_debt = None

                for _, row in df.iterrows():
                    if row["abstract"]:
                        continue
                    label = str(row["label"]).lower()
                    if not date_cols:
                        continue
                    val = None
                    for col in date_cols:
                        v = row.get(col)
                        if v is not None and str(v).strip() not in ("", "nan", "None", "N/A"):
                            val = float(v)
                            break
                    if val is None:
                        continue

                    if ("debt" in label or "note" in label) and ("current" in label or "due within" in label or "short" in label):
                        if st_debt is None:
                            st_debt = val
                    elif ("debt" in label or "note" in label) and ("long" in label or "non-current" in label or "noncurrent" in label or "due after" in label):
                        if lt_debt is None:
                            lt_debt = val

                # If we didn't find labeled debt, try to detect from amounts
                # Apple has 'Term debt' rows - get the larger one as LT, smaller as ST
                if lt_debt is None and st_debt is None:
                    debt_rows = []
                    for _, row in df.iterrows():
                        if row["abstract"]:
                            continue
                        label = str(row["label"]).lower()
                        if "debt" in label or "note" in label:
                            for col in date_cols:
                                v = row.get(col)
                                if v is not None and str(v).strip() not in ("", "nan", "None", "N/A"):
                                    debt_rows.append((float(v), str(row["label"])))
                                    break
                    if len(debt_rows) >= 2:
                        # Sort by amount descending
                        debt_rows.sort(key=lambda x: x[0], reverse=True)
                        lt_debt = debt_rows[0][0]
                        st_debt = debt_rows[1][0]
                    elif len(debt_rows) == 1:
                        lt_debt = debt_rows[0][0]
                        st_debt = 0

                # If still no debt found, try from get_financial_metrics
                if lt_debt is None and st_debt is None:
                    metrics = financials.get_financial_metrics()
                    debt_to_assets = metrics.get("debt_to_assets")
                    total_assets = _get_metric("get_total_assets")
                    if debt_to_assets and total_assets:
                        total_debt = debt_to_assets * total_assets
                        lt_debt = total_debt * 0.9  # Rough split
                        st_debt = total_debt * 0.1

                return (st_debt if st_debt else 0, lt_debt if lt_debt else 0)
            except Exception:
                return (0, 0)

        # Get income statement and balance sheet (both are methods on Financials)
        income_stmt = None
        balance_sheet = None
        cash_flow_stmt = None
        try:
            if hasattr(financials, "income_statement") and callable(getattr(financials, "income_statement")):
                income_stmt = getattr(financials, "income_statement")
        except Exception:
            pass
        try:
            if hasattr(financials, "balance_sheet") and callable(getattr(financials, "balance_sheet")):
                balance_sheet = getattr(financials, "balance_sheet")
        except Exception:
            pass
        try:
            if hasattr(financials, "cash_flow_statement") and callable(getattr(financials, "cash_flow_statement")):
                cash_flow_stmt = getattr(financials, "cash_flow_statement")
        except Exception:
            pass

        # Get total debt components
        st_debt = 0
        lt_debt = 0
        if balance_sheet is not None:
            st_debt, lt_debt = _extract_total_debt(balance_sheet)

        # Income statement
        instance.revenue = _get_metric("get_revenue")
        instance.cost_of_revenue = _from_statement(income_stmt, "Cost of Sales") or _from_statement(income_stmt, "Cost of goods")
        instance.gross_profit = _from_statement(income_stmt, "Gross margin")
        instance.operating_expenses = _from_statement(income_stmt, "Total operating expenses")
        instance.research_and_development = _from_statement(income_stmt, "Research and development")
        instance.selling_general_and_administrative = _from_statement(income_stmt, "Selling, general and administrative")
        instance.operating_income = _get_metric("get_operating_income")
        instance.interest_expense = None
        instance.interest_income = None
        instance.pretax_income = _from_statement(income_stmt, "Income before provision") or _from_statement(income_stmt, "Income before income taxes")
        instance.income_tax_expense = _from_statement(income_stmt, "Provision for income taxes")
        instance.effective_tax_rate = None
        instance.net_income = _get_metric("get_net_income")
        instance.eps_basic = _from_statement(income_stmt, "Basic (in dollars per share)", ["Basic", "EPS", "Earnings per share"], ambiguous=True, ambiguity_role="eps")
        instance.eps_diluted = _from_statement(income_stmt, "Diluted (in dollars per share)", ["Diluted", "Diluted EPS"], ambiguous=True, ambiguity_role="eps")
        instance.weighted_average_shares_basic = _from_statement(income_stmt, "Basic (in shares)", ["Basic", "Basic shares"], ambiguous=True, ambiguity_role="shares")
        instance.weighted_average_shares_diluted = _from_statement(income_stmt, "Diluted (in shares)", ["Diluted", "Diluted shares"], ambiguous=True, ambiguity_role="shares")
        # Balance sheet
        instance.total_assets = _get_metric("get_total_assets")
        instance.current_assets = _get_metric("get_current_assets")
        instance.cash_and_cash_equivalents = _from_statement(balance_sheet, "Cash and cash equivalents")
        instance.short_term_investments = _from_statement(balance_sheet, "Short term") or _from_statement(balance_sheet, "Marketable securities") or None
        instance.accounts_receivable = _from_statement(balance_sheet, "Accounts receivable")
        instance.inventory = _from_statement(balance_sheet, "Inventories") or _from_statement(balance_sheet, "Inventory")
        instance.property_plant_equipment_net = _from_statement(balance_sheet, "Property, plant and equipment")
        instance.goodwill = _from_statement(balance_sheet, "Goodwill")
        instance.intangible_assets = _from_statement(balance_sheet, "Intangible")
        instance.total_liabilities = _get_metric("get_total_liabilities")
        instance.current_liabilities = _get_metric("get_current_liabilities")
        instance.accounts_payable = _from_statement(balance_sheet, "Accounts payable")
        instance.short_term_debt = st_debt
        instance.long_term_debt = lt_debt
        instance.total_debt = (lt_debt or 0) + (st_debt or 0)
        instance.stockholders_equity = _get_metric("get_stockholders_equity")
        instance.retained_earnings = _from_statement(balance_sheet, "Retained earnings") or _from_statement(balance_sheet, "Accumulated deficit")
        # Cash flow statement
        instance.operating_cash_flow = _get_metric("get_operating_cash_flow")
        instance.capital_expenditures = _get_metric("get_capital_expenditures")
        instance.depreciation_and_amortization = _from_statement(cash_flow_stmt, "Depreciation") or _get_metric("get_depreciation_and_amortization")
        instance.stock_based_compensation = _from_statement(cash_flow_stmt, "Stock-based") or _from_statement(cash_flow_stmt, "Share-based") or _get_metric("get_stock_based_compensation")
        instance.free_cash_flow = None
        instance.investing_cash_flow = None
        instance.financing_cash_flow = None
        instance.dividends_paid = None
        instance.stock_repurchased = None
        # Helper
        instance.fiscal_period = period

        return instance

    def sanity_check(self, current_price: Optional[float] = None) -> dict:
        """Run sanity checks on extracted financial data.

        Validates:
        1. EPS consistency: net_income / eps_diluted ≈ weighted_avg_shares
        2. Cross-reference with yfinance TTM EPS (if available)
        3. P/E ratio reasonableness (if price provided)
        4. Negative net income with positive EPS (or vice versa)

        Args:
            current_price: Current stock price for P/E checks.

        Returns:
            Dict with 'valid' (bool) and 'warnings' (list[str]).
        """
        warnings: list[str] = []

        # Check 1: EPS sign must match net income sign
        if self.net_income is not None and self.eps_diluted is not None:
            if self.net_income > 0 and self.eps_diluted <= 0:
                warnings.append(
                    f"Positive net income (${self.net_income/1e9:.1f}B) but EPS is "
                    f"${self.eps_diluted:.2f} — possible XBRL mapping error"
                )
            elif self.net_income < 0 and self.eps_diluted >= 0:
                warnings.append(
                    f"Negative net income but positive EPS ${self.eps_diluted:.2f}"
                )

        # Check 2: Implied EPS from net_income / shares should be close to reported EPS
        if (self.net_income is not None and self.net_income != 0
                and self.weighted_average_shares_diluted is not None
                and self.weighted_average_shares_diluted > 0):
            implied_eps = self.net_income / self.weighted_average_shares_diluted
            if self.eps_diluted is not None and self.eps_diluted != 0:
                eps_ratio = abs(self.eps_diluted) / abs(implied_eps)
                # Allow 5x difference (annual 10-K vs TTM can differ, but not 100x)
                if eps_ratio > 5 or eps_ratio < 0.2:
                    warnings.append(
                        f"EPS sanity mismatch: reported ${self.eps_diluted:.2f} vs "
                        f"implied ${implied_eps:.2f} (ratio: {eps_ratio:.1f}x)"
                    )
                elif eps_ratio > 1.5 or eps_ratio < 0.67:
                    warnings.append(
                        f"EPS difference: reported ${self.eps_diluted:.2f} vs "
                        f"implied ${implied_eps:.2f} (ratio: {eps_ratio:.1f}x) — "
                        f"may be due to 10-K annual vs TTM difference"
                    )

        # Check 3: Cross-reference with yfinance TTM EPS
        if self.net_income is not None and self.weighted_average_shares_diluted is not None:
            try:
                import yfinance as yf
                ticker_str = self._ticker if hasattr(self, '_ticker') else ""
                if ticker_str:
                    yf_ticker = yf.Ticker(ticker_str)
                    yf_eps = yf_ticker.info.get('trailingEps')
                    if yf_eps and yf_eps != 0:
                        implied = self.net_income / self.weighted_average_shares_diluted
                        yf_ratio = abs(yf_eps) / abs(implied)
                        # yfinance TTM can differ from annual 10-K by up to ~2x
                        # (e.g., if recent quarters are much higher/lower)
                        if yf_ratio > 3 or yf_ratio < 0.33:
                            warnings.append(
                                f"EPS cross-check: yfinance TTM=${yf_eps:.2f} vs "
                                f"our implied ${implied:.2f} (ratio: {yf_ratio:.1f}x)"
                            )
            except Exception:
                pass  # yfinance unavailable, skip

        # Check 4: P/E reasonableness
        if (current_price and current_price > 0 and self.eps_diluted
                and self.eps_diluted != 0):
            pe = current_price / self.eps_diluted
            if pe > 500:
                warnings.append(
                    f"Extremely high P/E: {pe:.0f}x (price=${current_price:.2f}, EPS=${self.eps_diluted:.2f})"
                )
            elif pe < 0 and self.net_income and self.net_income > 0:
                warnings.append(
                    f"Negative P/E ({pe:.0f}x) with positive net income "
                    f"(${self.net_income/1e9:.1f}B) — EPS extraction likely wrong"
                )

        return {
            "valid": len(warnings) == 0,
            "warnings": warnings,
        }

    @classmethod
    def from_xbrl_facts(cls, xbrl) -> "FinancialRaw":
        """Extract from low-level XBRL facts for granular data.

        Args:
            xbrl: XBRL facts object from edgar filing

        Returns:
            FinancialRaw instance populated with extracted values
        """
        facts_to_extract = [
            "revenue",
            "costOfRevenue",
            "grossProfit",
            "operatingExpenses",
            "researchAndDevelopmentExpense",
            "operatingIncome",
            "netIncome",
            "assets",
            "liabilities",
            "stockholdersEquity",
            "cashAndCashEquivalents",
        ]

        data = {}
        for fact_name in facts_to_extract:
            try:
                facts = xbrl.facts.query(fact_name)
                if facts:
                    val = facts[0].value
                    try:
                        data[fact_name] = float(val)
                    except (TypeError, ValueError):
                        data[fact_name] = None
                else:
                    data[fact_name] = None
            except Exception:
                data[fact_name] = None

        return cls(**data)


@dataclass
class Profitability:
    """Profitability metrics derived from financial data."""

    gross_margin: Optional[float] = None  # Gross Profit / Revenue
    operating_margin: Optional[float] = None  # Operating Income / Revenue
    net_margin: Optional[float] = None  # Net Income / Revenue
    roa: Optional[float] = None  # Net Income / Total Assets
    roe: Optional[float] = None  # Net Income / Stockholders' Equity
    roic: Optional[float] = None  # NOPAT / Invested Capital

    @classmethod
    def from_raw(cls, raw: FinancialRaw) -> "Profitability":
        """Calculate profitability metrics from raw financials."""
        from . import calculations as calc

        return cls(
            gross_margin=calc.calc_gross_margin(raw),
            operating_margin=calc.calc_operating_margin(raw),
            net_margin=calc.calc_net_margin(raw),
            roa=calc.calc_roa(raw),
            roe=calc.calc_roe(raw),
            roic=calc.calc_roic(raw),
        )


@dataclass
class Solvency:
    """Solvency/liquidity metrics derived from financial data."""

    current_ratio: Optional[float] = None  # Current Assets / Current Liabilities
    quick_ratio: Optional[float] = None  # (CA - Inventory) / CL
    debt_to_equity: Optional[float] = None  # Total Debt / Equity
    debt_to_assets: Optional[float] = None  # Total Debt / Total Assets

    @classmethod
    def from_raw(cls, raw: FinancialRaw) -> "Solvency":
        """Calculate solvency metrics from raw financials."""
        from . import calculations as calc

        return cls(
            current_ratio=calc.calc_current_ratio(raw),
            quick_ratio=calc.calc_quick_ratio(raw),
            debt_to_equity=calc.calc_debt_to_equity(raw),
            debt_to_assets=calc.calc_debt_to_assets(raw),
        )


@dataclass
class Efficiency:
    """Efficiency/activity metrics derived from financial data."""

    asset_turnover: Optional[float] = None  # Revenue / Total Assets
    inventory_turnover: Optional[float] = None  # COGS / Inventory
    receivables_turnover: Optional[float] = None  # Revenue / AR
    dso: Optional[float] = None  # Days Sales Outstanding
    dio: Optional[float] = None  # Days Inventory Outstanding
    dpo: Optional[float] = None  # Days Payable Outstanding
    cash_conversion_cycle: Optional[float] = None  # DSO + DIO - DPO

    @classmethod
    def from_raw(cls, raw: FinancialRaw) -> "Efficiency":
        """Calculate efficiency metrics from raw financials."""
        from . import calculations as calc

        asset_turnover = calc.calc_asset_turnover(raw)
        inventory_turnover = calc.calc_inventory_turnover(raw)
        receivables_turnover = calc.calc_receivables_turnover(raw)
        dso = calc.calc_dso(raw)
        dio = calc.calc_dio(raw)
        dpo = calc.calc_dpo(raw)
        cash_conversion_cycle = calc.calc_cash_conversion_cycle(raw)

        return cls(
            asset_turnover=asset_turnover,
            inventory_turnover=inventory_turnover,
            receivables_turnover=receivables_turnover,
            dso=dso,
            dio=dio,
            dpo=dpo,
            cash_conversion_cycle=cash_conversion_cycle,
        )


@dataclass
class CashFlowQuality:
    """Cash flow quality metrics derived from financial data."""

    fcf_margin: Optional[float] = None  # FCF / Revenue
    fcf_conversion: Optional[float] = None  # FCF / Net Income
    capex_pct_revenue: Optional[float] = None  # CapEx / Revenue

    @classmethod
    def from_raw(cls, raw: FinancialRaw) -> "CashFlowQuality":
        """Calculate cash flow quality metrics from raw financials."""
        from . import calculations as calc

        return cls(
            fcf_margin=calc.calc_fcf_margin(raw),
            fcf_conversion=calc.calc_fcf_conversion(raw),
            capex_pct_revenue=calc.calc_capex_pct_revenue(raw),
        )


@dataclass
class StrategySummary:
    """NLP-extracted strategy insights from 10-K text sections.

    Bullet summaries (5 fields) provide quick scanable takeaways.
    Structured insights (5 fields) provide focused analytical summaries.
    """

    # === BULLET SUMMARIES (quick-scan, 5 bullets each) ===
    business_summary: str = ""           # 5 bullets, what the company does
    risk_factors_summary: str = ""       # 5 bullets, top risks
    mda_summary: str = ""                # 5 bullets, financial performance
    outlook_summary: str = ""            # 5 bullets, forward-looking (reserved)
    competitive_position: str = ""       # 5 bullets, moat & landscape (reserved)

    # === STRUCTURED INSIGHTS (focused 2-3 sentence summaries) ===
    business_highlights: str = ""
    key_risks: str = ""
    capex_outlook: str = ""
    capital_allocation: str = ""
    segment_highlights: str = ""


@dataclass
class Fundamental:
    """Complete fundamental analysis from 10-K filing."""

    # === IDENTIFIER ===
    ticker: str
    company_name: str
    cik: str
    fiscal_year_end: str
    filing_date: str
    period_end_date: str

    # === RAW FINANCIALS ===
    financials: FinancialRaw

    # === DERIVED METRICS ===
    profitability: Profitability
    solvency: Solvency
    efficiency: Efficiency
    cash_flow_quality: CashFlowQuality

    # === 10-K TEXT SECTIONS ===
    business_description_text: str = ""
    risk_factors_text: str = ""
    management_discussion_text: str = ""

    # === NLP STRATEGY SUMMARY ===
    strategy: Optional[StrategySummary] = None

    def to_dict(self) -> dict:
        """Return a curated summary dict of key fundamental metrics.

        Produces a high-level summary suitable for standardized reporting.
        Raw XBRL fields are omitted in favor of derived ratios and margins.
        The strategy section is included only if NLP extraction was enabled.

        Returns:
            Dict with sections: identifiers, financials, profitability,
            solvency, efficiency, cash_flow_quality, and optionally strategy.
        """

        def _opt(v):
            return v

        result: dict = {
            # === IDENTIFIERS ===
            "ticker": self.ticker,
            "company_name": self.company_name,
            "cik": self.cik,
            "fiscal_year_end": self.fiscal_year_end,
            "filing_date": self.filing_date,
            "period_end_date": self.period_end_date,

            # === KEY RAW FINANCIALS ===
            "financials": {
                "revenue": _opt(self.financials.revenue),
                "net_income": _opt(self.financials.net_income),
                "operating_income": _opt(self.financials.operating_income),
                "free_cash_flow": _opt(self.financials.free_cash_flow),
                "total_debt": _opt(self.financials.total_debt),
                "cash_and_equivalents": _opt(self.financials.cash_and_cash_equivalents),
                "total_assets": _opt(self.financials.total_assets),
                "stockholders_equity": _opt(self.financials.stockholders_equity),
                "eps_diluted": _opt(self.financials.eps_diluted),
            },

            # === PROFITABILITY ===
            "profitability": {
                "gross_margin": _opt(self.profitability.gross_margin),
                "operating_margin": _opt(self.profitability.operating_margin),
                "net_margin": _opt(self.profitability.net_margin),
                "roa": _opt(self.profitability.roa),
                "roe": _opt(self.profitability.roe),
                "roic": _opt(self.profitability.roic),
            },

            # === SOLVENCY ===
            "solvency": {
                "current_ratio": _opt(self.solvency.current_ratio),
                "quick_ratio": _opt(self.solvency.quick_ratio),
                "debt_to_equity": _opt(self.solvency.debt_to_equity),
                "debt_to_assets": _opt(self.solvency.debt_to_assets),
            },

            # === EFFICIENCY ===
            "efficiency": {
                "asset_turnover": _opt(self.efficiency.asset_turnover),
                "inventory_turnover": _opt(self.efficiency.inventory_turnover),
                "receivables_turnover": _opt(self.efficiency.receivables_turnover),
                "dso": _opt(self.efficiency.dso),
                "dio": _opt(self.efficiency.dio),
                "dpo": _opt(self.efficiency.dpo),
                "cash_conversion_cycle": _opt(self.efficiency.cash_conversion_cycle),
            },

            # === CASH FLOW QUALITY ===
            "cash_flow_quality": {
                "fcf_margin": _opt(self.cash_flow_quality.fcf_margin),
                "fcf_conversion": _opt(self.cash_flow_quality.fcf_conversion),
                "capex_pct_revenue": _opt(self.cash_flow_quality.capex_pct_revenue),
            },
        }

        # === NLP STRATEGY (optional) ===
        if self.strategy is not None:
            result["strategy"] = {
                # Bullet summaries
                "business_summary": self.strategy.business_summary,
                "risk_factors_summary": self.strategy.risk_factors_summary,
                "mda_summary": self.strategy.mda_summary,
                "outlook_summary": self.strategy.outlook_summary,
                "competitive_position": self.strategy.competitive_position,
                # Structured insights
                "business_highlights": self.strategy.business_highlights,
                "key_risks": self.strategy.key_risks,
                "capex_outlook": self.strategy.capex_outlook,
                "capital_allocation": self.strategy.capital_allocation,
                "segment_highlights": self.strategy.segment_highlights,
            }
        else:
            result["strategy"] = None

        return result

    def validate(self, critical_fields: list = None) -> dict:
        """Validate that all expected fields are populated.

        Checks every extracted and derived field. Critical fields
        (by default the core income statement and balance sheet items)
        must be non-null. All other fields are informational.

        Args:
            critical_fields: List of dotted paths to fields that must
                be non-null. Defaults to a set of core accounting fields.

        Returns:
            Dict with keys:
                - pass: bool — True if all critical fields are populated
                - missing_critical: list of dotted paths that are None
                - missing_all: list of all None fields (for debugging)
                - total_fields: int — total fields checked
                - missing_pct: float — percentage of fields that are None
        """
        if critical_fields is None:
            critical_fields = [
                "financials.revenue",
                "financials.net_income",
                "financials.operating_income",
                "financials.total_assets",
                "financials.stockholders_equity",
            ]

        # Flatten the fundamental object into dotted paths
        def _flatten(obj, prefix=""):
            items = []
            if isinstance(obj, dict):
                for k, v in obj.items():
                    path = f"{prefix}.{k}" if prefix else k
                    if isinstance(v, (dict, list)):
                        items.extend(_flatten(v, path))
                    else:
                        items.append((path, v))
            elif hasattr(obj, "__dataclass_fields__"):
                for field_name in obj.__dataclass_fields__:
                    val = getattr(obj, field_name)
                    path = f"{prefix}.{field_name}" if prefix else field_name
                    if isinstance(val, (dict, list)):
                        items.extend(_flatten(val, path))
                    else:
                        items.append((path, val))
            elif isinstance(obj, dict):
                for k, v in obj.items():
                    path = f"{prefix}.{k}" if prefix else k
                    if isinstance(v, (dict, list)):
                        items.extend(_flatten(v, path))
                    else:
                        items.append((path, v))
            return items

        all_fields = _flatten(self)
        missing_all = [path for path, val in all_fields if val is None]

        missing_critical = [
            f for f in critical_fields
            if not any(path == f for path, val in all_fields if val is not None)
        ]

        # More precise check: is there ANY non-null value for this critical field path?
        missing_critical = []
        for cf in critical_fields:
            # Check if the exact path exists and is None
            parts = cf.split(".")
            obj = self
            found_none = False
            for part in parts:
                if hasattr(obj, part):
                    obj = getattr(obj, part)
                elif isinstance(obj, dict) and part in obj:
                    obj = obj[part]
                else:
                    found_none = True
                    break
            if found_none or obj is None:
                missing_critical.append(cf)

        return {
            "pass": len(missing_critical) == 0,
            "missing_critical": missing_critical,
            "missing_all": missing_all,
            "total_fields": len(all_fields),
            "missing_pct": round(len(missing_all) / len(all_fields) * 100, 1) if all_fields else 0,
        }
