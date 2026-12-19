# Fundamental Analysis Library - Implementation Plan

## Overview

Build `src/fundamentals/` — a library for extracting, calculating, and analyzing fundamental data from SEC 10-K filings using edgartools, with NLP-powered strategy extraction via Groq.

## Architecture

```
src/fundamentals/
├── __init__.py              # Public API exports
├── dataclass.py             # Fundamental, FinancialRaw, metric classes
├── calculations.py          # Pure calculation functions (testable)
├── extraction.py            # Edgartools → Fundamental conversion
├── valuation.py             # ValuationMultiples dataclass
└── nlp/
    ├── __init__.py
    ├── extractor.py         # Groq LLM calls for 10-K text analysis
    └── prompts.py           # Prompt templates for strategy extraction
```

## Files

### 1. `src/fundamentals/dataclass.py`

Core data classes using Python standard `dataclass`.

```python
from dataclasses import dataclass
from typing import Optional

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
    free_cash_flow: Optional[float] = None
    investing_cash_flow: Optional[float] = None
    financing_cash_flow: Optional[float] = None
    dividends_paid: Optional[float] = None
    stock_repurchased: Optional[float] = None
    
    # === HELPER ===
    fiscal_period: Optional[str] = None
    filing_date: Optional[str] = None
    
    @classmethod
    def from_financials(cls, financials) -> "FinancialRaw":
        """Extract raw financials from edgartools Financials object."""
        # Use standardized accessor methods
        # See: https://edgartools.readthedocs.io/en/latest/guides/financial-data/
        ...
    
    @classmethod
    def from_xbrl_facts(cls, xbrl) -> "FinancialRaw":
        """Extract from low-level XBRL facts for granular data."""
        # Query individual concepts via xbrl.facts.query()
        ...
```

```python
@dataclass
class Profitability:
    gross_margin: Optional[float] = None        # Gross Profit / Revenue
    operating_margin: Optional[float] = None    # Operating Income / Revenue
    net_margin: Optional[float] = None          # Net Income / Revenue
    roa: Optional[float] = None                 # Net Income / Total Assets
    roe: Optional[float] = None                 # Net Income / Stockholders' Equity
    roic: Optional[float] = None                # NOPAT / Invested Capital
    
    @classmethod
    def from_raw(cls, raw: FinancialRaw) -> "Profitability":
        ...
```

```python
@dataclass
class Solvency:
    current_ratio: Optional[float] = None       # Current Assets / Current Liabilities
    quick_ratio: Optional[float] = None         # (CA - Inventory) / CL
    debt_to_equity: Optional[float] = None      # Total Debt / Equity
    debt_to_assets: Optional[float] = None      # Total Debt / Total Assets
    
    @classmethod
    def from_raw(cls, raw: FinancialRaw) -> "Solvency":
        ...
```

```python
@dataclass
class Efficiency:
    asset_turnover: Optional[float] = None      # Revenue / Total Assets
    inventory_turnover: Optional[float] = None  # COGS / Inventory
    receivables_turnover: Optional[float] = None  # Revenue / AR
    dso: Optional[float] = None                 # Days Sales Outstanding
    dio: Optional[float] = None                 # Days Inventory Outstanding
    dpo: Optional[float] = None                 # Days Payable Outstanding
    cash_conversion_cycle: Optional[float] = None  # DSO + DIO - DPO
    
    @classmethod
    def from_raw(cls, raw: FinancialRaw) -> "Efficiency":
        ...
```

```python
@dataclass
class CashFlowQuality:
    fcf_margin: Optional[float] = None          # FCF / Revenue
    fcf_conversion: Optional[float] = None      # FCF / Net Income
    capex_pct_revenue: Optional[float] = None   # CapEx / Revenue
    
    @classmethod
    def from_raw(cls, raw: FinancialRaw) -> "CashFlowQuality":
        ...
```

```python
@dataclass
class StrategySummary:
    """NLP-extracted strategy insights from 10-K text sections."""
    business_highlights: str
    key_risks: str
    capex_outlook: str
    capital_allocation: str
    segment_highlights: str
```

```python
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
    
    # === NLP STRATEGY SUMMARY ===
    strategy: Optional[StrategySummary] = None
```

### 2. `src/fundamentals/calculations.py`

Pure functions for each calculation. Each handles None inputs gracefully.

```python
from typing import Optional
from .dataclass import FinancialRaw

def calc_gross_margin(raw: FinancialRaw) -> Optional[float]:
    """Gross Margin = Gross Profit / Revenue"""
    if raw.gross_profit is None or raw.revenue is None or raw.revenue == 0:
        return None
    return raw.gross_profit / raw.revenue

def calc_operating_margin(raw: FinancialRaw) -> Optional[float]:
    """Operating Margin = Operating Income / Revenue"""
    ...

def calc_net_margin(raw: FinancialRaw) -> Optional[float]:
    """Net Margin = Net Income / Revenue"""
    ...

def calc_roa(raw: FinancialRaw) -> Optional[float]:
    """Return on Assets = Net Income / Total Assets"""
    ...

def calc_roe(raw: FinancialRaw) -> Optional[float]:
    """Return on Equity = Net Income / Stockholders' Equity"""
    ...

def calc_roic(raw: FinancialRaw) -> Optional[float]:
    """ROIC = NOPAT / Invested Capital
    NOPAT = Operating Income * (1 - Effective Tax Rate)
    Invested Capital = Total Equity + Total Debt - Cash
    """
    ...

def calc_current_ratio(raw: FinancialRaw) -> Optional[float]:
    """Current Ratio = Current Assets / Current Liabilities"""
    ...

def calc_quick_ratio(raw: FinancialRaw) -> Optional[float]:
    """Quick Ratio = (Current Assets - Inventory) / Current Liabilities"""
    ...

def calc_debt_to_equity(raw: FinancialRaw) -> Optional[float]:
    """Debt-to-Equity = Total Debt / Stockholders' Equity"""
    ...

def calc_debt_to_assets(raw: FinancialRaw) -> Optional[float]:
    """Debt-to-Assets = Total Debt / Total Assets"""
    ...

def calc_asset_turnover(raw: FinancialRaw) -> Optional[float]:
    """Asset Turnover = Revenue / Total Assets"""
    ...

def calc_inventory_turnover(raw: FinancialRaw) -> Optional[float]:
    """Inventory Turnover = Cost of Revenue / Inventory"""
    ...

def calc_receivables_turnover(raw: FinancialRaw) -> Optional[float]:
    """Receivables Turnover = Revenue / Accounts Receivable"""
    ...

def calc_dso(raw: FinancialRaw) -> Optional[float]:
    """Days Sales Outstanding = 365 / Receivables Turnover"""
    ...

def calc_dio(raw: FinancialRaw) -> Optional[float]:
    """Days Inventory Outstanding = 365 / Inventory Turnover"""
    ...

def calc_dpo(raw: FinancialRaw) -> Optional[float]:
    """Days Payable Outstanding = 365 / (COGS / Accounts Payable)"""
    ...

def calc_cash_conversion_cycle(raw: FinancialRaw) -> Optional[float]:
    """CCC = DSO + DIO - DPO"""
    ...

def calc_fcf_margin(raw: FinancialRaw) -> Optional[float]:
    """FCF Margin = Free Cash Flow / Revenue"""
    ...

def calc_fcf_conversion(raw: FinancialRaw) -> Optional[float]:
    """FCF Conversion = FCF / Net Income"""
    ...

def calc_capex_pct_revenue(raw: FinancialRaw) -> Optional[float]:
    """CapEx as % of Revenue = CapEx / Revenue"""
    ...
```

### 3. `src/fundamentals/extraction.py`

Convert edgartools data to Fundamental dataclass.

```python
from typing import Optional
from edgar import Company, MultiFinancials
from .dataclass import (
    Fundamental, FinancialRaw, Profitability, Solvency,
    Efficiency, CashFlowQuality, StrategySummary
)
from . import calculations as calc
from .nlp.extractor import StrategyExtractor


class FundamentalExtractor:
    """Extract and calculate all fundamentals from a 10-K filing."""
    
    @classmethod
    def from_company(cls, ticker: str) -> Fundamental:
        """Fetch latest 10-K from edgartools, extract + calculate everything."""
        company = Company(ticker)
        financials = company.get_financials()
        if financials is None:
            raise ValueError(f"No financial data found for {ticker}")
        
        raw = FinancialRaw.from_financials(financials)
        
        fundamental = Fundamental(
            ticker=ticker,
            company_name=company.name,
            cik=str(company.cik),
            fiscal_year_end=company.fiscal_year_end,
            filing_date=financials.period_views[0]['name'] if hasattr(financials, 'period_views') else "",
            period_end_date=financials.reporting_periods[0]['date'] if hasattr(financials, 'reporting_periods') else "",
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
                fundamental.strategy = StrategyExtractor.from_tenk(tenk)
        except Exception as e:
            # Strategy is optional, log but don't fail
            print(f"Strategy extraction failed for {ticker}: {e}")
        
        return fundamental
    
    @classmethod
    def from_financials(cls, ticker: str, financials, company=None) -> Fundamental:
        """Build from already-fetched Financials object."""
        # Same logic but skip company fetch
        ...
```

### 4. `src/fundamentals/valuation.py`

Market valuation multiples based on Fundamental + stock price.

```python
from dataclasses import dataclass
from typing import Optional
from .dataclass import Fundamental


@dataclass
class ValuationMultiples:
    """Market valuation multiples based on Fundamental + stock price."""
    
    stock_price: float
    shares_outstanding: float
    market_cap: float
    enterprise_value: float
    
    # Multiples
    pe_ratio: Optional[float] = None
    pb_ratio: Optional[float] = None
    ev_ebitda: Optional[float] = None
    ev_revenue: Optional[float] = None
    pfcf: Optional[float] = None
    fcf_yield: Optional[float] = None
    dividend_yield: Optional[float] = None
    payout_ratio: Optional[float] = None
    
    @classmethod
    def from_fundamental(cls, fundamental: Fundamental, stock_price: float) -> "ValuationMultiples":
        """Calculate all valuation multiples from Fundamental + stock price."""
        raw = fundamental.financials
        shares = raw.weighted_average_shares_basic or raw.weighted_average_shares_diluted
        if not shares or shares == 0:
            raise ValueError("Cannot calculate valuation without shares outstanding")
        
        market_cap = stock_price * shares
        ev = market_cap + (raw.total_debt or 0) - (raw.cash_and_cash_equivalents or 0)
        
        # Calculate each multiple
        pe = None
        if raw.eps_diluted and raw.eps_diluted != 0:
            pe = stock_price / raw.eps_diluted
        
        book_value_per_share = raw.stockholders_equity / shares if raw.stockholders_equity else None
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
        if raw.dividends_paid and shares:
            annual_dividend_per_share = raw.dividends_paid / shares
            dividend_yield = annual_dividend_per_share / stock_price
        
        payout_ratio = None
        if raw.net_income and raw.dividends_paid is not None and raw.net_income != 0:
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
```

### 5. `src/fundamentals/nlp/prompts.py`

Prompt templates for Groq LLM calls.

```python
# Prompt to extract business highlights from 10-K Item 1 (Business Description)
PROMPT_BUSINESS_HIGHLIGHTS = """
You are a financial analyst analyzing a company's 10-K filing. Extract the key business highlights from the business description section.

Company: {ticker}
Filing Period: {period_end_date}

Business Description:
{business_text}

Provide a concise summary covering:
1. What the company does and its primary revenue drivers
2. Key competitive advantages or moats
3. Market position and industry dynamics
4. Major products/services and their relative contribution

Format as JSON:
{
  "highlights": "detailed summary"
}
"""

# Prompt to extract key risks from risk factors
PROMPT_KEY_RISKS = """
You are a financial analyst analyzing a company's 10-K filing. Extract and categorize the key risks from the risk factors section.

Company: {ticker}
Filing Period: {period_end_date}

Risk Factors:
{risk_text}

Identify the 5-8 most significant risks, categorized (e.g., Market, Operational, Financial, Regulatory, Competitive).

Format as JSON:
{
  "risks": [
    {"category": "Market", "risk": "description"},
    ...
  ]
}
"""

# Prompt to extract CapEx outlook from MD&A
PROMPT_CAPEX_OUTLOOK = """
You are a financial analyst analyzing a company's 10-K filing. Extract capital expenditure plans and outlook from the MD&A section.

Company: {ticker}
Filing Period: {period_end_date}

MD&A Section:
{mda_text}

Provide information on:
1. Current CapEx levels and trends
2. Guidance or plans for future capital expenditures
3. Major capital projects or initiatives
4. How CapEx supports the company's strategy

Format as JSON:
{
  "outlook": "detailed summary"
}
"""

# Prompt to extract capital allocation summary
PROMPT_CAPITAL_ALLOCATION = """
You are a financial analyst analyzing a company's 10-K filing. Extract capital allocation priorities and history.

Company: {ticker}
Filing Period: {period_end_date}

MD&A Section:
{mda_text}

Provide information on:
1. Dividend policy and history
2. Share buyback programs and activity
3. M&A strategy and recent activity
4. Overall capital allocation philosophy

Format as JSON:
{
  "summary": "detailed summary"
}
"""

# Prompt to extract segment highlights
PROMPT_SEGMENT_HIGHLIGHTS = """
You are a financial analyst analyzing a company's 10-K filing. Extract segment-level performance highlights.

Company: {ticker}
Filing Period: {period_end_date}

MD&A and Business Sections:
{combined_text}

Identify all business segments and provide:
1. Revenue contribution by segment
2. Growth trends by segment
3. Margin performance by segment (if available)
4. Emerging or declining segments

Format as JSON:
{
  "highlights": "detailed summary"
}
"""

# Master prompt for complete strategy extraction (all sections at once)
PROMPT_EXTRACT_STRATEGY = """
You are an expert financial analyst specializing in SEC 10-K filing analysis. Your task is to extract strategic insights from a company's annual report.

Company: {ticker}
Filing Period: {period_end_date}

== BUSINESS DESCRIPTION (Item 1) ==
{business_text}

== MANAGEMENT DISCUSSION & ANALYSIS (Item 7) ==
{mda_text}

== RISK FACTORS (Item 1A) ==
{risk_text}

Analyze the above sections and extract the following:

1. **Business Highlights**: What the company does, primary revenue drivers, competitive advantages, market position
2. **Key Risks**: Top 5-8 risks categorized by type (Market, Operational, Financial, Regulatory, Competitive)
3. **CapEx Outlook**: Current CapEx levels, future plans, major projects, strategic initiatives
4. **Capital Allocation**: Dividend policy, buyback activity, M&A strategy, overall philosophy
5. **Segment Highlights**: Performance by business segment, growth trends, margin differences

Return ONLY valid JSON (no markdown, no code blocks):
{
  "business_highlights": "string",
  "key_risks": [{"category": "string", "risk": "string"}],
  "capex_outlook": "string",
  "capital_allocation": "string",
  "segment_highlights": "string"
}

Be concise but thorough. Prioritize specific, data-driven insights over generic statements.
"""
```

### 6. `src/fundamentals/nlp/extractor.py`

Groq LLM integration for NLP-based strategy extraction.

```python
import os
import json
from typing import Optional
from groq import Groq
from edgar import TenK

from .prompts import PROMPT_EXTRACT_STRATEGY
from ..dataclass import StrategySummary


class StrategyExtractor:
    """Extract strategy insights from 10-K text using Groq LLM."""
    
    def __init__(self, api_key: Optional[str] = None, model: str = "llama-3.3-70b-versatile"):
        self.client = Groq(
            api_key=api_key or os.environ.get("GROQ_API_KEY"),
        )
        self.model = model
    
    @classmethod
    def from_tenk(cls, tenk: TenK, ticker: str = "", period_end_date: str = "") -> StrategySummary:
        """Extract strategy summary from a TenK object."""
        extractor = cls()
        
        # Extract text sections
        business_text = tenk.business_description.text if hasattr(tenk, 'business_description') and tenk.business_description else ""
        mda_text = tenk.management_discussion.text if hasattr(tenk, 'management_discussion') and tenk.management_discussion else ""
        risk_text = tenk.risk_factors.text if hasattr(tenk, 'risk_factors') and tenk.risk_factors else ""
        
        # Truncate to fit context window (keep it efficient)
        max_business = 8000
        max_mda = 12000
        max_risk = 10000
        
        prompt = PROMPT_EXTRACT_STRATEGY.format(
            ticker=ticker or "Unknown",
            period_end_date=period_end_date or "Unknown",
            business_text=business_text[:max_business] if business_text else "Not available",
            mda_text=mda_text[:max_mda] if mda_text else "Not available",
            risk_text=risk_text[:max_risk] if risk_text else "Not available",
        )
        
        response = extractor.client.chat.completions.create(
            model=extractor.model,
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
            temperature=0.3,
            max_tokens=4096,
        )
        
        content = response.choices[0].message.content
        data = json.loads(content)
        
        # Parse risks list into formatted string if present
        risks = data.get("key_risks", [])
        if isinstance(risks, list):
            risks_str = "\n".join([f"- [{r.get('category', 'Other')}] {r.get('risk', '')}" for r in risks[:8]])
        else:
            risks_str = risks if isinstance(risks, str) else str(risks)
        
        return StrategySummary(
            business_highlights=data.get("business_highlights", ""),
            key_risks=risks_str,
            capex_outlook=data.get("capex_outlook", ""),
            capital_allocation=data.get("capital_allocation", ""),
            segment_highlights=data.get("segment_highlights", ""),
        )
```

### 7. `src/fundamentals/__init__.py`

Public API exports.

```python
"""Fundamental analysis library for SEC 10-K filings."""

from .dataclass import (
    Fundamental,
    FinancialRaw,
    Profitability,
    Solvency,
    Efficiency,
    CashFlowQuality,
    StrategySummary,
)
from .valuation import ValuationMultiples
from .extraction import FundamentalExtractor
from .nlp.extractor import StrategyExtractor

__all__ = [
    "Fundamental",
    "FinancialRaw",
    "Profitability",
    "Solvency",
    "Efficiency",
    "CashFlowQuality",
    "StrategySummary",
    "ValuationMultiples",
    "FundamentalExtractor",
    "StrategyExtractor",
]
```

## Testing Structure

```
tests/
└── test_fundamentals/
    ├── __init__.py
    ├── conftest.py           # Shared fixtures (mock data, etc.)
    ├── test_dataclass.py     # Dataclass structure, None handling
    ├── test_calculations.py  # Unit tests for each calculation function
    ├── test_extraction.py    # Integration: fetch AAPL 10-K via edgartools
    ├── test_valuation.py     # Test valuation multiples with known price
    └── test_nlp_extraction.py  # Test strategy extraction (mocked Groq)
```

### `test_calculations.py` Examples

```python
import pytest
from src.fundamentals.dataclass import FinancialRaw
from src.fundamentals import calculations as calc


def test_gross_margin():
    raw = FinancialRaw(revenue=100, gross_profit=45)
    assert calc.calc_gross_margin(raw) == 0.45

def test_gross_margin_none_inputs():
    raw = FinancialRaw(revenue=None, gross_profit=45)
    assert calc.calc_gross_margin(raw) is None

def test_gross_margin_zero_revenue():
    raw = FinancialRaw(revenue=0, gross_profit=45)
    assert calc.calc_gross_margin(raw) is None

def test_roic():
    raw = FinancialRaw(
        operating_income=20,
        effective_tax_rate=0.21,
        stockholders_equity=100,
        total_debt=50,
        cash_and_cash_equivalents=10,
    )
    # NOPAT = 20 * (1 - 0.21) = 15.8
    # Invested Capital = 100 + 50 - 10 = 140
    # ROIC = 15.8 / 140 = 0.1129
    result = calc.calc_roic(raw)
    assert result is not None
    assert abs(result - 0.1129) < 0.001

def test_cash_conversion_cycle():
    raw = FinancialRaw(
        revenue=1000,
        cost_of_revenue=600,
        accounts_receivable=100,
        inventory=150,
        accounts_payable=80,
    )
    # Receivables Turnover = 1000 / 100 = 10
    # DSO = 365 / 10 = 36.5
    # Inventory Turnover = 600 / 150 = 4
    # DIO = 365 / 4 = 91.25
    # DPO = 365 / (600 / 80) = 48.67
    # CCC = 36.5 + 91.25 - 48.67 = 79.08
    result = calc.calc_cash_conversion_cycle(raw)
    assert result is not None
    assert abs(result - 79.08) < 0.5
```

### `test_extraction.py` - Real AAPL Test

```python
import pytest
from src.fundamentals.extraction import FundamentalExtractor


@pytest.fixture
def aapl_fundamental():
    """Fetch real AAPL 10-K data."""
    return FundamentalExtractor.from_company("AAPL")


def test_aapl_revenue(aapl_fundamental):
    assert aapl_fundamental.financials.revenue is not None
    # AAPL FY2024 revenue was ~$383B
    assert 350e9 < aapl_fundamental.financials.revenue < 400e9


def test_aapl_gross_margin(aapl_fundamental):
    # AAPL gross margin is typically ~44-46%
    assert 0.40 < aapl_fundamental.profitability.gross_margin < 0.50


def test_aapl_net_margin(aapl_fundamental):
    # AAPL net margin is typically ~24-26%
    assert 0.20 < aapl_fundamental.profitability.net_margin < 0.30


def test_aapl_current_ratio(aapl_fundamental):
    # AAPL current ratio typically ~0.9-1.0
    assert aapl_fundamental.solvency.current_ratio is not None
    assert 0.8 < aapl_fundamental.solvency.current_ratio < 1.2


def test_aapl_fcf(aapl_fundamental):
    assert aapl_fundamental.financials.free_cash_flow is not None
    # AAPL FCF is typically ~$100B+
    assert aapl_fundamental.financials.free_cash_flow > 80e9


def test_aapl_strategy_extracted(aapl_fundamental):
    assert aapl_fundamental.strategy is not None
    assert len(aapl_fundamental.strategy.business_highlights) > 0
    assert len(aapl_fundamental.strategy.key_risks) > 0
```

### `test_valuation.py`

```python
import pytest
from src.fundamentals.valuation import ValuationMultiples
from src.fundamentals.extraction import FundamentalExtractor


@pytest.fixture
def aapl_fundamental():
    return FundamentalExtractor.from_company("AAPL")


def test_aapl_market_cap(aapl_fundamental):
    multiples = ValuationMultiples.from_fundamental(aapl_fundamental, stock_price=195)
    # AAPL market cap should be ~$3T
    assert 2.5e12 < multiples.market_cap < 3.5e12


def test_aapl_pe_ratio(aapl_fundamental):
    multiples = ValuationMultiples.from_fundamental(aapl_fundamental, stock_price=195)
    # AAPL P/E is typically ~28-32
    assert 25 < multiples.pe_ratio < 35


def test_aapl_ev(aapl_fundamental):
    multiples = ValuationMultiples.from_fundamental(aapl_fundamental, stock_price=195)
    # EV should be close to market cap (AAPL has significant cash)
    assert multiples.enterprise_value < multiples.market_cap


def test_valuation_none_eps():
    """Test that None EPS doesn't cause division by zero."""
    from src.fundamentals.dataclass import FinancialRaw, Fundamental, Profitability, Solvency, Efficiency, CashFlowQuality
    raw = FinancialRaw(eps_diluted=None, revenue=100, stockholders_equity=50)
    fund = Fundamental(
        ticker="TEST", company_name="Test", cik="123",
        fiscal_year_end="1231", filing_date="2024-01-01", period_end_date="2024-09-30",
        financials=raw, profitability=Profitability(), solvency=Solvency(),
        efficiency=Efficiency(), cash_flow_quality=CashFlowQuality(),
    )
    multiples = ValuationMultiples.from_fundamental(fund, stock_price=100)
    assert multiples.pe_ratio is None
```

## Dependencies

Add to `pyproject.toml`:

```toml
[project]
dependencies = [
    "edgartools>=1.6.0",
    "groq>=0.9.0",
]
```

## Environment Variables

```bash
# Required for NLP extraction (optional if not using strategy extraction)
GROQ_API_KEY=gsk_...
```

## Implementation Order

1. **Dataclasses** (`dataclass.py`) — Foundation
2. **Calculations** (`calculations.py`) — Pure functions
3. **Extraction** (`extraction.py`) — Wire edgartools to dataclass
4. **NLP** (`nlp/prompts.py` + `nlp/extractor.py`) — Strategy extraction
5. **Valuation** (`valuation.py`) — Market multiples
6. **Tests** — All test files
7. **AGENTS.md** — Update directory structure

## Key Design Decisions

1. **Standard dataclass** (not Pydantic) per user preference
2. **All fields Optional** — XBRL data may be missing
3. **Pure calculation functions** — No side effects, easy to unit test
4. **Groq with `llama-3.3-70b-versatile`** — Best quality for text analysis, OpenAI-compatible API
5. **JSON response format** — Structured output from Groq
6. **Strategy is optional** — NLP extraction won't break if API fails
7. **Separate ValuationMultiples** — Market data is separate from fundamental data
8. **Factory pattern** — `FundamentalExtractor.from_company()` hides complexity

## Expected AAPL FY2024 Reference Values (for test validation)

| Metric | Expected Value |
|--------|---------------|
| Revenue | ~$383B |
| Gross Margin | ~44-46% |
| Net Margin | ~24-26% |
| Operating Margin | ~30-32% |
| ROE | ~150-170% |
| ROA | ~25-30% |
| Current Ratio | ~0.9-1.0 |
| Debt-to-Equity | ~1.5-2.0 |
| FCF | ~$100B+ |
| P/E (at $195) | ~28-32 |
| Market Cap | ~$3T |
