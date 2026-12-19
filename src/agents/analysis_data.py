"""Three small data objects for the fundamental analysis flow.

These are used to assemble the full prompt for the synthesis node.
The LLM outputs JSON which is parsed and validated directly.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data objects
# ---------------------------------------------------------------------------

@dataclass
class FundamentalData:
    """Company fundamentals extracted from 10-K + yfinance.

    Attributes:
        company_name: Display name.
        ticker: Ticker symbol.
        stock_price: Current/share price.
        beta: Stock beta.
        sector: GICS sector.
        industry: GICS industry.
        revenue: Annual revenue (dollars).
        gross_margin: Gross profit margin.
        operating_margin: Operating profit margin.
        net_margin: Net profit margin.
        roic: Return on invested capital.
        roe: Return on equity.
        roa: Return on assets.
        debt_to_equity: Debt-to-equity ratio.
        current_ratio: Current assets / current liabilities.
        fcf_margin: Free cash flow margin.
        fcf_conversion: FCF / net income ratio.
        risk_factors_summary: NLP-extracted risk factors from 10-K.
        key_risks: Key risk bullets.
        mda_summary: Management discussion & analysis outlook.
        capex_outlook: Capex / investment outlook.
        competitive_position: Competitive position summary.
        news_summary: Compiled news / market sentiment.
    """

    company_name: str = ""
    ticker: str = ""
    stock_price: float = 0.0
    beta: float = 1.0
    sector: str = ""
    industry: str = ""
    revenue: Optional[float] = None
    gross_margin: Optional[float] = None
    operating_margin: Optional[float] = None
    net_margin: Optional[float] = None
    roic: Optional[float] = None
    roe: Optional[float] = None
    roa: Optional[float] = None
    debt_to_equity: Optional[float] = None
    current_ratio: Optional[float] = None
    fcf_margin: Optional[float] = None
    fcf_conversion: Optional[float] = None
    risk_factors_summary: str = ""
    key_risks: str = ""
    mda_summary: str = ""
    capex_outlook: str = ""
    competitive_position: str = ""
    news_summary: str = ""


@dataclass
class ValuationData:
    """Valuation output from DCF + FCF multiples.

    Attributes:
        base_fair_value: Base-case 5-yr DCF fair value per share.
        bull_fair_value: Bull-case 5-yr DCF fair value per share.
        bear_fair_value: Bear-case 5-yr DCF fair value per share.
        wacc: Weighted average cost of capital (percent).
        pe_ratio: Trailing P/E ratio.
        pfcf: Price / free cash flow.
        ev_ebitda: Enterprise value / EBITDA.
    """

    base_fair_value: Optional[float] = None
    bull_fair_value: Optional[float] = None
    bear_fair_value: Optional[float] = None
    wacc: Optional[float] = None
    pe_ratio: Optional[float] = None
    pfcf: Optional[float] = None
    ev_ebitda: Optional[float] = None


@dataclass
class SynthesisData:
    """Final recommendation output produced by the LLM.

    Attributes:
        action: "Buy" | "Sell" | "Hold" | "Watch".
        confidence: 0.0-1.0.
        target_fair_value: Final target price.
        upside_pct: Percentage upside/downside.
        bull_case: 2-3 sentence bull thesis.
        bear_case: 2-3 sentence bear thesis.
        catalysts: 2-3 sentence catalysts.
        risks: 2-3 sentence key risks.
        valuation_summary: 2-3 sentence valuation assessment.
        peer_position: 2-3 sentence peer comparison.
        news_sentiment: 2-3 sentence news/sentiment summary.
    """

    action: str = "Hold"
    confidence: float = 0.5
    target_fair_value: Optional[float] = None
    upside_pct: float = 0.0
    bull_case: str = ""
    bear_case: str = ""
    catalysts: str = ""
    risks: str = ""
    valuation_summary: str = ""
    peer_position: str = ""
    news_sentiment: str = ""
