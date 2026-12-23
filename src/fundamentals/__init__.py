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
from .runway import CashRunway
from .extraction import FundamentalExtractor

try:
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
        "CashRunway",
        "FundamentalExtractor",
        "StrategyExtractor",
    ]
except ImportError:
    __all__ = [
        "Fundamental",
        "FinancialRaw",
        "Profitability",
        "Solvency",
        "Efficiency",
        "CashFlowQuality",
        "StrategySummary",
        "ValuationMultiples",
        "CashRunway",
        "FundamentalExtractor",
    ]
