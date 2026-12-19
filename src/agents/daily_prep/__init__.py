"""Daily Pre-Market Analysis Workflow.

Builds a LangGraph pipeline that ingests technical indicators, fundamental
valuations, and news sentiment for a portfolio of tickers, then produces
a concise narrative and trading verdict for each.

Usage:
    python -m src.agents.daily_prep.cli --tickers AAPL MSFT GOOGL
"""

from .workflow import build_workflow

__all__ = ["build_workflow"]
