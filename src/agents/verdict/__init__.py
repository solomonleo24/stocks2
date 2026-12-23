"""Verdict Workflow — compressed single-agent analysis pipeline.

Builds a LangGraph pipeline that gathers technical indicators,
fundamental valuations, and recent news for a list of tickers, then
makes ONE LLM call per ticker producing an INVEST / DISTRESSED / WATCH
verdict with an analysis.

Usage:
    python -m src.agents.verdict --tickers AAPL MCD ADBE
"""

from .workflow import build_workflow

__all__ = ["build_workflow"]