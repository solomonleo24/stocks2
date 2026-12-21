"""LangGraph StateGraph builder for the Trade Desk Workflow.

Builds a compiled graph with 7 sequential nodes:
  1. intake      — resolve tickers to point-in-time price windows
  2. strategy    — fit enabled sensors, emit SetupSnapshots
  3. fundamental — decline-cause classification (FLOW/DISTRESS/UNCLEAR)
  4. quant       — deterministic quantification (THE CORE)
  5. reason      — Server A (Qwen4-35B) analyst narrative
  6. verdict     — Server B (Qwen2.5-7B) structured JSON (+ deterministic gates)
  7. journal     — SQLite trade_decisions + brief + full analyst output

Flow:
  START → intake → strategy → fundamental → quant → reason → verdict → journal → END

All nodes execute sequentially — llama-server is not thread-safe for a
single model instance (same constraint as daily_prep).
"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from .nodes import (
    fundamental_node,
    intake_node,
    journal_node,
    quant_node,
    reason_node,
    strategy_node,
    verdict_node,
)
from .state import TradeDeskState


def build_workflow():
    """Build and compile the trade desk workflow graph.

    Returns:
        Compiled LangGraph ready to invoke with a TradeDeskState dict.
    """
    graph = StateGraph(TradeDeskState)

    graph.add_node("intake", intake_node)
    graph.add_node("strategy", strategy_node)
    graph.add_node("fundamental", fundamental_node)
    graph.add_node("quant", quant_node)
    graph.add_node("reason", reason_node)
    graph.add_node("verdict", verdict_node)
    graph.add_node("journal", journal_node)

    graph.add_edge(START, "intake")
    graph.add_edge("intake", "strategy")
    graph.add_edge("strategy", "fundamental")
    graph.add_edge("fundamental", "quant")
    graph.add_edge("quant", "reason")
    graph.add_edge("reason", "verdict")
    graph.add_edge("verdict", "journal")
    graph.add_edge("journal", END)

    return graph.compile()