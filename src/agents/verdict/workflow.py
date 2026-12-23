"""LangGraph StateGraph builder for the Verdict Workflow.

Compressed pipeline — 5 sequential nodes, ONE LLM call per ticker:

  1: technical   — indicators + rule-derived signal (pure Python)
  2: fundamental — EDGAR multiples, DCF, earnings power (pure Python)
  3: news        — Finnhub headlines + capitol trades (pure Python)
  4: verdict     — single LLM call: INVEST / DISTRESSED / WATCH
  5: output      — markdown report + stdout table (pure Python)

Flow:
  START → technical → fundamental → news → verdict → output → END

Nodes run in pipeline order; within each node, tickers are processed in
parallel (up to 4 workers — llama-server on :8081 runs with --parallel 4,
so concurrent LLM calls occupy distinct server slots).

Orchestration lives in Pi (the coding agent): screen with
``python -m src.screening``, run this workflow, then apply the
signals strategies (``src/signals/``) to INVEST tickers.
"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from .nodes import (
    fundamental_node,
    news_node,
    output_node,
    technical_node,
    verdict_node,
)
from .state import VerdictState


def build_workflow():
    """Build and compile the verdict workflow graph.

    Returns:
        Compiled StateGraph ready to invoke with a VerdictState dict.
    """
    graph = StateGraph(VerdictState)

    graph.add_node("technical", technical_node)
    graph.add_node("fundamental", fundamental_node)
    graph.add_node("news", news_node)
    graph.add_node("verdict", verdict_node)
    graph.add_node("output", output_node)

    graph.add_edge(START, "technical")
    graph.add_edge("technical", "fundamental")
    graph.add_edge("fundamental", "news")
    graph.add_edge("news", "verdict")
    graph.add_edge("verdict", "output")
    graph.add_edge("output", END)

    return graph.compile()