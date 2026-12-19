"""LangGraph StateGraph builder for the Daily Pre-Market Workflow.

Builds a compiled graph with 6 nodes:
  2a: TechnicalNode (Python)
  2b: FundamentalNode (Python + EDGAR)
  3:  SentimentNode (LLM + web search)
  4a: SynthesisNode (LLM — narrative)
  4b: VerdictNode (LLM — decision)
  5:  OutputNode (Python — report)

Flow:
  START → 2a → 2b → 3 → 4a → 4b → 5 → END  (sequential)

All nodes execute sequentially to avoid concurrent LLM calls with
llama-cpp-python (which is not thread-safe for a single model instance).
"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from .nodes import fundamental_node, output_node, sentiment_node, synthesis_node, technical_node, verdict_node
from .state import DailyState


def build_workflow() -> "CompiledStateGraph":
    """Build and compile the daily prep workflow graph.

    Returns a compiled LangGraph graph ready to invoke with a
    DailyState dict.

    Returns:
        Compiled StateGraph.
    """
    graph = StateGraph(DailyState)

    # Add nodes
    graph.add_node("technical", technical_node)      # 2a
    graph.add_node("fundamental", fundamental_node)  # 2b
    graph.add_node("sentiment", sentiment_node)      # 3
    graph.add_node("synthesize", synthesis_node)     # 4a
    graph.add_node("verdict", verdict_node)          # 4b
    graph.add_node("output", output_node)            # 5

    # Sequential chain: each node waits for the previous one
    graph.add_edge(START, "technical")
    graph.add_edge("technical", "fundamental")
    graph.add_edge("fundamental", "sentiment")
    graph.add_edge("sentiment", "synthesize")
    graph.add_edge("synthesize", "verdict")
    graph.add_edge("verdict", "output")
    graph.add_edge("output", END)

    return graph.compile()
