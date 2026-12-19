"""Agent orchestration — LangGraph-based workflows.

Each agent is a LangGraph state machine with typed state and
named nodes. Entry points are ``run_<agent>()`` convenience functions.

Usage:
    from src.agents.research_agent import run_research_agent

    result = run_research_agent("AAPL")
    print(result["news_summary"])
"""
