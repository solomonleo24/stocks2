"""Tests for the fundamental analysis LangGraph workflow.

Tests cover:
- State dataclass construction and to_dict serialization
- PeerMultipleComparison (empty, populated, to_dict)
- FundamentalAnalysisResult (construction, to_dict)
- Node-level mock tests (fetch_stock_price, identify_peers, etc.)
- Graph construction verification
- Report saving (markdown + JSON)
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.fundamentals.dataclass import (
    CashFlowQuality,
    Efficiency,
    FinancialRaw,
    Fundamental,
    Profitability,
    Solvency,
    StrategySummary,
)
from src.fundamentals.valuation import ValuationMultiples, ValuationSummary

from src.agents.analysis_state import (
    FundamentalAnalysisResult,
    FundamentalAnalysisState,
    PeerMultipleComparison,
)
from src.agents.analysis_graph import _build_graph, save_analysis_report
from src.agents.analysis_nodes import (
    compare_peer_multiples,
    extract_peer_fundamentals,
    extract_target_fundamentals,
    fetch_stock_price,
    identify_peers,
    run_research_agent_node,
    run_valuation,
    synthesize_recommendation,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def make_basic_fundamental(ticker: str = "TEST") -> Fundamental:
    """Create a minimal Fundamental for testing."""
    raw = FinancialRaw(
        revenue=100_000_000_000,
        cost_of_revenue=60_000_000_000,
        gross_profit=40_000_000_000,
        operating_income=25_000_000_000,
        net_income=20_000_000_000,
        eps_diluted=5.0,
        weighted_average_shares_basic=4_000_000_000,
        total_assets=200_000_000_000,
        current_assets=50_000_000_000,
        cash_and_cash_equivalents=30_000_000_000,
        total_liabilities=100_000_000_000,
        current_liabilities=30_000_000_000,
        total_debt=40_000_000_000,
        long_term_debt=35_000_000_000,
        short_term_debt=5_000_000_000,
        stockholders_equity=100_000_000_000,
        operating_cash_flow=25_000_000_000,
        capital_expenditures=8_000_000_000,
        free_cash_flow=17_000_000_000,
        dividends_paid=4_000_000_000,
    )
    return Fundamental(
        ticker=ticker,
        company_name=f"{ticker} Corp",
        cik="0001234567",
        fiscal_year_end="2024-12-31",
        filing_date="2025-02-01",
        period_end_date="2024-12-31",
        financials=raw,
        profitability=Profitability.from_raw(raw),
        solvency=Solvency.from_raw(raw),
        efficiency=Efficiency.from_raw(raw),
        cash_flow_quality=CashFlowQuality.from_raw(raw),
        strategy=StrategySummary(
            risk_factors_summary="Top risk: competition.\nTop risk: regulation.\n",
            key_risks="High competition and regulatory scrutiny.",
            mda_summary="Revenue grew 10%.\nMargins expanded.\n",
            capex_outlook="Capex expected to increase 5%.",
            competitive_position="Market leader with strong moat.",
        ),
    )


def make_mock_state(
    ticker: str = "TEST",
    price: float = 50.0,
    sector: str = "Technology",
    industry: str = "Software",
    target_market_cap: float | None = None,
    peer_list: list[str] | None = None,
    target_fundamental: Fundamental | None = None,
    target_multiples: ValuationMultiples | None = None,
    peer_fundamentals: dict[str, Fundamental] | None = None,
    news_summary: str = "",
    peer_comparison=None,
    valuation_summary=None,
    result=None,
    base_url: str = "http://localhost:8080/v1",
    model_name: str = "test-model",
) -> FundamentalAnalysisState:
    """Create a FundamentalAnalysisState with sensible defaults."""
    return FundamentalAnalysisState(
        ticker=ticker,
        stock_price=price,
        beta=1.0,
        sector=sector,
        industry=industry,
        target_market_cap=target_market_cap or price * 4_000_000_000,
        peer_list=peer_list or [],
        target_fundamental=target_fundamental,
        target_multiples=target_multiples,
        peer_fundamentals=peer_fundamentals or {},
        news_summary=news_summary,
        peer_comparison=peer_comparison,
        valuation_summary=valuation_summary,
        result=result,
        base_url=base_url,
        model_name=model_name,
    )


# ---------------------------------------------------------------------------
# Tests: PeerMultipleComparison
# ---------------------------------------------------------------------------

class TestPeerMultipleComparison:
    """Tests for the PeerMultipleComparison dataclass."""

    def test_empty(self):
        """Empty PeerMultipleComparison has zero peers and a default message."""
        pc = PeerMultipleComparison.empty()
        assert pc.peer_count == 0
        assert pc.metric_medians == {}
        assert pc.conclusion == "No peers available for comparison."

    def test_to_dict(self):
        """to_dict serializes all fields with rounded values."""
        pc = PeerMultipleComparison(
            peer_count=5,
            metric_medians={"pe_ratio": 25.0, "ev_ebitda": 15.0, "pfcf": 30.0},
            target_values={"pe_ratio": 20.0, "ev_ebitda": 12.0, "pfcf": 25.0},
            target_ranks={"pe_ratio": 2, "ev_ebitda": 2, "pfcf": 2},
            target_vs_median={"pe_ratio": -20.0, "ev_ebitda": -20.0, "pfcf": -16.7},
            conclusion="Target trades at a discount.",
        )
        d = pc.to_dict()
        assert d["peer_count"] == 5
        assert d["metric_medians"]["pe_ratio"] == 25.0
        assert d["target_values"]["pe_ratio"] == 20.0
        assert d["target_ranks"]["pe_ratio"] == 2
        assert d["target_vs_median"]["pe_ratio"] == -20.0
        assert d["conclusion"] == "Target trades at a discount."


# ---------------------------------------------------------------------------
# Tests: FundamentalAnalysisResult
# ---------------------------------------------------------------------------

class TestFundamentalAnalysisResult:
    """Tests for the FundamentalAnalysisResult dataclass."""

    def test_to_dict(self):
        """to_dict serializes all fields with rounded values."""
        peer = PeerMultipleComparison.empty()
        result = FundamentalAnalysisResult(
            ticker="TEST",
            company_name="Test Corp",
            action="Buy",
            confidence=0.85,
            target_fair_value=65.0,
            upside_pct=0.30,
            valuation_summary={"base": {"fair_value_per_share": 65.0, "upside_pct": 30.0}},
            peer_comparison=peer,
            key_metrics={"revenue": 100.0, "net_margin": 20.0},
            reasoning={"bull_case": "Growth", "bear_case": "Risk", "catalysts": "New product",
                       "risks": "Competition", "valuation_summary": "Fairly valued",
                       "peer_position": "At median", "news_sentiment": "Neutral"},
        )
        d = result.to_dict()
        assert d["ticker"] == "TEST"
        assert d["action"] == "Buy"
        assert d["confidence"] == 0.85
        assert d["target_fair_value"] == 65.0
        assert d["upside_pct"] == 30.0
        assert d["peer_comparison"]["peer_count"] == 0
        assert d["reasoning"]["bull_case"] == "Growth"


# ---------------------------------------------------------------------------
# Tests: fetch_stock_price node
# ---------------------------------------------------------------------------

class TestFetchStockPrice:
    """Tests for the fetch_stock_price node."""

    def test_success(self):
        """Returns price, beta, sector, industry from yfinance info."""
        mock_info = {
            "currentPrice": 150.0,
            "beta": 1.2,
            "sector": "Technology",
            "industry": "Software",
        }
        with patch("src.agents.analysis_nodes.yf.Ticker") as MockTicker:
            mock_ticker = MagicMock()
            mock_ticker.info = mock_info
            MockTicker.return_value = mock_ticker

            state = FundamentalAnalysisState(
                ticker="AAPL",
                stock_price=0.0, beta=0.0, sector="", industry="",
                target_market_cap=0.0, peer_list=[],
                target_fundamental=None, target_multiples=None,
                peer_fundamentals={}, news_summary="",
                peer_comparison=None, valuation_summary=None,
                result=None, base_url="", model_name="",
            )
            result = fetch_stock_price(state)

        assert result["stock_price"] == 150.0
        assert result["beta"] == 1.2
        assert result["sector"] == "Technology"
        assert result["industry"] == "Software"

    def test_failure_returns_defaults(self):
        """Returns default values when yfinance fails."""
        with patch("src.agents.analysis_nodes.yf.Ticker") as MockTicker:
            MockTicker.side_effect = Exception("network error")
            state = FundamentalAnalysisState(
                ticker="FAIL",
                stock_price=0.0, beta=0.0, sector="", industry="",
                target_market_cap=0.0, peer_list=[],
                target_fundamental=None, target_multiples=None,
                peer_fundamentals={}, news_summary="",
                peer_comparison=None, valuation_summary=None,
                result=None, base_url="", model_name="",
            )
            result = fetch_stock_price(state)

        assert result["stock_price"] == 0.0
        assert result["beta"] == 1.0
        assert result["sector"] == ""
        assert result["industry"] == ""


# ---------------------------------------------------------------------------
# Tests: identify_peers node
# ---------------------------------------------------------------------------

class TestIdentifyPeers:
    """Tests for the identify_peers node."""

    def test_no_peers_found(self):
        """Returns empty peer list when web search yields nothing."""
        state = make_mock_state(
            ticker="TEST",
            price=100.0,
            sector="Technology",
            industry="Software",
            peer_list=[],
        )
        with patch("src.agents.analysis_nodes.yf.Ticker") as MockTicker:
            # Target stock
            mock_target = MagicMock()
            mock_target.info = {"sharesOutstanding": 1_000_000_000}
            # Candidate stocks (all fail market cap filter)
            def side_effect(ticker):
                if ticker == "TEST":
                    return mock_target
                m = MagicMock()
                m.info = {"marketCap": 10_000_000_000_000, "longName": "Too Big Corp"}
                return m
            MockTicker.side_effect = side_effect

            with patch("src.web_search.tool_web_search", return_value=""):
                result = identify_peers(state)

        assert result["target_market_cap"] == 100_000_000_000
        assert result["peer_list"] == []


# ---------------------------------------------------------------------------
# Tests: extract_target_fundamentals node
# ---------------------------------------------------------------------------

class TestExtractTargetFundamentals:
    """Tests for the extract_target_fundamentals node."""

    def test_success(self):
        """Returns Fundamental + ValuationMultiples."""
        fund = make_basic_fundamental("TEST")
        state = make_mock_state(ticker="TEST", price=50.0, target_fundamental=fund)

        with patch(
            "src.fundamentals.extraction.FundamentalExtractor.from_company",
            return_value=fund,
        ):
            result = extract_target_fundamentals(state)

        assert result["target_fundamental"] is not None
        assert result["target_fundamental"].ticker == "TEST"
        assert result["target_multiples"] is not None
        assert result["target_multiples"].pe_ratio is not None


# ---------------------------------------------------------------------------
# Tests: extract_peer_fundamentals node
# ---------------------------------------------------------------------------

class TestExtractPeerFundamentals:
    """Tests for the extract_peer_fundamentals node."""

    def test_success(self):
        """Extracts fundamentals for each peer in peer_list."""
        fund_a = make_basic_fundamental("PEERA")
        fund_b = make_basic_fundamental("PEERB")

        state = make_mock_state(
            ticker="TARGET",
            peer_list=["PEERA", "PEERB"],
            target_fundamental=None,
        )

        def extract_side_effect(ticker):
            if ticker == "PEERA":
                return fund_a
            elif ticker == "PEERB":
                return fund_b
            raise ValueError(f"Unknown ticker: {ticker}")

        with patch(
            "src.agents.analysis_nodes.FundamentalExtractor.from_company",
            side_effect=extract_side_effect,
        ):
            result = extract_peer_fundamentals(state)

        assert "PEERA" in result["peer_fundamentals"]
        assert "PEERB" in result["peer_fundamentals"]
        assert len(result["peer_fundamentals"]) == 2

    def test_partial_failure(self):
        """Continues when one peer fails."""
        fund_a = make_basic_fundamental("PEERA")
        state = make_mock_state(
            ticker="TARGET",
            peer_list=["PEERA", "FAIL"],
            target_fundamental=None,
        )

        def extract_side_effect(ticker):
            if ticker == "PEERA":
                return fund_a
            raise ValueError("Extraction failed")

        with patch(
            "src.agents.analysis_nodes.FundamentalExtractor.from_company",
            side_effect=extract_side_effect,
        ):
            result = extract_peer_fundamentals(state)

        assert "PEERA" in result["peer_fundamentals"]
        assert "FAIL" not in result["peer_fundamentals"]
        assert len(result["peer_fundamentals"]) == 1


# ---------------------------------------------------------------------------
# Tests: run_research_agent_node
# ---------------------------------------------------------------------------

class TestRunResearchAgentNode:
    """Tests for the run_research_agent_node."""

    def test_success(self):
        """Returns news_summary from run_research_agent."""
        state = make_mock_state(ticker="TEST")

        with patch(
            "src.agents.research_agent.run_research_agent",
            return_value={"news_summary": "AAPL beat earnings."},
        ):
            result = run_research_agent_node(state)

        assert result["news_summary"] == "AAPL beat earnings."

    def test_failure_returns_empty(self):
        """Returns empty string when research agent fails."""
        state = make_mock_state(ticker="TEST")

        with patch(
            "src.agents.research_agent.run_research_agent",
            side_effect=Exception("LLM unavailable"),
        ):
            result = run_research_agent_node(state)

        assert result["news_summary"] == ""


# ---------------------------------------------------------------------------
# Tests: compare_peer_multiples node
# ---------------------------------------------------------------------------

class TestComparePeerMultiples:
    """Tests for the compare_peer_multiples node."""

    def test_no_peers(self):
        """Returns empty PeerMultipleComparison when no peers available."""
        state = make_mock_state(ticker="TEST")
        result = compare_peer_multiples(state)
        assert result["peer_comparison"].peer_count == 0

    def test_with_peers_no_llm(self):
        """Computes medians/ranks without LLM conclusion (mocked)."""
        fund = make_basic_fundamental("TARGET")
        peer_fund = make_basic_fundamental("PEER")

        state = make_mock_state(
            ticker="TARGET",
            price=50.0,
            target_fundamental=fund,
            target_multiples=None,
            peer_fundamentals={"PEER": peer_fund},
        )

        # Compute target multiples
        from src.fundamentals.valuation import ValuationMultiples
        target_mult = ValuationMultiples.from_fundamental(fund, 50.0)
        state["target_multiples"] = target_mult

        with patch(
            "src.agents.analysis_nodes.ChatOpenAI",
            return_value=MagicMock(invoke=MagicMock(return_value=MagicMock(content="Target is cheap."))),
        ):
            result = compare_peer_multiples(state)

        pc = result["peer_comparison"]
        assert pc.peer_count == 1
        assert "pe_ratio" in pc.metric_medians
        assert "pe_ratio" in pc.target_ranks
        assert pc.conclusion == "Target is cheap."


# ---------------------------------------------------------------------------
# Tests: run_valuation node
# ---------------------------------------------------------------------------

class TestRunValuation:
    """Tests for the run_valuation node."""

    def test_success(self):
        """Returns ValuationSummary when fundamentals are present."""
        fund = make_basic_fundamental("TEST")
        state = make_mock_state(ticker="TEST", price=50.0, target_fundamental=fund)

        result = run_valuation(state)
        assert result["valuation_summary"] is not None
        assert result["valuation_summary"].ticker == "TEST"
        assert "base" in result["valuation_summary"].scenarios

    def test_no_fundamental(self):
        """Returns None valuation_summary when no fundamental."""
        state = make_mock_state(ticker="TEST", target_fundamental=None)
        result = run_valuation(state)
        assert result["valuation_summary"] is None


# ---------------------------------------------------------------------------
# Tests: synthesize_recommendation node
# ---------------------------------------------------------------------------

class TestSynthesizeRecommendation:
    """Tests for the synthesize_recommendation node."""

    def test_no_fundamental(self):
        """Returns default Hold recommendation when no fundamental."""
        state = make_mock_state(ticker="TEST", target_fundamental=None)
        result = synthesize_recommendation(state)
        assert result["result"].action == "Hold"
        assert result["result"].confidence == 0.0

    def test_success(self):
        """Returns structured result with LLM-synthesized recommendation."""
        fund = make_basic_fundamental("TEST")
        state = make_mock_state(
            ticker="TEST",
            price=50.0,
            target_fundamental=fund,
        )

        # Run valuation first
        val_result = run_valuation(state)
        state["valuation_summary"] = val_result["valuation_summary"]

        # Add peer comparison
        peer = PeerMultipleComparison(
            peer_count=0,
            metric_medians={},
            target_values={},
            target_ranks={},
            target_vs_median={},
            conclusion="No peers.",
        )
        state["peer_comparison"] = peer

        mock_json = {
            "action": "Buy",
            "confidence": 0.8,
            "target_fair_value": 65.0,
            "upside_pct": 0.30,
            "reasoning": {
                "bull_case": "Strong growth.",
                "bear_case": "High valuation.",
                "catalysts": "New product launch.",
                "risks": "Competition.",
                "valuation_summary": "Fairly valued.",
                "peer_position": "At median.",
                "news_sentiment": "Positive.",
            },
        }

        with patch(
            "src.agents.analysis_nodes.ChatOpenAI",
            return_value=MagicMock(
                invoke=MagicMock(
                    return_value=MagicMock(content=json.dumps(mock_json))
                )
            ),
        ):
            result = synthesize_recommendation(state)

        assert result["result"].action == "Buy"
        assert result["result"].confidence == 0.8
        assert result["result"].target_fair_value == 65.0
        assert result["result"].reasoning["bull_case"] == "Strong growth."


# ---------------------------------------------------------------------------
# Tests: Graph construction
# ---------------------------------------------------------------------------

class TestGraphConstruction:
    """Tests for the LangGraph workflow construction."""

    def test_graph_built(self):
        """Graph compiles without errors."""
        graph = _build_graph()
        assert graph is not None

    def test_node_count(self):
        """Graph contains all 8 expected nodes."""
        graph = _build_graph()
        # The compiled graph stores nodes in _nodes dict
        assert len(graph.nodes) == 8


# ---------------------------------------------------------------------------
# Tests: save_analysis_report
# ---------------------------------------------------------------------------

class TestSaveAnalysisReport:
    """Tests for saving analysis reports to disk."""

    def test_saves_markdown_and_json(self, tmp_path: Path):
        """Produces both .md and .json files."""
        peer = PeerMultipleComparison.empty()
        result = FundamentalAnalysisResult(
            ticker="TEST",
            company_name="Test Corp",
            action="Hold",
            confidence=0.5,
            target_fair_value=50.0,
            upside_pct=0.0,
            valuation_summary={"base": {"fair_value_per_share": 50.0, "upside_pct": 0.0}},
            peer_comparison=peer,
            key_metrics={"revenue": 100.0, "net_margin": 20.0, "beta": 1.0},
            reasoning={"bull_case": "Bull", "bear_case": "Bear", "catalysts": "Cat",
                       "risks": "Risks", "valuation_summary": "Val",
                       "peer_position": "Peer", "news_sentiment": "News"},
        )

        md_path, json_path = save_analysis_report(result, output_dir=tmp_path)

        assert md_path.exists()
        assert json_path.exists()

        # Markdown should contain key sections
        md_content = md_path.read_text()
        assert "Fundamental Analysis" in md_content
        assert "Key Metrics" in md_content
        assert "Valuation Scenarios" in md_content
        assert "Peer Comparison" in md_content
        assert "Analysis" in md_content

        # JSON should be valid and contain key fields
        json_content = json.loads(json_path.read_text())
        assert json_content["ticker"] == "TEST"
        assert json_content["action"] == "Hold"
        assert json_content["confidence"] == 0.5
