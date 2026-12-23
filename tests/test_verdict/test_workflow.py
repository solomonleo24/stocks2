"""Tests for the verdict workflow builder."""

from __future__ import annotations

from src.agents.verdict.workflow import build_workflow


class TestBuildWorkflow:
    def test_graph_compiles(self):
        """Workflow should compile without errors."""
        graph = build_workflow()
        assert graph is not None

    def test_has_all_nodes(self):
        """Graph should contain all 5 nodes plus __start__."""
        graph = build_workflow()
        node_names = set(graph.nodes.keys())
        expected = {"__start__", "technical", "fundamental", "news", "verdict", "output"}
        assert expected == node_names

    def test_node_count(self):
        """Compressed graph should have exactly 6 entries (5 nodes + start)."""
        graph = build_workflow()
        assert len(graph.nodes) == 6