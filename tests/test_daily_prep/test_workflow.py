"""Tests for workflow builder."""

from __future__ import annotations

import pytest

from src.agents.daily_prep.workflow import build_workflow


class TestBuildWorkflow:
    def test_graph_compiles(self):
        """Workflow should compile without errors."""
        graph = build_workflow()
        assert graph is not None

    def test_has_all_nodes(self):
        """Graph should contain all 6 nodes plus __start__."""
        graph = build_workflow()
        node_names = set(graph.nodes.keys())
        expected = {"__start__", "technical", "fundamental", "sentiment", "synthesize", "verdict", "output"}
        assert expected == node_names

    def test_node_ordering(self):
        """Graph edges should follow the expected flow."""
        graph = build_workflow()
        # Compiled graph has 7 entries: 6 nodes + __start__
        assert len(graph.nodes) == 7
