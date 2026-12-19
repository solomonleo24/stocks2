"""Tests for LLM utilities and node functions."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

pytest.register_assert_rewrite("src.agents.daily_prep.nodes")

from src.agents.daily_prep.nodes import _llm_with_retry, _parse_llm_json, output_node
from src.agents.daily_prep.state import (
    DailyState,
    SynthesisResult,
    VerdictResult,
)


class TestParseLLMJSON:
    def test_pure_json(self):
        content = '{"action": "BUY", "confidence": 0.75}'
        result = _parse_llm_json(content)
        assert result == {"action": "BUY", "confidence": 0.75}

    def test_markdown_code_block(self):
        content = '```json\n{"action": "SELL"}\n```'
        result = _parse_llm_json(content)
        assert result == {"action": "SELL"}

    def test_markdown_code_block_no_json_tag(self):
        content = '```\n{"action": "HOLD"}\n```'
        result = _parse_llm_json(content)
        assert result == {"action": "HOLD"}

    def test_surrounding_text(self):
        content = 'Here is the output:\n```json\n{"action": "BUY"}\n```'
        result = _parse_llm_json(content)
        assert result == {"action": "BUY"}

    def test_bare_json_in_text(self):
        content = 'The action is {"action": "WATCH", "confidence": 0.3} for this ticker.'
        result = _parse_llm_json(content)
        assert result == {"action": "WATCH", "confidence": 0.3}

    def test_invalid_json(self):
        content = 'This is just text, no JSON here.'
        result = _parse_llm_json(content)
        assert result is None

    def test_empty_string(self):
        result = _parse_llm_json("")
        assert result is None

    def test_nested_json(self):
        content = '{"narrative": "AAPL is strong", "risks": ["China", "Valuation"]}'
        result = _parse_llm_json(content)
        assert result["narrative"] == "AAPL is strong"
        assert result["risks"] == ["China", "Valuation"]


class TestLLMWithRetry:
    @patch("src.agents.daily_prep.nodes.OpenAI")
    def test_success_on_first_try(self, mock_openai_cls):
        mock_response = MagicMock()
        mock_response.choices[0].message.content = '{"action": "BUY", "confidence": 0.75}'
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = mock_response
        mock_openai_cls.return_value = mock_client

        result = _llm_with_retry(
            "http://localhost:8080/v1",
            "model.gguf",
            "Test prompt",
            max_retries=0,
        )

        assert result == {"action": "BUY", "confidence": 0.75}
        mock_client.chat.completions.create.assert_called_once()

    @patch("src.agents.daily_prep.nodes.OpenAI")
    def test_uses_system_prompt(self, mock_openai_cls):
        mock_response = MagicMock()
        mock_response.choices[0].message.content = '{"action": "BUY"}'
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = mock_response
        mock_openai_cls.return_value = mock_client

        _llm_with_retry(
            "http://localhost:8080/v1",
            "model.gguf",
            "User prompt",
            system_prompt="You are helpful",
            max_retries=0,
        )

        # Check that messages include system prompt
        call_args = mock_client.chat.completions.create.call_args
        messages = call_args.kwargs["messages"]
        assert len(messages) == 2
        assert messages[0]["role"] == "system"
        assert messages[0]["content"] == "You are helpful"
        assert messages[1]["role"] == "user"

    @patch("src.agents.daily_prep.nodes.OpenAI")
    def test_fallback_on_empty_response(self, mock_openai_cls):
        mock_response = MagicMock()
        mock_response.choices[0].message.content = ""
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = mock_response
        mock_openai_cls.return_value = mock_client

        result = _llm_with_retry(
            "http://localhost:8080/v1",
            "model.gguf",
            "Test prompt",
            max_retries=0,
            fallback={"action": "WATCH", "confidence": 0.3},
        )

        assert result == {"action": "WATCH", "confidence": 0.3}

    @patch("src.agents.daily_prep.nodes.OpenAI")
    def test_fallback_on_all_failures(self, mock_openai_cls):
        mock_response = MagicMock()
        mock_response.choices[0].message.content = "invalid json {{{"
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = mock_response
        mock_openai_cls.return_value = mock_client

        result = _llm_with_retry(
            "http://localhost:8080/v1",
            "model.gguf",
            "Test prompt",
            max_retries=2,
            fallback={"action": "WATCH"},
        )

        assert result == {"action": "WATCH"}
        assert mock_client.chat.completions.create.call_count == 3


class TestOutputNode:
    def test_generates_report(self):
        """Test that output_node processes synthesis and verdict correctly."""
        # The output_node writes to file (tested via manual run)
        # and prints to stdout (tested via captured output).
        # Here we just verify it returns the expected dict.
        state: DailyState = {
            "date": "2025-01-19",
            "tickers": ["AAPL", "MSFT"],
            "synthesis": {
                "AAPL": SynthesisResult(
                    ticker="AAPL",
                    narrative="AAPL is strong",
                    recent_moves="Up 2%",
                    news_highlights=["AI news"],
                    sentiment_label="bullish",
                    key_risks=["China"],
                ),
                "MSFT": SynthesisResult(
                    ticker="MSFT",
                    narrative="MSFT is stable",
                    recent_moves="Flat",
                    news_highlights=["Cloud growth"],
                    sentiment_label="neutral",
                    key_risks=["Regulation"],
                ),
            },
            "verdict": {
                "AAPL": VerdictResult(
                    ticker="AAPL",
                    action="BUY",
                    confidence=0.75,
                    target_price=200.0,
                    stop_loss=180.0,
                    risk_factors=["Valuation"],
                    rationale="Undervalued",
                ),
                "MSFT": VerdictResult(
                    ticker="MSFT",
                    action="HOLD",
                    confidence=0.5,
                    target_price=None,
                    stop_loss=None,
                    risk_factors=[],
                    rationale="Fair value",
                ),
            },
            "errors": [],
            "base_url_b": "http://localhost:8080/v1",
            "model_name_b": "model.gguf",
        }

        result = output_node(state)
        assert result == {}

    def test_output_returns_empty_dict(self):
        """output_node should always return an empty dict."""
        state: DailyState = {
            "date": "2025-01-19",
            "tickers": ["AAPL"],
            "synthesis": {"AAPL": SynthesisResult(ticker="AAPL", narrative="", recent_moves="",
                news_highlights=[], sentiment_label="neutral", key_risks=[])},
            "verdict": {"AAPL": VerdictResult(ticker="AAPL", action="HOLD", confidence=0.5,
                target_price=None, stop_loss=None, risk_factors=[], rationale="")},
            "errors": [],
            "base_url_b": "http://localhost:8080/v1",
            "model_name_b": "model.gguf",
        }
        result = output_node(state)
        assert result == {}
