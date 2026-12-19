"""Tests for NLP strategy extraction using local llama-cpp (OpenAI-compatible).

Tests the 8 sequential LLM call flow, text collection, truncation,
prompt formatting, output cleaning, and StrategySummary dataclass.
"""

import sys
import pytest
from unittest.mock import Mock, patch, MagicMock

from src.fundamentals.dataclass import StrategySummary
from src.fundamentals.nlp.extractor import StrategyExtractor
from src.fundamentals.nlp.prompts import (
    PROMPT_BULLET_SUMMARY,
    PROMPT_BUSINESS_HIGHLIGHTS,
    PROMPT_KEY_RISKS,
    PROMPT_CAPITAL_ALLOCATION,
    PROMPT_CAPEX_OUTLOOK,
    PROMPT_SEGMENT_HIGHLIGHTS,
)


# ── Fixtures ─────────────────────────────────────────────────────────────────


@pytest.fixture
def mock_openai_response_factory():
    """Factory to create mock OpenAI LLM responses."""

    def _create(
        business_summary="- Business bullet 1\n- Business bullet 2\n- Business bullet 3\n- Business bullet 4\n- Business bullet 5",
        business_highlights="Apple designs premium consumer and professional hardware.",
        risk_summary="- Risk bullet 1\n- Risk bullet 2\n- Risk bullet 3\n- Risk bullet 4\n- Risk bullet 5",
        key_risks="- [Competitive] Intense smartphone competition\n- [Regulatory] Antitrust scrutiny globally",
        mda_summary="- MDA bullet 1\n- MDA bullet 2\n- MDA bullet 3\n- MDA bullet 4\n- MDA bullet 5",
        capital_allocation="Company prioritizes shareholder returns via buybacks and dividends.",
        capex_outlook="Major investments in manufacturing capacity and new product lines planned.",
        segment_highlights="iPhone dominates revenue with Services growing as second pillar.",
    ):
        """Create a list of 8 mock responses (one per LLM call)."""
        responses = []
        for content in [
            business_summary,
            business_highlights,
            risk_summary,
            key_risks,
            mda_summary,
            capital_allocation,
            capex_outlook,
            segment_highlights,
        ]:
            mock_response = Mock()
            mock_response.choices = [Mock()]
            mock_response.choices[0].message.content = content
            responses.append(mock_response)
        return responses

    return _create


@pytest.fixture
def mock_tenk():
    """Mock TenK object with text attributes."""
    tenk = Mock()
    tenk.business = Mock()
    tenk.business.text = "Apple Inc. is a technology company that designs and manufactures consumer electronics."
    tenk.management_discussion = Mock()
    tenk.management_discussion.text = "Revenue increased 5% year over year driven by strong iPhone sales."
    tenk.risk_factors = Mock()
    tenk.risk_factors.text = "Key risks include competition, supply chain dependencies, and regulatory scrutiny."
    return tenk


@pytest.fixture
def mock_tenk_with_code_fences():
    """Mock TenK that returns output wrapped in markdown code fences."""
    tenk = Mock()
    tenk.business = Mock()
    tenk.business.text = "Some business text."
    tenk.management_discussion = Mock()
    tenk.management_discussion.text = "Some MDA text."
    tenk.risk_factors = Mock()
    tenk.risk_factors.text = "Some risk text."
    return tenk


# ── StrategySummary dataclass tests ──────────────────────────────────────────


class TestStrategySummary:
    """Tests for the StrategySummary dataclass fields."""

    def test_default_values(self):
        """All fields should default to empty string."""
        s = StrategySummary()
        assert s.business_summary == ""
        assert s.risk_factors_summary == ""
        assert s.mda_summary == ""
        assert s.outlook_summary == ""
        assert s.competitive_position == ""
        assert s.business_highlights == ""
        assert s.key_risks == ""
        assert s.capex_outlook == ""
        assert s.capital_allocation == ""
        assert s.segment_highlights == ""

    def test_all_fields_populated(self):
        """All 10 fields should be independently settable."""
        s = StrategySummary(
            business_summary="- bullet 1\n- bullet 2\n- bullet 3\n- bullet 4\n- bullet 5",
            risk_factors_summary="- risk 1\n- risk 2\n- risk 3\n- risk 4\n- risk 5",
            mda_summary="- mda 1\n- mda 2\n- mda 3\n- mda 4\n- mda 5",
            outlook_summary="- outlook 1\n- outlook 2\n- outlook 3\n- outlook 4\n- outlook 5",
            competitive_position="- moat 1\n- moat 2\n- moat 3\n- moat 4\n- moat 5",
            business_highlights="Business highlights text.",
            key_risks="- [Market] Risk description",
            capex_outlook="CapEx outlook text.",
            capital_allocation="Capital allocation text.",
            segment_highlights="Segment highlights text.",
        )
        assert s.business_summary.startswith("- bullet 1")
        assert s.outlook_summary.startswith("- outlook 1")
        assert s.competitive_position.startswith("- moat 1")
        assert s.business_highlights == "Business highlights text."
        assert s.key_risks == "- [Market] Risk description"


# ── Prompt template tests ────────────────────────────────────────────────────


class TestPrompts:
    """Tests for prompt template formatting."""

    def test_bullet_summary_has_placeholders(self):
        """Bullet summary template should have all 4 placeholders."""
        assert "{section_name}" in PROMPT_BULLET_SUMMARY
        assert "{ticker}" in PROMPT_BULLET_SUMMARY
        assert "{period_end_date}" in PROMPT_BULLET_SUMMARY
        assert "{section_text}" in PROMPT_BULLET_SUMMARY

    def test_bullet_summary_requesting_five_bullets(self):
        """Bullet summary should request exactly 5 bullets."""
        assert "5 bullet" in PROMPT_BULLET_SUMMARY.lower()

    def test_key_risks_category_format(self):
        """Key risks prompt should list all category names and show example format."""
        for cat in ["Market", "Operational", "Financial", "Regulatory", "Competitive"]:
            assert cat in PROMPT_KEY_RISKS
        assert "[Competitive]" in PROMPT_KEY_RISKS  # example category tag

    def test_all_prompts_have_placeholders(self):
        """All prompts should have {ticker}, {period_end_date}, {section_text}."""
        for prompt in [
            PROMPT_BULLET_SUMMARY,
            PROMPT_BUSINESS_HIGHLIGHTS,
            PROMPT_KEY_RISKS,
            PROMPT_CAPITAL_ALLOCATION,
            PROMPT_CAPEX_OUTLOOK,
            PROMPT_SEGMENT_HIGHLIGHTS,
        ]:
            assert "{ticker}" in prompt
            assert "{period_end_date}" in prompt
            assert "{section_text}" in prompt


# ── StrategyExtractor tests ──────────────────────────────────────────────────


class TestStrategyExtractorCollectText:
    """Tests for text collection from TenK objects."""

    def test_collects_all_three_sections(self, mock_tenk):
        """Should extract business, risk_factors, and mda."""
        extractor = StrategyExtractor()
        sections = extractor._collect_text(mock_tenk)
        assert "business" in sections
        assert "risk_factors" in sections
        assert "mda" in sections

    def test_handles_text_attributes(self, mock_tenk):
        """Should extract .text from edgar element objects."""
        extractor = StrategyExtractor()
        sections = extractor._collect_text(mock_tenk)
        assert "Apple Inc." in sections["business"]
        assert "5%" in sections["mda"]
        assert "risks" in sections["risk_factors"].lower()

    def test_handles_none_attributes(self):
        """Missing attributes should result in empty strings."""
        tenk = Mock()
        tenk.business = None
        tenk.management_discussion = None
        tenk.risk_factors = None
        extractor = StrategyExtractor()
        sections = extractor._collect_text(tenk)
        assert sections["business"] == ""
        assert sections["mda"] == ""
        assert sections["risk_factors"] == ""

    def test_handles_string_attributes(self):
        """Should handle plain string attributes."""
        tenk = Mock()
        tenk.business = "Plain string business text."
        tenk.management_discussion = "Plain string MDA text."
        tenk.risk_factors = "Plain string risk text."
        extractor = StrategyExtractor()
        sections = extractor._collect_text(tenk)
        assert sections["business"] == "Plain string business text."
        assert sections["mda"] == "Plain string MDA text."
        assert sections["risk_factors"] == "Plain string risk text."


class TestStrategyExtractorTruncate:
    """Tests for text truncation."""

    def test_truncates_long_text(self):
        extractor = StrategyExtractor()
        long_text = "word " * 5000  # ~20000 chars
        truncated = extractor._truncate(long_text, 1000)
        assert len(truncated) < len(long_text)
        # Should not cut mid-word
        assert not truncated.endswith(" ")

    def test_preserves_short_text(self):
        extractor = StrategyExtractor()
        short_text = "Short text."
        result = extractor._truncate(short_text, 1000)
        assert result == short_text

    def test_truncate_section_limits(self):
        assert StrategyExtractor.SECTION_LIMITS["business"] == 8_000
        assert StrategyExtractor.SECTION_LIMITS["risk_factors"] == 10_000
        assert StrategyExtractor.SECTION_LIMITS["mda"] == 12_000


class TestStrategyExtractorCleanOutput:
    """Tests for output cleaning (markdown fence stripping)."""

    def test_strips_code_fences(self):
        text = "```text\nSome output\n```"
        result = StrategyExtractor._clean_output(text)
        assert result == "Some output"

    def test_strips_fences_without_text_marker(self):
        text = "```\nSome output\n```"
        result = StrategyExtractor._clean_output(text)
        assert result == "Some output"

    def test_passes_through_plain_text(self):
        text = "Just plain text"
        result = StrategyExtractor._clean_output(text)
        assert result == "Just plain text"

    def test_handles_empty_input(self):
        assert StrategyExtractor._clean_output("") == ""
        assert StrategyExtractor._clean_output(None) == ""

    def test_strips_multiple_fences(self):
        text = "```text\nLine 1\n```middle\n```text\nLine 2\n```"
        result = StrategyExtractor._clean_output(text)
        # Should join content between first opening and last closing
        assert "Line 1" in result
        assert "Line 2" in result


class TestStrategyExtractorFromTenk:
    """Tests for the main 8-call from_tenk flow."""

    def test_makes_8_sequential_calls(self, mock_tenk, mock_openai_response_factory):
        """Should make exactly 8 LLM calls."""
        responses = mock_openai_response_factory()
        with patch("src.fundamentals.nlp.extractor.OpenAI") as mock_openai_class:
            mock_client = Mock()
            mock_openai_class.return_value = mock_client
            mock_client.chat.completions.create.side_effect = responses

            result = StrategyExtractor.from_tenk(
                mock_tenk, ticker="AAPL", period_end_date="2024-09-30"
            )

            assert mock_client.chat.completions.create.call_count == 8

    def test_populates_all_fields(self, mock_tenk, mock_openai_response_factory):
        """All 10 fields should be populated (5 bullets + 5 structured)."""
        responses = mock_openai_response_factory()
        with patch("src.fundamentals.nlp.extractor.OpenAI") as mock_openai_class:
            mock_client = Mock()
            mock_openai_class.return_value = mock_client
            mock_client.chat.completions.create.side_effect = responses

            result = StrategyExtractor.from_tenk(
                mock_tenk, ticker="AAPL", period_end_date="2024-09-30"
            )

            assert result.business_summary.startswith("- Business bullet")
            assert result.business_highlights == "Apple designs premium consumer and professional hardware."
            assert result.risk_factors_summary.startswith("- Risk bullet")
            assert result.key_risks == "- [Competitive] Intense smartphone competition\n- [Regulatory] Antitrust scrutiny globally"
            assert result.mda_summary.startswith("- MDA bullet")
            assert result.capital_allocation == "Company prioritizes shareholder returns via buybacks and dividends."
            assert result.capex_outlook == "Major investments in manufacturing capacity and new product lines planned."
            assert result.segment_highlights == "iPhone dominates revenue with Services growing as second pillar."

    def test_handles_llm_failure_gracefully(self, mock_tenk):
        """Should return empty strings when LLM call fails."""
        with patch("src.fundamentals.nlp.extractor.OpenAI") as mock_openai_class:
            mock_client = Mock()
            mock_openai_class.return_value = mock_client
            mock_client.chat.completions.create.side_effect = ConnectionError("Server down")

            result = StrategyExtractor.from_tenk(
                mock_tenk, ticker="AAPL", period_end_date="2024-09-30"
            )

            # All fields should be empty strings, not raise
            assert result.business_summary == ""
            assert result.business_highlights == ""
            assert result.key_risks == ""
            assert result.capex_outlook == ""

    def test_uses_correct_model_and_base_url(self):
        """Should use settings.llama_cpp configuration."""
        tenk = Mock()
        tenk.business = Mock()
        tenk.business.text = "Business text."
        tenk.management_discussion = Mock()
        tenk.management_discussion.text = "MDA text."
        tenk.risk_factors = Mock()
        tenk.risk_factors.text = "Risk text."

        with patch("src.fundamentals.nlp.extractor.OpenAI") as mock_openai:
            with patch("src.fundamentals.nlp.extractor.settings") as mock_settings:
                mock_settings.llama_cpp.base_url = "http://custom:9999/v1"
                mock_settings.llama_cpp.api_key = "custom-key"
                mock_settings.llama_cpp.model = "custom-model"

                StrategyExtractor.from_tenk(tenk, ticker="X", period_end_date="2024-01-01")

                mock_openai.assert_called_once_with(
                    base_url="http://custom:9999/v1",
                    api_key="custom-key",
                )

    def test_init_accepts_explicit_params(self):
        """Should accept explicit base_url, api_key, model."""
        with patch("src.fundamentals.nlp.extractor.OpenAI") as mock_openai:
            extractor = StrategyExtractor(
                base_url="http://explicit:1111/v1",
                api_key="explicit-key",
                model="explicit-model",
            )
            mock_openai.assert_called_once_with(
                base_url="http://explicit:1111/v1",
                api_key="explicit-key",
            )
            assert extractor.model == "explicit-model"


class TestStrategyExtractorWithCodeFences:
    """Tests for markdown fence stripping in LLM output."""

    def test_strips_fences_from_responses(self, mock_tenk_with_code_fences):
        """Code fences should be stripped from all 8 responses."""
        fence_response = Mock()
        fence_response.choices = [Mock()]
        fence_response.choices[0].message.content = "```text\nFenced output\n```"

        with patch("src.fundamentals.nlp.extractor.OpenAI") as mock_openai_class:
            mock_client = Mock()
            mock_openai_class.return_value = mock_client
            mock_client.chat.completions.create.return_value = fence_response

            result = StrategyExtractor.from_tenk(
                mock_tenk_with_code_fences, ticker="TEST", period_end_date="2024-01-01"
            )

            # All fields should have fences stripped
            for field in ["business_summary", "business_highlights", "key_risks", "capex_outlook"]:
                value = getattr(result, field, "")
                assert not value.startswith("```"), f"{field} still has code fences"


# ── Integration test (mocked end-to-end) ─────────────────────────────────────


class TestEndToEnd:
    """End-to-end integration tests with mocked OpenAI client."""

    def test_full_flow_with_mocked_openai(self, mock_tenk):
        """Complete flow: collect text → 8 calls → StrategySummary."""
        def _make_response(content: str) -> Mock:
            resp = Mock()
            resp.choices = [Mock()]
            resp.choices[0].message.content = content
            return resp

        responses = [
            _make_response("- Business bullet 1\n- Business bullet 2\n- Business bullet 3\n- Business bullet 4\n- Business bullet 5"),
            _make_response("Apple is a tech company."),
            _make_response("- Risk 1\n- Risk 2\n- Risk 3\n- Risk 4\n- Risk 5"),
            _make_response("- [Market] Competition risk\n- [Regulatory] Antitrust risk"),
            _make_response("- MDA 1\n- MDA 2\n- MDA 3\n- MDA 4\n- MDA 5"),
            _make_response("Buybacks and dividends."),
            _make_response("Investing in new factories."),
            _make_response("iPhone is the main segment."),
        ]

        with patch("src.fundamentals.nlp.extractor.OpenAI") as mock_openai_class:
            mock_client = Mock()
            mock_openai_class.return_value = mock_client
            mock_client.chat.completions.create.side_effect = responses

            result = StrategyExtractor.from_tenk(
                mock_tenk, ticker="AAPL", period_end_date="2024-09-30"
            )

            assert isinstance(result, StrategySummary)
            assert "- Business bullet" in result.business_summary
            assert "- Risk" in result.risk_factors_summary
            assert "- MDA" in result.mda_summary
            assert "Apple is a tech company." == result.business_highlights
            assert "[Market]" in result.key_risks
            assert "Buybacks and dividends." == result.capital_allocation
