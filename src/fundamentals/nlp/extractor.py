"""NLP-based strategy extraction from 10-K filings using local llama-cpp.

Implements 8 sequential LLM calls to produce concise bullet summaries
and focused insights from a company's 10-K filing text. All prompts
return raw text (no JSON parsing).
"""

import logging
from typing import Any, Optional

from openai import OpenAI

from ...config import settings
from .prompts import (
    PROMPT_BULLET_SUMMARY,
    PROMPT_BUSINESS_HIGHLIGHTS,
    PROMPT_KEY_RISKS,
    PROMPT_CAPITAL_ALLOCATION,
    PROMPT_CAPEX_OUTLOOK,
    PROMPT_SEGMENT_HIGHLIGHTS,
)
from ..dataclass import StrategySummary

logger = logging.getLogger(__name__)


class StrategyExtractor:
    """Summarize 10-K sections using local llama-cpp (sequential, no JSON).

    Makes 8 sequential LLM calls to produce:
      - 3 bullet summaries (business, risks, MDA)
      - 5 structured insights (highlights, key risks, capex, capital allocation, segments)

    Total latency: ~8-16 seconds on a local llama-cpp server.
    """

    SECTION_LIMITS = {
        "business":     8_000,
        "risk_factors": 10_000,
        "mda":          12_000,
    }

    def __init__(
        self,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
    ):
        """Initialize the strategy extractor.

        Args:
            base_url: llama-cpp server URL. Defaults to settings.llama_cpp.base_url.
            api_key: llama-cpp API key. Defaults to settings.llama_cpp.api_key.
            model: Model name. Defaults to settings.llama_cpp.model.
        """
        self.client = OpenAI(
            base_url=base_url or settings.llama_cpp.base_url,
            api_key=api_key or settings.llama_cpp.api_key,
        )
        self.model = model or settings.llama_cpp.model

    @classmethod
    def from_tenk(
        cls,
        tenk: Any,
        ticker: str = "",
        period_end_date: str = "",
    ) -> StrategySummary:
        """Extract strategy summary from a TenK object (8 sequential LLM calls).

        Args:
            tenk: edgar TenK object containing the 10-K filing
            ticker: Stock ticker symbol
            period_end_date: Fiscal period end date

        Returns:
            StrategySummary with all 10 fields populated (5 bullet summaries,
            5 structured insights). May leave outlook_summary and
            competitive_position empty (reserved for future prompts).
        """
        extractor = cls()
        sections = extractor._collect_text(tenk)

        business_text = sections.get("business", "")
        risk_text = sections.get("risk_factors", "")
        mda_text = sections.get("mda", "")

        summary = StrategySummary()

        # ── Business section (calls 1-2) ──────────────────────────────
        summary.business_summary = extractor._call(
            PROMPT_BULLET_SUMMARY, "Business Description (Item 1)",
            business_text, ticker, period_end_date, 300,
        )
        summary.business_highlights = extractor._call(
            PROMPT_BUSINESS_HIGHLIGHTS, "",
            business_text, ticker, period_end_date, 200,
        )

        # ── Risk Factors section (calls 3-4) ──────────────────────────
        summary.risk_factors_summary = extractor._call(
            PROMPT_BULLET_SUMMARY, "Risk Factors (Item 1A)",
            risk_text, ticker, period_end_date, 300,
        )
        summary.key_risks = extractor._call(
            PROMPT_KEY_RISKS, "",
            risk_text, ticker, period_end_date, 400,
        )

        # ── MDA section (calls 5-7) ───────────────────────────────────
        summary.mda_summary = extractor._call(
            PROMPT_BULLET_SUMMARY, "Management's Discussion & Analysis (Item 7)",
            mda_text, ticker, period_end_date, 300,
        )
        summary.capital_allocation = extractor._call(
            PROMPT_CAPITAL_ALLOCATION, "",
            mda_text, ticker, period_end_date, 200,
        )
        summary.capex_outlook = extractor._call(
            PROMPT_CAPEX_OUTLOOK, "",
            mda_text, ticker, period_end_date, 200,
        )

        # ── Combined Business+MDA (call 8) ────────────────────────────
        combined_text = f"{business_text[:4000]}\n\n{mda_text[:4000]}" if business_text or mda_text else ""
        summary.segment_highlights = extractor._call(
            PROMPT_SEGMENT_HIGHLIGHTS, "",
            combined_text, ticker, period_end_date, 200,
        )

        return summary

    def _call(
        self,
        template: str,
        section_name: str,
        text: str,
        ticker: str,
        period_date: str,
        max_tokens: int,
    ) -> str:
        """Execute one LLM call and return cleaned raw text.

        Args:
            template: Prompt template string with {section_name}, {ticker},
                {period_end_date}, {section_text} placeholders.
            section_name: Human-readable section label for the prompt.
            text: Raw text from the 10-K section.
            ticker: Stock ticker symbol.
            period_date: Fiscal period end date.
            max_tokens: Maximum response tokens for this call.

        Returns:
            Cleaned raw text output from the LLM (markdown fences stripped).
        """
        text = self._truncate(text, self.SECTION_LIMITS.get(
            "mda" if "mda" in text.lower() or "management" in text.lower()
            else "risk_factors" if "risk" in text.lower()
            else "business", 8_000
        ))

        prompt = template.format(
            section_name=section_name if section_name else "Analysis",
            ticker=ticker or "Unknown",
            period_end_date=period_date or "Unknown",
            section_text=text if text.strip() else "(No content provided)",
        )

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=max_tokens,
            )
            output = response.choices[0].message.content or ""
            return self._clean_output(output)
        except Exception as e:
            logger.warning("LLM call failed: %s", e)
            return ""

    def _collect_text(self, tenk: Any) -> dict[str, str]:
        """Extract business, risk_factors, mda text from a TenK object.

        Handles both string attributes and edgar element objects with
        a `.text` property.

        Args:
            tenk: edgar TenK object

        Returns:
            Dict with keys: "business", "risk_factors", "mda"
        """
        ATTR_MAP = {
            "business": "business",
            "risk_factors": "risk_factors",
            "management_discussion": "mda",
        }

        sections = {}
        for attr_name, key in ATTR_MAP.items():
            attr = getattr(tenk, attr_name, None)
            if attr is None:
                sections[key] = ""
            elif hasattr(attr, "text"):
                sections[key] = attr.text or ""
            elif isinstance(attr, str):
                sections[key] = attr
            else:
                sections[key] = str(attr)

        return sections

    @staticmethod
    def _truncate(text: str, limit: int) -> str:
        """Truncate text to a character limit.

        Args:
            text: Text to truncate.
            limit: Maximum character count.

        Returns:
            Truncated text (no partial words at boundary).
        """
        if len(text) <= limit:
            return text
        return text[:limit].rsplit(" ", 1)[0] + "..."

    @staticmethod
    def _clean_output(text: str) -> str:
        """Strip markdown code fences from LLM output.

        Small models sometimes wrap output in ```text ... ``` blocks.
        This method removes them.

        Args:
            text: Raw LLM response text.

        Returns:
            Cleaned text with fences removed.
        """
        if not text:
            return ""

        text = text.strip()
        if text.startswith("```"):
            parts = text.split("```")
            # Rejoin everything between the first and last fence markers
            if len(parts) >= 3:
                text = "\n".join(parts[1:-1]).strip()
                if text.startswith("text"):
                    text = text[4:].strip()
        return text
