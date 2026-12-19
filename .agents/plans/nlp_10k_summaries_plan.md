# NLP 10-K Bullet Summaries

## Problem Statement

The `Fundamental` dataclass stores raw 10-K text fields (`business_description_text`, `risk_factors_text`, `management_discussion_text`) that can be hundreds of thousands of characters — useful for deep dives but impossible to scan quickly. We need concise, bullet-point summaries of the key takeaways from each section so agents and humans can assess a company in seconds, not pages.

## Unit Operations

| # | Block | Input | Output |
|---|-------|-------|--------|
| 1 | **Text Collection** | `TenK` object (edgar) | `dict[str, str]` — 3 text sections extracted |
| 2 | **Text Preprocessing** | `dict[str, str]` raw text | `dict[str, str]` — each section truncated to 8-12K chars |
| 3 | **LLM Summarization × 8** | Processed text + thin prompts | 8 sequential LLM calls → `StrategySummary` (all strings) |
| 4 | **Assignment** | `StrategySummary` + raw text | `Fundamental.strategy` populated, raw text preserved |

## Flowchart

```
┌────────────────────────────────────────────────────────────┐
│  FundamentalExtractor.from_company() / .from_year()        │
│  (orchestrator — fetches TenK, delegates to extractor)     │
└───────────────────────────┬────────────────────────────────┘
                            │
                            │ TenK object
                            ▼
┌────────────────────────────────────────────────────────────┐
│  1. TEXT COLLECTION                                         │
│  ────────────────                                          │
│  Extracts 3 Item sections from TenK:                       │
│    • business (Item 1)          ~10-30K chars              │
│    • risk_factors (Item 1A)     ~15-40K chars              │
│    • mda (Item 7)               ~20-50K chars              │
│  Output: dict[str, str]                                     │
└───────────────────────────┬────────────────────────────────┘
                            │
                            │ dict[str, str] raw text
                            ▼
┌────────────────────────────────────────────────────────────┐
│  2. TEXT PREPROCESSING                                      │
│  ──────────────────────                                    │
│  Truncates each section to fit LLM context window:         │
│    • business:     8,000 chars                             │
│    • risk_factors: 10,000 chars                            │
│    • mda:          12,000 chars                            │
│  Output: dict[str, str] — processed text                   │
└───────────────────────────┬────────────────────────────────┘
                            │
                            │ Processed text
                            ▼
┌────────────────────────────────────────────────────────────┐
│  3. LLM SUMMARIZATION (StrategyExtractor, sequential)       │
│  ─────────────────────────────────────                     │
│  8 sequential calls to local llama-cpp server:             │
│                                                            │
│  Call 1: Business text  → business_summary    (5 bullets)  │
│  Call 2: Business text  → business_highlights  (2-3 sent.) │
│  Call 3: Risk text    → risk_factors_summary  (5 bullets)  │
│  Call 4: Risk text    → key_risks            (formatted)   │
│  Call 5: MDA text       → mda_summary         (5 bullets)  │
│  Call 6: MDA text       → capital_allocation    (2-3 sent.)│
│  Call 7: MDA text       → capex_outlook         (2-3 sent.)│
│  Call 8: Business+MDA   → segment_highlights    (2-3 sent.)│
│                                                            │
│  Each call: thin prompt → raw text (no JSON)               │
│  Total: ~8-16 seconds (opt-in NLP)                         │
└───────────────────────────┬────────────────────────────────┘
                            │
                            │ StrategySummary
                            ▼
┌────────────────────────────────────────────────────────────┐
│  4. STORAGE & ASSIGNMENT                                    │
│  ──────────────────────────                                │
│  Populates Fundamental object:                             │
│    • fundamental.strategy = StrategySummary (8 fields)     │
│    • fundamental.business_description_text = raw text      │
│    • fundamental.risk_factors_text = raw text              │
│    • fundamental.management_discussion_text = raw text     │
│  .to_dict() includes all strategy fields                   │
└────────────────────────────────────────────────────────────┘
```

## Files Changed

| File | Changes |
|------|---------|
| `src/fundamentals/dataclass.py` | Add 5 new fields to `StrategySummary`: `business_summary`, `risk_factors_summary`, `mda_summary`, `outlook_summary`, `competitive_position`. Update `to_dict()` to include them. |
| `src/fundamentals/nlp/prompts.py` | Add 6 prompt templates (1 bullet summary + 5 thin specialized prompts). No JSON templates. |
| `src/fundamentals/nlp/extractor.py` | Rewrite `StrategyExtractor` for local llama-cpp. 8 sequential calls, raw text output, no JSON parsing. |
| `src/fundamentals/extraction.py` | Minor: update `_extract_strategy` to use new sequential extractor. |

## New `StrategySummary` Definition (Target)

```python
@dataclass
class StrategySummary:
    """NLP-extracted insights from 10-K text sections."""

    # === BULLET SUMMARIES (new) ===
    business_summary: str = ""           # 5 bullets, what the company does
    risk_factors_summary: str = ""       # 5 bullets, top risks
    mda_summary: str = ""                # 5 bullets, financial performance
    outlook_summary: str = ""            # 5 bullets, forward-looking
    competitive_position: str = ""       # 5 bullets, moat & landscape

    # === STRUCTURED INSIGHTS (existing) ===
    business_highlights: str = ""
    key_risks: str = ""
    capex_outlook: str = ""
    capital_allocation: str = ""
    segment_highlights: str = ""
```

## Prompt Design

6 prompt templates, all return raw text (no JSON wrapper):

```
PROMPT_BULLET_SUMMARY        → reusable for business, risk_factors, mda
PROMPT_BUSINESS_HIGHLIGHTS   → business text → 2-3 sentence summary
PROMPT_KEY_RISKS             → risk text → formatted risk list
PROMPT_CAPITAL_ALLOCATION    → mda text → 2-3 sentence summary
PROMPT_CAPEX_OUTLOOK         → mda text → 2-3 sentence summary
PROMPT_SEGMENT_HIGHLIGHTS    → business+mda → 2-3 sentence summary
```

## Pseudocode (from sketch)

```python
class StrategyExtractor:
    """Summarize 10-K sections using local llama-cpp (sequential, no JSON)."""

    SECTION_LIMITS = {
        "business":     8_000,
        "risk_factors": 10_000,
        "mda":          12_000,
    }

    def __init__(self):
        self.client = OpenAI(
            base_url=settings.llama_cpp.base_url,
            api_key=settings.llama_cpp.api_key,
        )
        self.model = settings.llama_cpp.model

    @classmethod
    def from_tenk(cls, tenk, ticker="", period_end_date="") -> StrategySummary:
        extractor = cls()
        sections = extractor._collect_text(tenk)
        summary = StrategySummary()

        business_text = sections.get("business", "")
        risk_text = sections.get("risk_factors", "")
        mda_text = sections.get("mda", "")

        # ── Business section (calls 1-2) ──────────────────────
        summary.business_summary = extractor._call(
            PROMPT_BULLET_SUMMARY, "Business Description (Item 1)",
            business_text, ticker, period_end_date, 300
        )
        summary.business_highlights = extractor._call(
            PROMPT_BUSINESS_HIGHLIGHTS, "",
            business_text, ticker, period_end_date, 200
        )

        # ── Risk Factors section (calls 3-4) ──────────────────
        summary.risk_factors_summary = extractor._call(
            PROMPT_BULLET_SUMMARY, "Risk Factors (Item 1A)",
            risk_text, ticker, period_end_date, 300
        )
        summary.key_risks = extractor._call(
            PROMPT_KEY_RISKS, "",
            risk_text, ticker, period_end_date, 400
        )

        # ── MDA section (calls 5-7) ───────────────────────────
        summary.mda_summary = extractor._call(
            PROMPT_BULLET_SUMMARY, "Management's Discussion & Analysis (Item 7)",
            mda_text, ticker, period_end_date, 300
        )
        summary.capital_allocation = extractor._call(
            PROMPT_CAPITAL_ALLOCATION, "",
            mda_text, ticker, period_end_date, 200
        )
        summary.capex_outlook = extractor._call(
            PROMPT_CAPEX_OUTLOOK, "",
            mda_text, ticker, period_end_date, 200
        )

        # ── Combined Business+MDA (call 8) ────────────────────
        summary.segment_highlights = extractor._call(
            PROMPT_SEGMENT_HIGHLIGHTS, "",
            f"{business_text[:4000]}\n\n{mda_text[:4000]}",
            ticker, period_end_date, 200
        )

        return summary

    def _call(self, template, section_name, text, ticker, period_date, max_tokens):
        """One LLM call, return cleaned raw text."""
        text = self._truncate(text, 8_000)
        prompt = template.format(
            section_name=section_name,
            ticker=ticker or "Unknown",
            period_end_date=period_date or "Unknown",
            section_text=text if text.strip() else "(No content provided)",
        )
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            max_tokens=max_tokens,
        )
        text = response.choices[0].message.content.strip()
        # Strip markdown code fences if model wraps output
        if text.startswith("```"):
            text = text.split("```")[1]
            if text.startswith("text"):
                text = text[4:]
            text = text.strip()
        return text

    def _collect_text(self, tenk):
        """Extract business, risk_factors, mda from TenK."""
        ATTR_MAP = {
            "business":            "business",
            "risk_factors":        "risk_factors",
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

    def _truncate(self, text, limit):
        return text[:limit] if len(text) > limit else text
```

## 6 Prompt Templates

```python
# ── Bullet summary (reused for 3 sections) ────────────────
PROMPT_BULLET_SUMMARY = """\
You are a financial analyst summarizing one section of a 10-K filing.

Section: {section_name}
Company: {ticker}
Period: {period_end_date}

Provide exactly 5 bullet points summarizing the key takeaways.
- Each bullet: one short line, 15-25 words
- Use "- " prefix
- Be specific and data-driven
- Return only the bullets, nothing else

{section_text}
"""

# ── Business highlights ───────────────────────────────────
PROMPT_BUSINESS_HIGHLIGHTS = """\
You are a financial analyst. Based on this 10-K Business section:

Company: {ticker}
Period: {period_end_date}

Summarize the company's primary revenue drivers, competitive advantages,
and market position in 2-3 sentences. Return only the summary, nothing else.

{section_text}
"""

# ── Key risks ─────────────────────────────────────────────
PROMPT_KEY_RISKS = """\
You are a financial analyst. Based on this 10-K Risk Factors section:

Company: {ticker}
Period: {period_end_date}

Extract the top 5-8 risks. For each, state the category (Market, Operational,
Financial, Regulatory, or Competitive) and describe the risk.
Format: "- [Category] Risk description"
Return only the list, nothing else.

{section_text}
"""

# ── Capital allocation ────────────────────────────────────
PROMPT_CAPITAL_ALLOCATION = """\
You are a financial analyst. Based on this MDA section:

Company: {ticker}
Period: {period_end_date}

Summarize the company's capital allocation strategy (dividends, buybacks,
M&A, overall philosophy) in 2-3 sentences. Return only the summary.

{section_text}
"""

# ── CapEx outlook ─────────────────────────────────────────
PROMPT_CAPEX_OUTLOOK = """\
You are a financial analyst. Based on this MDA section:

Company: {ticker}
Period: {period_end_date}

Summarize current and planned capital expenditures, major projects,
and strategic investment priorities in 2-3 sentences. Return only the summary.

{section_text}
"""

# ── Segment highlights ────────────────────────────────────
PROMPT_SEGMENT_HIGHLIGHTS = """\
You are a financial analyst. Based on this 10-K Business and MDA sections:

Company: {ticker}
Period: {period_end_date}

Summarize performance by business segment, growth trends, and
margin differences in 2-3 sentences. Return only the summary.

{section_text}
"""
```

## Updated `Fundamental.to_dict()` — strategy field

```python
if self.strategy is not None:
    result["strategy"] = {
        "business_summary": self.strategy.business_summary,
        "risk_factors_summary": self.strategy.risk_factors_summary,
        "mda_summary": self.strategy.mda_summary,
        "business_highlights": self.strategy.business_highlights,
        "key_risks": self.strategy.key_risks,
        "capital_allocation": self.strategy.capital_allocation,
        "capex_outlook": self.strategy.capex_outlook,
        "segment_highlights": self.strategy.segment_highlights,
        "outlook_summary": self.strategy.outlook_summary,
        "competitive_position": self.strategy.competitive_position,
    }
```

## Updated `extraction.py` — `_extract_strategy`

```python
@classmethod
def _extract_strategy(cls, tenk, ticker, period_end_date):
    try:
        from .nlp.extractor import StrategyExtractor
        summary = StrategyExtractor.from_tenk(tenk, ticker, period_end_date)
        raw = StrategyExtractor()._collect_text(tenk)
        return (summary, raw["business"], raw["mda"], raw["risk_factors"])
    except Exception as e:
        logger.warning("Strategy extraction failed for %s: %s", ticker, e)
        return None, "", "", ""
```

## Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| **Local llama-cpp** | No external API costs, offline, already configured via `settings.llama_cpp` |
| **8 sequential calls** | One server slot. 8-16s total is acceptable for opt-in NLP |
| **Raw text output** | No JSON parsing overhead. Fields are strings, store markdown directly |
| **Thin generalized prompts** | One reusable bullet prompt + 5 specialized thin prompts |
| **All 8 fields populated** | Complete StrategySummary for comprehensive analysis |
| **Post-processing only strips code fences** | Minimal intervention — trust the prompt instructions |

## Trade-offs Explored and Decisions Made

| Decision | Trade-off | Resolution |
|----------|-----------|------------|
| 1-shot vs thin prompts | 1-shot = fewer calls but huge prompt; thin = more calls but focused | Thin prompts, 8 sequential calls |
| JSON vs raw text | JSON = structured parsing but fragile with small models; raw = simple but less structured | Raw text, markdown format |
| Parallel vs sequential | Parallel = faster but needs multiple server slots; sequential = slower but single-slot | Sequential (one slot) |
| Groq vs local | Groq = higher quality, costs money; local = free, offline, lower quality | Local llama-cpp (already configured) |

## Rough Edges

1. **Small model consistency** — A 7B–13B model may not always produce exactly 5 bullets. Post-validation or retry logic could be added later if needed.
2. **key_risks format** — The prompt instructs a specific format (`- [Category] Risk`) but doesn't enforce it. The raw text is stored as-is.
3. **No fallback** — If the local server is down, NLP extraction silently fails (returns `None`). This is the existing pattern.
4. **Outlook/competitive_position fields** — These new fields in `StrategySummary` are not populated by the 8 calls. They need separate prompts or could be removed. (Decision: keep them in dataclass for future use, leave empty for now.)

## Recommendation: Ready for implementation
