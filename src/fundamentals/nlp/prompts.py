"""Prompt templates for NLP-based 10-K bullet summaries and structured insights.

All prompts return raw text (no JSON). Each is a thin, focused template
designed for sequential use with a local llama-cpp server.
"""

# ── Bullet summary (reused for business, risk_factors, mda) ────────────────
PROMPT_BULLET_SUMMARY = """\
You are a financial analyst summarizing one section of a 10-K filing.

Section: {section_name}
Company: {ticker}
Period: {period_end_date}

Provide exactly 5 bullet points summarizing the key takeaways.
Each bullet must be one short line of 15-25 words.

Example format (match this exactly):
- First bullet point here with specific data
- Second bullet point here with specific data

Return only the 5 bullets, nothing else, no introduction, no explanation.

{section_text}
"""

# ── Business highlights ─────────────────────────────────────────────────────
PROMPT_BUSINESS_HIGHLIGHTS = """\
You are a financial analyst. Based on this 10-K Business section:

Company: {ticker}
Period: {period_end_date}

Summarize the company's primary revenue drivers, competitive advantages,
and market position in 2-3 sentences. Return only the summary, nothing else.

{section_text}
"""

# ── Key risks ───────────────────────────────────────────────────────────────
PROMPT_KEY_RISKS = """\
You are a financial analyst. Based on this 10-K Risk Factors section:

Company: {ticker}
Period: {period_end_date}

Extract the top 5-8 risks. For each, assign one category
(Market, Operational, Financial, Regulatory, or Competitive)
and describe the risk concisely.

Example format (match this style exactly):
- [Competitive] Intense competition in the smartphone market from Samsung and others
- [Regulatory] Ongoing antitrust scrutiny from the U.S. Department of Justice

Return only the risk list, nothing else, no introduction, no explanation.

{section_text}
"""

# ── Capital allocation ──────────────────────────────────────────────────────
PROMPT_CAPITAL_ALLOCATION = """\
You are a financial analyst. Based on this MDA section:

Company: {ticker}
Period: {period_end_date}

Summarize the company's capital allocation strategy (dividends, buybacks,
M&A, overall philosophy) in 2-3 sentences. Return only the summary.

{section_text}
"""

# ── CapEx outlook ───────────────────────────────────────────────────────────
PROMPT_CAPEX_OUTLOOK = """\
You are a financial analyst. Based on this MDA section:

Company: {ticker}
Period: {period_end_date}

Summarize current and planned capital expenditures, major projects,
and strategic investment priorities in 2-3 sentences. Return only the summary.

{section_text}
"""

# ── Segment highlights ──────────────────────────────────────────────────────
PROMPT_SEGMENT_HIGHLIGHTS = """\
You are a financial analyst. Based on this 10-K Business and MDA sections:

Company: {ticker}
Period: {period_end_date}

Summarize performance by business segment, growth trends, and
margin differences in 2-3 sentences. Return only the summary.

{section_text}
"""
