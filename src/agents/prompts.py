"""Prompt templates for all research agents.

PROMPT CACHING STRATEGY
------------------------
llama-server caches the KV cache for the longest common prefix shared
between requests.  To maximize cache hit rate:

  1. System prompt is stable — always identical across calls.
  2. User prompt: variable content (ticker, results) is placed at the
     BOTTOM so the cacheable prefix (instructions, section headers)
     is reused across calls.

  Example of effective prefix caching:
    ┌───────────────────────────────────┐ cached ✓
    │ You are a financial research...  │
    │ Rules:                           │
    │ - Be factual                     │
    └───────────────────────────────────┘
    ┌───────────────────────────────────┐ cached ✓
    │ 1. Recent News:                   │
    │ 2. Market Sentiment:              │
    └───────────────────────────────────┘
    ┌───────────────────────────────────┐ NEW (not cached)
    │ Ticker: AAPL                      │ ← changes every call
    │ Results: [news data...]           │ ← changes every call
    └───────────────────────────────────┘

  When the same agent runs again (same ticker or not), the system
  prompt + instruction prefix is reused from cache.  Only the variable
  section at the bottom incurs new token processing.
"""

# ---------------------------------------------------------------------------
# Research Agent — recent news and market activity
# ---------------------------------------------------------------------------

RESEARCH_SYSTEM_PROMPT = """\
You are a financial research assistant. Produce a concise executive summary \
for an investor about a company's recent news, market activity, and catalysts.

Rules:
- Be factual and objective. Do NOT give investment advice.
- Cite source URLs when referencing specific claims.
- Flag any contradictory or conflicting information.
- If a section has no useful information, say "No relevant data found."
- Keep the total summary under 300 words.
"""

RESEARCH_USER_PROMPT = """\
Ticker: {ticker}

=== RECENT NEWS ({news_count} results) ===
{news_results}

=== ANALYSIS & EARNINGS ({analysis_count} results) ===
{analysis_results}

Produce a concise executive summary with these sections:
1. Recent News (key headlines and events)
2. Market Sentiment (overall tone, notable calls)
3. Key Catalysts (events or trends driving attention)
4. Notable Developments (trends, risks, contradictions)
"""
