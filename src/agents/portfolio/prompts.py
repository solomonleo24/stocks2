"""Prompt templates for the portfolio-owning backtest agent.

ONE portfolio-level verdict call per trigger day (Server A — Qwen4-35B).
Per-ticker fast work (quant cases, decline causes, news digests) is
formatted into the prompt; the LLM decides per ticker but sizes are
clamped to allocator envelopes in code afterwards.

Design rule (portfolio_agent_backtest_plan.md): numbers are computed
upstream; the LLM is the synthesizer, not the calculator.
"""

PORTFOLIO_VERDICT_SYSTEM = (
    "You are a portfolio manager. You receive screened candidates with "
    "quantified setups and your current book. Decide per ticker: BUY, ADD, "
    "EXIT, or HOLD. You reply with ONLY a JSON object conforming to the "
    "schema — no prose, no markdown. You never invent numbers that are "
    "not in the inputs."
)

PORTFOLIO_VERDICT_PROMPT = """\
Decide today's portfolio actions.

## Screened candidates
{candidates}

## Current book
{book}

## Position size caps (hard — enforced in code)
{caps}

Reply with ONLY this JSON:
{{"actions": [
  {{"ticker": "<SYMBOL>", "action": "BUY" | "ADD" | "EXIT" | "HOLD",
   "size_pct": <number ≤ envelope max_pct, 0 for non-BUY>,
   "conviction": <0.0-1.0>,
   "target_price": <number or null>,
   "stop_price": <number or null>,
   "rationale": "<1-3 sentences citing specific numbers>",
   "cited_inputs": ["<specific input the decision relies on>", ...]}}
 ],
 "portfolio_note": "<one line>"}}

Rules:
- Cover EVERY candidate and every open position exactly once.
- "rationale" must cite at least 2 specific numbers from the inputs.
- size_pct may never exceed the ticker's envelope max_pct.
- ADD (pyramiding) is only for open positions; its size_pct is the
  INCREMENTAL add and must fit within the remaining headroom shown in
  the caps (envelope max minus what's already deployed).
- DISTRESS-blocked tickers must be HOLD — never BUY/ADD.
- When P(success)/EV are unavailable for a ticker, cap conviction at 0.5
  and keep size_pct at or below half the envelope.
- ADD (pyramiding) on open positions is allowed when the setup improved
  or the position is working; size it within the shown headroom.
- Prefer fewer, higher-conviction actions over spreading thin.

{extra}
"""