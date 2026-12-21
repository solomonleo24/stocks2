"""Prompt templates for the Trade Desk Workflow.

Three prompts:
    - DECLINE_CAUSE_* : Server B (Qwen2.5-7B) — short classification task.
    - REASON_*        : Server A (Qwen4-35B) — trade-desk analyst narrative.
    - VERDICT_*       : Server A (Qwen4-35B) — structured JSON decision.

Design rule (trade_desk_agent_plan.md): numbers are computed upstream;
the LLM is the synthesizer, not the calculator. It may veto an entry but
must cite specific numbers, and may never invent new ones.
"""

# ====================================================================
# Decline-cause classification (Server B — Qwen2.5-7B)
# ====================================================================

DECLINE_CAUSE_SYSTEM = (
    "You are a credit-and-equity analyst classifying WHY a stock has fallen. "
    "Reply with ONLY a JSON object, no prose."
)

DECLINE_CAUSE_PROMPT = """\
Classify the cause of this stock's recent decline into exactly one class:

- FLOW: The decline is driven by sentiment, macro/sector selling, or
  mechanical/forced selling (index removals, fund outflows, tax-loss
  selling) — while the company's fundamentals (margins, debt, cash flow,
  earnings power) remain intact. This dip is BUYABLE.
- DISTRESS: The decline reflects structural deterioration — shrinking
  margins, rising debt, weakening cash flow, or impaired earnings power.
  This dip is a falling knife; entry must be BLOCKED.
- UNCLEAR: The evidence is mixed, insufficient, or contradictory.

Rules:
- Base your classification ONLY on the evidence provided. Do not use
  outside knowledge about the company.
- Every claim must cite a specific number or fact from the evidence.
- When torn between FLOW and DISTRESS, answer UNCLEAR.

Reply with ONLY this JSON:
{{"cause": "FLOW" | "DISTRESS" | "UNCLEAR", "evidence": ["<cited fact>", ...]}}

{input}
"""

# ====================================================================
# Reasoning narrative (Server A — Qwen4-35B)
# ====================================================================

REASON_SYSTEM = (
    "You are a disciplined trade-desk analyst. You weigh a technical "
    "sensor dislocation against the fundamental decline cause and the "
    "deterministic quant case. You never compute new numbers and never "
    "invent values that are not in the inputs. You reply with ONLY a JSON "
    "object."
)

REASON_PROMPT = """\
Weigh this trade desk setup and produce your reasoning.

Consider, in order:
1. The SENSOR SIGNAL: is the price dislocated below the fitted band? How
   large is the z-score and the distance to trigger?
2. The DECLINE CAUSE: FLOW supports buying the dislocation; DISTRESS
   blocks entry regardless of signal; UNCLEAR demands caution.
3. The QUANT CASE: upside targets, base-rate probability, expected value.
   If P(success) or EV are marked unavailable (base rates not mined),
   demand materially higher conviction before supporting any entry.

You have VETO power: you may reject an entry the sensor proposes, but you
must cite specific numbers from the inputs to justify the veto. You may
also support an entry against your own caution, again citing numbers.

Reply with ONLY this JSON:
{{"narrative": "<3-6 sentences weighing signal vs. cause vs. quant>",
 "flags": ["<short flag>", ...],
 "entry_supported": true | false}}

{input}
"""

# ====================================================================
# Verdict (Server A — Qwen4-35B, structured JSON)
# ====================================================================

VERDICT_SYSTEM = (
    "You are a trade-desk portfolio manager converting an analyst's "
    "reasoning into a decision. You reply with ONLY a JSON object "
    "conforming to the schema — no prose, no markdown."
)

VERDICT_PROMPT = """\
Convert the following reasoning and quant case into a trading verdict.

Schema (reply with ONLY this JSON):
{{"action": "BUY" | "SELL" | "HOLD" | "SELL_ALL",
 "conviction": <0.0-1.0>,
 "target_price": <number or null>,
 "stop_loss": <number or null>,
 "size_hint_pct": <number or null>,
 "rationale": "<1-3 sentences>",
 "cited_inputs": ["<specific number or input the decision relies on>", ...]}}

Rules:
- "rationale" must reference at least 2 specific numbers from the inputs.
- "cited_inputs" must contain at least 2 entries copied or derived
  directly from the inputs (prices, z-scores, band levels, DCF values,
  margins, probabilities). Never invent numbers.
- If the analyst flagged entry_supported=false or the decline cause is
  DISTRESS, do not output BUY.
- When base rates are unavailable (P(success)/EV unavailable), cap
  conviction at 0.5 and set size_hint_pct to null unless the quant case
  provides its own sizing.
- Targets/stops must come from the provided levels (band targets, line,
  DCF fair value) — do not fabricate prices.

{input}
"""