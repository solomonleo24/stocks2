"""LLM prompt for the Verdict Workflow.

The compressed flow makes exactly ONE LLM call per ticker: a single
verdict prompt that receives the pure-Python technical, fundamental,
and news summaries and returns the INVEST / DISTRESSED / WATCH decision
with an analysis of the stock.
"""

from __future__ import annotations


def _extract_key_levels(tech_obj, current_price: float) -> list[str]:
    """Extract key support/resistance levels from technical data.

    Args:
        tech_obj: Technical dataclass with pivot_points, moving_averages, etc.
        current_price: Current stock price.

    Returns:
        List of formatted key level strings (max 5).
    """
    levels: list[str] = []

    # Pivot point support/resistance
    if hasattr(tech_obj, "pivot_points") and tech_obj.pivot_points:
        pp = tech_obj.pivot_points.standard_pp
        if pp:
            levels.append(f"PP: ${pp:.2f}")
        r1 = tech_obj.pivot_points.standard_r1
        s1 = tech_obj.pivot_points.standard_s1
        if r1:
            levels.append(f"R1: ${r1:.2f}")
        if s1:
            levels.append(f"S1: ${s1:.2f}")

    # Moving averages as levels
    if hasattr(tech_obj, "moving_averages") and tech_obj.moving_averages:
        ma = tech_obj.moving_averages
        for label, value in (("SMA20", ma.sma_20), ("SMA50", ma.sma_50), ("SMA200", ma.sma_200)):
            if value:
                levels.append(f"{label}: ${value:.2f}")

    return levels[:5]  # Cap at 5 levels


# ====================================================================
# Verdict (single LLM call per ticker)
# ====================================================================

VERDICT_SYSTEM = (
    "You are a senior equity analyst running a LONG-TERM value screen on "
    "beaten-down stocks. Your single most important job: do NOT confuse a "
    "CYCLICAL TROUGH with existential DISTRESS.\n\n"
    "HARD RULES:\n"
    "1. DISTRESSED is reserved for survival risk: failed cash-runway gate, "
    "cash burn with no funding path, negative EPS AND negative free cash "
    "flow, a near-term debt wall, or an existential fraud/regulatory "
    "issue.\n"
    "2. A high trailing P/E or EV/EBITDA is NOT distress. At a cyclical "
    "earnings bottom, trailing multiples are inflated precisely BECAUSE "
    "earnings are depressed. Judge those names on normalized earnings "
    "(the 5y average EPS), FCF yield, EV/Sales, and the balance sheet — "
    "never on the trough multiple alone.\n"
    "3. A falling share price, bearish technicals, low ADX, or a recent "
    "rally are NEVER grounds for DISTRESSED. Technicals inform entry "
    "timing only — they never drive the verdict.\n"
    "4. When a 'Cycle profile:' line appears, it is a deterministic "
    "input: CYCLICAL_TROUGH means depressed earnings with cash generation "
    "intact; DISTRESSED means hard survival signals fired. Your cycle_call "
    "must agree with it unless the news contradicts it — and if it does, "
    "say why.\n"
    "5. A 'Runway=' line is years of survival on liquid assets at zero "
    "growth while burning cash. A short runway is a major risk; a LONG "
    "runway is evidence AGAINST distress — use it.\n\n"
    "INVEST means the business looks survivable and cheap enough to "
    "warrant deeper study — a value candidate for a long-term position, "
    "not a short-term trade. WATCH means genuinely mixed signals or "
    "missing data. Be decisive, but never call a cyclically depressed, "
    "cash-generating company DISTRESSED."
)

VERDICT_PROMPT = (
    "Ticker: {ticker}\n\n"
    "{context}\n\n"
    "Return ONLY a JSON object with these keys:\n"
    "  - verdict: one of \"INVEST\", \"DISTRESSED\", \"WATCH\"\n"
    "  - confidence: float 0.0-1.0 (how confident is this call?)\n"
    "  - analysis: 3-5 sentences covering (1) fundamentals/valuation, "
    "(2) recent news, (3) technical projection\n"
    "  - key_risks: list of 2-3 specific risk factors (strings)\n"
    "  - rationale: 1-2 sentence rationale for the verdict\n"
    "  - scenario_probs: object {{\"bear\": float, \"base\": float, \"bull\": float}} — "
    "your probability estimate for each 12-month scenario. The three values "
    "MUST sum to 1.0. Set them from the fundamental analysis and outlook "
    "you just did, NOT from generic priors: weigh cycle position (peak vs "
    "trough earnings — treat peak-cycle EPS as fragile), earnings quality "
    "and growth durability, valuation headroom vs the DCF fair values, "
    "balance-sheet resilience, and the news flow. A stock near peak "
    "earnings or with stretched valuation deserves heavier bear weight; "
    "a quality compounder with clear headroom deserves heavier bull weight.\n"
    "  - scenario_rationale: 1-2 sentences justifying the scenario_probs "
    "from the fundamentals\n"
    "  - bear_case: 2-3 sentences — the strongest honest argument AGAINST "
    "this stock. Why might this drawdown be a value trap? If you cannot "
    "write one, you do not understand the drawdown yet — say what is "
    "missing.\n"
    "  - cycle_call: one of \"cyclical\", \"distressed\", \"mixed\", "
    "\"unknown\" — your own read on whether the earnings decline is "
    "cyclical (recoverable) or structural (secular decline / survival "
    "risk)\n"
    "  - margin_of_safety: 1-2 sentences naming the specific valuation "
    "anchors that show a margin of safety (normalized P/E on 5y avg EPS, "
    "EV/Sales vs own history, FCF yield, asset value) — or \"none "
    "identified\"\n\n"
    "Example output:\n"
    '  {{"verdict": "INVEST", "confidence": 0.7, "analysis": "Revenue growth of 14% YoY with expanding margins. '
    'EPS-DCF values the stock 12% below current price but FCF yield of 4.5% supports the valuation. '
    'Recent news is positive on product demand. Price holds above all key moving averages with ADX at 24, '
    'suggesting a constructive trend.", "key_risks": ["Stretched valuation on forward P/E", "Customer concentration"], '
    '"rationale": "Sound fundamentals and positive news flow outweigh a modest valuation gap.", '
    '"scenario_probs": {{"bear": 0.2, "base": 0.5, "bull": 0.3}}, '
    '"scenario_rationale": "Growth durability and DCF headroom support an above-prior bull case; '
    'customer concentration caps it.", '
    '"bear_case": "Two customers drive 45% of revenue and one is migrating in-house; if that '
    'relationship lapses, the growth story breaks and the FCF yield does not cover the drawdown.", '
    '"cycle_call": "cyclical", '
    '"margin_of_safety": "FCF yield of 4.5% exceeds the 10y Treasury; EV/Sales of 2.1x is at the '
    'low end of its 5y range."}}'
)

# Default scenario weights when the LLM omits or misformats scenario_probs.
DEFAULT_SCENARIO_PROBS = {"bear": 0.25, "base": 0.50, "bull": 0.25}