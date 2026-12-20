"""LLM system prompts for the Daily Pre-Market Workflow.

Each node that calls an LLM has a system prompt, user template, and
optional interpretation prompt. All prompts use f-string .format()
placeholders for dynamic injection.
"""

# ====================================================================
# Node 2a: Technical Interpretation
# ====================================================================

TECHNICAL_INTERPRETATION_SYSTEM = (
    "You are a technical analysis assistant. Given a compact technical summary, "
    "classify the overall signal as bullish, neutral, or bearish and rate "
    "the strength on a scale of 0.0 to 1.0. Be conservative — only assign "
    "strong signals when multiple indicators align."
)

TECHNICAL_INTERPRETATION_PROMPT = (
    "Technical summary:\n{summary}\n\n"
    "Return ONLY a JSON object with these keys:\n"
    "  - signal: one of \"bullish\", \"neutral\", \"bearish\"\n"
    "  - strength: a float between 0.0 and 1.0\n\n"
    "Example output:\n"
    "  {{\"signal\": \"bullish\", \"strength\": 0.75}}"
)


def _extract_key_levels(tech_obj, current_price: float) -> list[str]:
    """Extract key support/resistance levels from technical data.

    Args:
        tech_obj: Technical dataclass with pivot_points, atr, etc.
        current_price: Current stock price.

    Returns:
        List of formatted key level strings.
    """
    levels = []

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
        sma20 = tech_obj.moving_averages.sma_20
        sma50 = tech_obj.moving_averages.sma_50
        if sma20:
            levels.append(f"SMA20: ${sma20:.2f}")
        if sma50:
            levels.append(f"SMA50: ${sma50:.2f}")

    return levels[:5]  # Cap at 5 levels


# ====================================================================
# Node 2b: Fundamental Interpretation
# ====================================================================

FUNDAMENTAL_INTERPRETATION_SYSTEM = (
    "You are a fundamental analysis assistant. Given a compact fundamental "
    "summary, assess the company's health, valuation, and risk. Return a "
    "composite score (0.0-1.0), valuation assessment, DCF gap, and risk level."
)

FUNDAMENTAL_INTERPRETATION_PROMPT = (
    "Fundamental summary:\n{summary}\n\n"
    "Return ONLY a JSON object with these keys:\n"
    "  - score: float 0.0-1.0 (composite health)\n"
    "  - valuation_assessment: one of \"expensive\", \"fair\", \"cheap\", \"unknown\"\n"
    "  - valuation_gap_pct: float (DCF fair value minus current price, as %)\n"
    "  - risk_level: one of \"low\", \"medium\", \"high\"\n\n"
    "Example output:\n"
    "  {{\"score\": 0.72, \"valuation_assessment\": \"fair\", \"valuation_gap_pct\": -5.3, \"risk_level\": \"low\"}}"
)


# ====================================================================
# Node 3: Sentiment Classification
# ====================================================================

SENTIMENT_SYSTEM = (
    "You are a sentiment analysis assistant for stock market research. "
    "Classify news sentiment considering the technical context (is it "
    "overbought?) and fundamental context (is it undervalued?). "
    "Be objective — focus on the actual content of the news, not "
    "hype or fear-mongering."
)

SENTIMENT_PROMPT = (
    "Context and news data:\n{input}\n\n"
    "Return ONLY a JSON object with these keys:\n"
    "  - sentiment_score: float between -1.0 (very bearish) and +1.0 (very bullish)\n"
    "  - summary: one-line summary of the overall sentiment\n"
    "  - key_catalysts: list of 2-3 key catalysts or events driving sentiment\n\n"
    "Example output:\n"
    '  {{"sentiment_score": 0.3, "summary": "Cautiously positive on earnings momentum", "key_catalysts": ["Strong Q3 revenue beat", "Guidance raised"]}}'
)


# ====================================================================
# Node 4a: Synthesis (Narrative) — extended with valuation context
# ====================================================================

SYNTHESIS_SYSTEM = (
    "You are a market analyst compiling a daily pre-market briefing. "
    "For each ticker, produce a concise 3-4 sentence summary covering "
    "price action, technical setup, valuation (EPS and FCF DCF), sentiment, and key risks. "
    "Write in a professional, objective tone — like a hedge fund daily note."
)

SYNTHESIS_PROMPT = (
    "Ticker: {ticker}\n\n"
    "Combined analysis:\n{combined}\n\n"
    "Return ONLY a JSON object with these keys:\n"
    "  - narrative: 3-4 sentence summary covering price action, technicals, EPS/FCF valuation, sentiment\n"
    "  - recent_moves: 1-2 sentence note on recent price action and volume\n"
    "  - news_highlights: list of 2-3 bullet points (strings)\n"
    "  - sentiment_label: one of \"bullish\", \"neutral\", \"bearish\"\n"
    "  - key_risks: list of 2-3 risks to watch (strings)\n\n"
    "Example output:\n"
    '  {{"narrative": "AAPL trades near all-time highs as AI momentum continues. Technicals show strength with RSI at 62 and price above all key moving averages. EPS-DCF values the stock at $198 (fair), while FCF-DCF suggests $205. Sentiment remains positive on product cycle.", "recent_moves": "Up 2.3% yesterday on above-average volume, breaking through resistance at $195.", "news_highlights": ["Apple announces new AI features at WWDC", "Supply chain shows strong iPhone 16 demand"], "sentiment_label": "bullish", "key_risks": ["Valuation stretched on forward P/E", "China regulatory overhang"]}}'
)


# ====================================================================
# Node 4a: Synthesis (Narrative)
# ====================================================================

SYNTHESIS_SYSTEM = (
    "You are a market analyst compiling a daily pre-market briefing. "
    "For each ticker, produce a concise 3-4 sentence summary covering "
    "price action, technical setup, valuation, sentiment, and key risks. "
    "Write in a professional, objective tone — like a hedge fund daily note."
)

SYNTHESIS_PROMPT = (
    "Ticker: {ticker}\n\n"
    "Combined analysis:\n{combined}\n\n"
    "Return ONLY a JSON object with these keys:\n"
    "  - narrative: 3-4 sentence summary covering price action, technicals, valuation, sentiment\n"
    "  - recent_moves: 1-2 sentence note on recent price action and volume\n"
    "  - news_highlights: list of 2-3 bullet points (strings)\n"
    "  - sentiment_label: one of \"bullish\", \"neutral\", \"bearish\"\n"
    "  - key_risks: list of 2-3 risks to watch (strings)\n\n"
    "Example output:\n"
    '  {{"narrative": "AAPL trades near all-time highs as AI momentum continues. Technicals show strength with RSI at 62 and price above all key moving averages. Valuation is fair given growth prospects. Sentiment remains positive on product cycle.", "recent_moves": "Up 2.3% yesterday on above-average volume, breaking through resistance at $195.", "news_highlights": ["Apple announces new AI features at WWDC", "Supply chain shows strong iPhone 16 demand"], "sentiment_label": "bullish", "key_risks": ["Valuation stretched on forward P/E", "China regulatory overhang"]}}'
)


# ====================================================================
# Node 4b: Verdict (Decision)
# ====================================================================

VERDICT_SYSTEM = (
    "You are a quantitative trading assistant. Given the hard numbers, "
    "make a clear trading recommendation. BUY if undervalued with a positive "
    "setup. SELL if overvalued with deteriorating fundamentals. HOLD if "
    "fair value with conflicting signals. WATCH if unclear or waiting for "
    "catalyst. Be decisive — avoid 'depends on' hedging. Provide a target "
    "price and stop loss when data supports it."
)

VERDICT_PROMPT = (
    "Ticker: {ticker}\n\n"
    "Hard numbers:\n{numbers}\n\n"
    "Return ONLY a JSON object with these keys:\n"
    "  - action: one of \"BUY\", \"SELL\", \"HOLD\", \"WATCH\"\n"
    "  - confidence: float 0.0-1.0 (how confident is this call?)\n"
    "  - target_price: float or null (recommended target price)\n"
    "  - stop_loss: float or null (recommended stop-loss price)\n"
    "  - risk_factors: list of 2-3 specific risk factors (strings)\n"
    "  - rationale: 1-2 sentence rationale for the decision\n\n"
    "Example output:\n"
    '  {{"action": "BUY", "confidence": 0.75, "target_price": 210.0, "stop_loss": 185.0, "risk_factors": ["Earnings miss could trigger 10% drawdown", "Rate hike pressure on growth stocks"], "rationale": "Undervalued by ~15% based on DCF with positive technical setup and improving sentiment."}}'
)
