"""Formatting utilities for the Verdict Workflow.

These functions convert result objects into the compact context string
fed to the single verdict LLM call, and into the markdown report.
All formatting is pure Python — no LLM calls here.
"""

from __future__ import annotations

from .state import FundamentalResult, NewsResult, TechnicalResult


def build_verdict_context(
    tech: TechnicalResult,
    fund: FundamentalResult,
    news: NewsResult,
) -> str:
    """Combine the three data summaries into one verdict prompt context.

    Args:
        tech: TechnicalResult from the technical node.
        fund: FundamentalResult from the fundamental node.
        news: NewsResult from the news node.

    Returns:
        Multi-section context string for the verdict LLM prompt.
    """
    capitol_line = "unavailable"
    if news.capitol_buys or news.capitol_sells:
        sign = "+" if news.capitol_net_buys > 0 else ""
        capitol_line = (
            f"buys={news.capitol_buys}, sells={news.capitol_sells} "
            f"(net {sign}{news.capitol_net_buys})"
        )

    cycle = getattr(fund, "cycle", None)
    fundamentals_block = fund.raw_summary
    if cycle is not None:
        fundamentals_block += "\n" + cycle.to_summary_line()

    return (
        "TECHNICAL / PROJECTION (timing only — never the verdict):\n"
        f"{tech.raw_summary}\n"
        f"  Rule-derived signal: {tech.signal} (strength {tech.strength:.0%})\n"
        "\n"
        "FUNDAMENTALS / VALUATION:\n"
        f"{fundamentals_block}\n"
        "\n"
        "RECENT NEWS & CONGRESSIONAL TRADES (90d):\n"
        f"{news.news_text or 'No news available.'}\n"
        f"  Capitol trades: {capitol_line}"
    )


def format_valuation_lines(fund: FundamentalResult) -> list[str]:
    """Format fundamental numbers as markdown bullet lines for the report.

    Args:
        fund: FundamentalResult for one ticker.

    Returns:
        List of markdown bullet strings.
    """
    lines: list[str] = []

    if fund.base_eps_fair_value is not None:
        lines.append(
            f"- **EPS DCF (Base)**: ${fund.base_eps_fair_value:.2f} "
            f"({(fund.base_eps_upside_pct or 0):+.0f}%)"
        )
    if fund.bear_eps_fair_value is not None and fund.bull_eps_fair_value is not None:
        lines.append(
            f"- **EPS DCF (Bear/Bull)**: ${fund.bear_eps_fair_value:.2f} "
            f"/ ${fund.bull_eps_fair_value:.2f}"
        )
    if fund.base_fcf_fair_value is not None:
        lines.append(
            f"- **FCF DCF (Base)**: ${fund.base_fcf_fair_value:.2f} "
            f"({(fund.base_fcf_upside_pct or 0):+.0f}%)"
        )
    if fund.fcf_yield is not None:
        lines.append(f"- **FCF Yield**: {fund.fcf_yield:.1%}")
    if fund.ttm_eps is not None and fund.eps_5y_avg is not None:
        lines.append(
            f"- **TTM EPS**: ${fund.ttm_eps:.2f} | **5Y Avg EPS**: "
            f"${fund.eps_5y_avg:.2f} | **{fund.peak_indicator}**"
        )

    cycle = getattr(fund, "cycle", None)
    if cycle is not None:
        icon = {
            "CYCLICAL_TROUGH": "🔄",
            "DISTRESSED": "🔴",
            "STABLE": "✅",
        }.get(cycle.profile, "❓")
        lines.append(f"- **Cycle profile**: {icon} {cycle.profile}")
        for reason in cycle.reasons:
            lines.append(f"  - {reason}")
        if cycle.normalized_note:
            lines.append(f"  - ⚠ {cycle.normalized_note}")

    runway = getattr(fund, "runway", None)
    if runway is not None:
        if not runway.gate_passed:
            lines.append(
                "- **⚠ Runway gate FAILED**: " + "; ".join(runway.stress_reasons)
            )
        elif runway.annual_burn and runway.annual_burn > 0:
            lines.append(
                f"- **Cash runway**: {runway.runway_years:.1f}y "
                f"(burn ${runway.annual_burn / 1e6:.0f}M/yr, "
                f"trend {runway.burn_trend})"
            )

    return lines