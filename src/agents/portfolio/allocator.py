"""Allocator — deterministic sizing envelopes (pure Python, no LLM).

Builds per-ticker size envelopes from hard risk caps before the verdict
call, so the LLM is only ever *asked* for sizes it is allowed to give:

- max 2% of equity per position
- max 20 concurrent positions (free slots limit new candidates)
- cash availability caps each envelope
- risk-off (post-liquidation cooldown) → no entries at all
- DISTRESS-classified names are blocked from new entries
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from src.backtest.paper_portfolio import PaperPortfolio


@dataclass(frozen=True)
class SizeEnvelope:
    """The maximum size the allocator allows for one ticker today.

    Attributes:
        ticker: Stock ticker symbol.
        max_pct: Max size as % of equity (min of cap and cash headroom).
        cash_cap_usd: Max dollar deployment given available cash.
        blocked: True when entry is forbidden (DISTRESS / risk-off / cap).
        block_reason: Why the envelope is blocked ("" when open).
        is_position: True for held positions (adds/exits allowed even
            when new entries are capped).
    """

    ticker: str
    max_pct: float
    cash_cap_usd: float
    blocked: bool = False
    block_reason: str = ""
    is_position: bool = False


def allocate(
    candidates: list,
    decline_causes: dict[str, str],
    positions: dict[str, object],
    portfolio: PaperPortfolio,
    equity: float,
) -> dict[str, SizeEnvelope]:
    """Build size envelopes for today's candidates and open positions.

    Args:
        candidates: Screen passers (ScreenResult list, ranked best first).
        decline_causes: Ticker → FLOW/DISTRESS/UNCLEAR classification.
        positions: Ticker → Position mapping (open book).
        portfolio: The paper portfolio (caps, risk-off state, cash).
        equity: Current mark-to-market equity (USD).

    Returns:
        Ticker → SizeEnvelope. Tickers absent from the dict have no
        envelope (e.g. candidates beyond the free-slot limit).
    """
    envelopes: dict[str, SizeEnvelope] = {}

    # Open positions always get an envelope so the agent can size adds
    # or exits — but entries are blocked while risk-off.
    risk_off = portfolio.is_risk_off()
    for ticker, pos in positions.items():
        envelopes[ticker] = SizeEnvelope(
            ticker=ticker,
            max_pct=portfolio.max_position_pct,
            cash_cap_usd=portfolio.cash,
            blocked=risk_off,
            block_reason="risk-off cooldown" if risk_off else "",
            is_position=True,
        )

    if risk_off:
        return envelopes

    free_slots = portfolio.max_positions - len(positions)
    if free_slots <= 0:
        return envelopes

    for screen_result in candidates[:free_slots]:
        ticker = screen_result.ticker
        if ticker in positions or ticker in envelopes:
            continue

        if decline_causes.get(ticker) == "DISTRESS":
            envelopes[ticker] = SizeEnvelope(
                ticker=ticker,
                max_pct=0.0,
                cash_cap_usd=0.0,
                blocked=True,
                block_reason="DISTRESS decline cause — entry blocked",
            )
            continue

        cash_cap_usd = portfolio.cash
        # Envelope = min(per-position cap, cash headroom as % of equity).
        pct_from_cash = (cash_cap_usd / equity * 100.0) if equity > 0 else 0.0
        max_pct = min(portfolio.max_position_pct, pct_from_cash)
        envelopes[ticker] = SizeEnvelope(
            ticker=ticker,
            max_pct=max(0.0, round(max_pct, 4)),
            cash_cap_usd=cash_cap_usd,
        )

    return envelopes