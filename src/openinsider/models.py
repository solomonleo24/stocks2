"""Pydantic model for an OpenInsider insider trade row + parsing helpers.

OpenInsider renders Form 4 transaction rows as cells like ``$55.23``,
``+281``, ``+26%``, ``+$15,520``, and ``2026-12-18`` (filing date includes
a time component). This module normalizes those into typed fields.
"""

from __future__ import annotations

import re
from datetime import date, datetime

from pydantic import BaseModel, Field


class InsiderTrade(BaseModel):
    """A single insider transaction row from an OpenInsider results table.

    Attributes:
        filing_date: Date/time the Form 4 was filed.
        trade_date: Date the transaction occurred.
        ticker: Stock ticker symbol.
        company: Company name (only present on market-wide pages).
        insider_name: Name of the insider.
        title: Insider title (e.g. "Dir", "CEO").
        trade_type: Raw trade type label (e.g. "P - Purchase").
        is_purchase: True when the trade type is a purchase (P).
        price: Per-share price in dollars, or None.
        quantity: Number of shares traded (positive), or None.
        owned_after: Shares owned after the transaction, or None.
        own_chg_pct: Change in ownership as a percent (e.g. 26.0 for +26%),
            or None.
        value: Dollar value of the transaction (positive), or None.
        note: Flag characters from the leading column (e.g. "A" amended).
    """

    filing_date: datetime | None = None
    trade_date: date | None = None
    ticker: str = ""
    company: str = ""
    insider_name: str = ""
    title: str = ""
    trade_type: str = ""
    is_purchase: bool = False
    price: float | None = None
    quantity: int | None = None
    owned_after: int | None = None
    own_chg_pct: float | None = None
    value: float | None = None
    note: str = Field(default="", description="Leading flag column (A/M/S/etc.)")


def _clean(text: str | None) -> str:
    """Strip non-breaking spaces and whitespace.

    Args:
        text: Raw cell text (may be None).

    Returns:
        Cleaned string.
    """
    if not text:
        return ""
    return text.replace("\xa0", " ").strip()


def parse_number(text: str | None) -> float | None:
    """Parse an OpenInsider numeric cell like ``$55.23``, ``+281``,
    ``1,375``, ``+$15,520``, or ``+26%`` into a float.

    Args:
        text: Raw cell text.

    Returns:
        Parsed float (sign preserved), or None if not parseable/empty.
    """
    s = _clean(text).replace(",", "").replace("$", "").replace("%", "")
    if not s or s in {"-", "—"}:
        return None
    match = re.search(r"[+-]?\d+(?:\.\d+)?", s)
    return float(match.group()) if match else None


def parse_date(text: str | None) -> datetime | None:
    """Parse a date cell (``2026-12-18``) or datetime cell
    (``2026-12-21 14:21:49``) into a datetime.

    Args:
        text: Raw cell text.

    Returns:
        Parsed datetime, or None if not parseable/empty.
    """
    s = _clean(text)
    if not s:
        return None
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    return None


def parse_trade(cells: dict[str, str]) -> InsiderTrade | None:
    """Convert a raw keyed-cell dict from an OpenInsider table row into an
    :class:`InsiderTrade`.

    Expects keys matching the normalized table headers: ``Filing Date``,
    ``Trade Date``, ``Ticker``, ``Company Name`` (optional), ``Insider
    Name``, ``Title``, ``Trade Type``, ``Price``, ``Qty``, ``Owned``,
    ``ΔOwn``, ``Value``, ``X``.

    Args:
        cells: Header-normalized cell text for one table row.

    Returns:
        Parsed InsiderTrade, or None if the row has no usable ticker
        (e.g. totals/legend rows).
    """
    ticker = _clean(cells.get("Ticker"))
    if not ticker:
        return None
    trade_type = _clean(cells.get("Trade Type"))
    filing = parse_date(cells.get("Filing Date"))
    trade_dt = parse_date(cells.get("Trade Date"))
    return InsiderTrade(
        filing_date=filing,
        trade_date=trade_dt.date() if trade_dt else None,
        ticker=ticker,
        company=_clean(cells.get("Company Name")),
        insider_name=_clean(cells.get("Insider Name")),
        title=_clean(cells.get("Title")),
        trade_type=trade_type,
        is_purchase=trade_type.startswith("P"),
        price=parse_number(cells.get("Price")),
        quantity=int(parse_number(cells.get("Qty")) or 0) or None,
        owned_after=int(parse_number(cells.get("Owned")) or 0) or None,
        own_chg_pct=parse_number(cells.get("ΔOwn")),
        value=parse_number(cells.get("Value")),
        note=_clean(cells.get("X")),
    )