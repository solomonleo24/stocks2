"""Portfolio state: cash, positions, collateral, equity curve, trade P&L.

Mutated only by the broker (fills), the lifecycle (dividends, assignment,
expiry) and the harness (final liquidation). Strategies see a read-only
:class:`PortfolioView`.

Accounting rules:

- Positions are net quantities per instrument.
- P&L is reported per order tag: every fill's cashflow is recorded under
  its tag, and the harness force-closes open positions at the final bar,
  so each tag's realized P&L equals the sum of its cashflows.
- PCS collateral is width × 100 per contract (max loss = width × 100
  minus the credit). Naked short puts collateralize at strike × 100.
- Short calls are covered only by long stock or by a long call with an
  equal or later expiry; uncovered short calls collateralize at
  strike × 100.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date as date_type
from typing import Callable, Optional

from src.sandbox.core.types import Fill, Instrument, Option, Quote, Right, Stock, Trade

QuoteFn = Callable[[Instrument], Quote]


@dataclass
class Position:
    """Mutable position record for one instrument.

    Attributes:
        instrument: Traded instrument.
        qty: Net signed quantity.
    """

    instrument: Instrument
    qty: int = 0


@dataclass
class Portfolio:
    """Cash + positions + collateral + equity history.

    Attributes:
        cash: Available cash (dividends and credits add; debits subtract).
    """

    cash: float = 0.0
    positions: dict[Instrument, int] = field(default_factory=dict)
    tag_cashflows: dict[str, list[Fill]] = field(default_factory=dict)
    tag_cash_adjustments: dict[str, float] = field(default_factory=dict)
    # Per-tag net positions: which tag opened/holds which instrument.
    tag_positions: dict[str, dict[Instrument, int]] = field(default_factory=dict)
    equity_curve: list[tuple[date_type, float]] = field(default_factory=list)
    peak_collateral: float = 0.0

    # ------------------------------------------------------------------
    # Mutation helpers (engine-internal)
    # ------------------------------------------------------------------
    def apply_fill(self, fill: Fill) -> None:
        """Apply one fill: update cash, position and the tag ledger.

        Args:
            fill: The executed leg.
        """
        self.cash += fill.cashflow
        instr = fill.instrument
        self.positions[instr] = self.positions.get(instr, 0) + fill.qty
        if self.positions[instr] == 0:
            del self.positions[instr]
        self.tag_cashflows.setdefault(fill.tag, []).append(fill)
        tag_pos = self.tag_positions.setdefault(fill.tag, {})
        tag_pos[instr] = tag_pos.get(instr, 0) + fill.qty
        if tag_pos[instr] == 0:
            del tag_pos[instr]

    def dominant_tag(self, instrument: Instrument) -> str | None:
        """The tag holding the largest net quantity of ``instrument``.

        Used to attribute end-of-run liquidation fills back to the tag
        that opened the position, so per-tag P&L is a true round trip.

        Args:
            instrument: The instrument to attribute.

        Returns:
            The dominant tag, or None when no tag holds the instrument.
        """
        best: str | None = None
        best_qty = 0
        for tag, tag_pos in self.tag_positions.items():
            qty = abs(tag_pos.get(instrument, 0))
            if qty > best_qty:
                best, best_qty = tag, qty
        return best

    def credit_cash(self, amount: float, tag: str = "lifecycle") -> None:
        """Credit cash directly (dividends, cash settlements).

        Args:
            amount: Positive dollar amount.
            tag: Ledger tag for auditability.
        """
        self.cash += amount
        self.tag_cash_adjustments[tag] = self.tag_cash_adjustments.get(tag, 0.0) + amount

    def debit_cash(self, amount: float, tag: str = "lifecycle") -> None:
        """Debit cash directly (exercise payments, assignment deliveries).

        Args:
            amount: Positive dollar amount to pay out.
            tag: Ledger tag for auditability.
        """
        self.cash -= amount
        self.tag_cash_adjustments[tag] = self.tag_cash_adjustments.get(tag, 0.0) - amount

    def adjust_position(self, instrument: Instrument, qty_delta: int) -> None:
        """Change a position without a fill (expiry exercise/assignment).

        Args:
            instrument: Traded instrument.
            qty_delta: Signed quantity change.
        """
        self.positions[instrument] = self.positions.get(instrument, 0) + qty_delta
        if self.positions[instrument] == 0:
            del self.positions[instrument]

    # ------------------------------------------------------------------
    # Collateral
    # ------------------------------------------------------------------
    def collateral(self, positions: Optional[dict[Instrument, int]] = None) -> float:
        """Total locked collateral for a position set (default: current).

        Spread shorts collateralize at spread width; naked shorts at
        strike; covered shorts (stock or equal/later-expiry long call)
        are free.

        Args:
            positions: Position map to evaluate; defaults to current.

        Returns:
            Collateral in dollars (non-negative).
        """
        pos = positions if positions is not None else self.positions
        coll = 0.0

        # Remaining long-put quantities by (symbol, expiry, strike) used
        # to cover short puts as credit spreads (width collateral).
        long_put_pool: dict[tuple[str, date_type], dict[float, int]] = {}
        for instr, qty in pos.items():
            if isinstance(instr, Option) and instr.right is Right.PUT and qty > 0:
                key = (instr.symbol, instr.expiry)
                pool = long_put_pool.setdefault(key, {})
                pool[instr.strike] = pool.get(instr.strike, 0) + qty

        for instr, qty in pos.items():
            if not isinstance(instr, Option) or qty >= 0:
                continue
            abs_qty = -qty
            if instr.right is Right.PUT:
                remaining = abs_qty
                covered_width = 0.0
                pool = long_put_pool.get((instr.symbol, instr.expiry), {})
                for long_strike in sorted(pool.keys(), reverse=True):
                    if remaining == 0:
                        break
                    if long_strike >= instr.strike:
                        continue
                    avail = pool[long_strike]
                    if avail <= 0:
                        continue
                    take = min(remaining, avail)
                    covered_width += (instr.strike - long_strike) * take
                    pool[long_strike] = avail - take
                    remaining -= take
                if covered_width > 0:
                    coll += covered_width * 100
                if remaining > 0:
                    # Naked portion collateralizes at strike × 100.
                    coll += instr.strike * 100 * remaining
            else:  # short call
                covered = False
                stock_qty = pos.get(Stock(instr.symbol), 0)
                if stock_qty >= abs_qty * 100:
                    covered = True
                else:
                    for other, oqty in pos.items():
                        if (
                            isinstance(other, Option)
                            and other.right is Right.CALL
                            and other.symbol == instr.symbol
                            and other.expiry >= instr.expiry
                            and oqty >= abs_qty
                        ):
                            covered = True
                            break
                if not covered:
                    coll += instr.strike * 100 * abs_qty
        return coll

    def buying_power(self) -> float:
        """Cash minus locked collateral."""
        return self.cash - self.collateral()

    # ------------------------------------------------------------------
    # Marks and reporting
    # ------------------------------------------------------------------
    def market_value(self, quote_fn: QuoteFn) -> float:
        """Sum of position marks (qty × multiplier × mid)."""
        total = 0.0
        for instr, qty in self.positions.items():
            total += qty * instr.multiplier * quote_fn(instr).mid
        return total

    def equity(self, quote_fn: QuoteFn) -> float:
        """Cash + market value."""
        return self.cash + self.market_value(quote_fn)

    def mark(self, d: date_type, quote_fn: QuoteFn) -> None:
        """Record today's equity and update peak collateral."""
        self.equity_curve.append((d, self.equity(quote_fn)))
        self.peak_collateral = max(self.peak_collateral, self.collateral())

    def trade_pnl(self) -> dict[str, float]:
        """Realized P&L per tag (fill cashflows + lifecycle cash adjustments)."""
        pnl = {tag: sum(f.cashflow for f in fills) for tag, fills in self.tag_cashflows.items()}
        for tag, amount in self.tag_cash_adjustments.items():
            pnl[tag] = pnl.get(tag, 0.0) + amount
        return pnl

    def trades(self) -> list[Trade]:
        """One :class:`Trade` record per tag seen in the ledger."""
        tags = set(self.tag_cashflows) | set(self.tag_cash_adjustments)
        return [Trade(group_id=tag, tag=tag) for tag in sorted(tags)]


class PortfolioView:
    """Read-only facade handed to strategies via the context.

    Attributes:
        portfolio: The underlying mutable portfolio (never exposed).
    """

    def __init__(self, portfolio: Portfolio, quote_fn: QuoteFn) -> None:
        self._portfolio = portfolio
        self._quote_fn = quote_fn

    @property
    def cash(self) -> float:
        """Current cash."""
        return self._portfolio.cash

    @property
    def positions(self) -> dict[Instrument, int]:
        """Snapshot of net positions."""
        return dict(self._portfolio.positions)

    @property
    def equity(self) -> float:
        """Cash + marked market value."""
        return self._portfolio.equity(self._quote_fn)

    @property
    def buying_power(self) -> float:
        """Cash minus collateral."""
        return self._portfolio.buying_power()

    @property
    def peak_collateral(self) -> float:
        """Peak collateral seen so far."""
        return self._portfolio.peak_collateral

    def position(self, instrument: Instrument) -> int:
        """Net quantity of one instrument (0 when flat)."""
        return self._portfolio.positions.get(instrument, 0)

    def quote(self, instrument: Instrument) -> Quote:
        """Current quote for an instrument."""
        return self._quote_fn(instrument)