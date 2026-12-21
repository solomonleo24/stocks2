"""Paper portfolio for the portfolio-agent backtest harness.

Simulates deterministic execution of agent-issued orders against cached
OHLCV — no LLM, no network. Rules (portfolio_agent_backtest_plan.md):

- Fills at the **next open** with ``slippage_bps`` adverse slippage
  (buys pay up, sells receive less). No commissions.
- Exposure caps enforced at fill time: **max_pct** of equity per position
  and **max_positions** concurrent positions; entry orders that would
  exceed cash or a cap are rejected (the allocator pre-filters, this
  layer re-verifies).
- **Trailing stop**: when equity closes at or below 90% of peak equity,
  everything is queued for liquidation at the next open and new entries
  are blocked for ``cooldown_days`` trading days (risk-off).
- Whole shares only; long-only.

State persists to SQLite (``portfolio_state``, ``portfolio_orders``,
``portfolio_equity``) so the day loop resumes idempotently.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

DB_NAME = "stocks.db"

DEFAULT_CASH = 100_000.0
DEFAULT_MAX_POSITION_PCT = 2.0   # % of equity per position
DEFAULT_MAX_POSITIONS = 20
DEFAULT_TRAILING_STOP_PCT = 10.0  # equity −10% from peak → risk off
DEFAULT_COOLDOWN_DAYS = 20        # trading-day entry pause after liquidation
DEFAULT_SLIPPAGE_BPS = 5.0


def _default_sqlite_path() -> Path:
    return Path("data") / DB_NAME


@dataclass
class Position:
    """One open position.

    Attributes:
        ticker: Stock ticker symbol.
        shares: Whole shares held.
        avg_entry: Volume-weighted average entry price (USD).
        entry_date: Date the position was first opened (YYYY-MM-DD).
        last_add_date: Date of the most recent add (YYYY-MM-DD).
        sector: Sector label captured at entry (may be empty).
    """

    ticker: str
    shares: int
    avg_entry: float
    entry_date: str
    last_add_date: str = ""
    sector: str = ""

    @property
    def cost_basis(self) -> float:
        """Return total cost basis in USD (shares × avg entry)."""
        return self.shares * self.avg_entry

    @property
    def market_value(self) -> float:
        """Return market value at the average entry price (stale until marked).

        Returns:
            shares × avg_entry. Mark-to-market updates cash/equity, not
            this value; use :meth:`PaperPortfolio.equity` for live equity.
        """
        return self.shares * self.avg_entry


@dataclass
class Order:
    """An agent-issued order awaiting next-open execution.

    Attributes:
        ticker: Stock ticker symbol.
        side: ``"BUY"``, ``"ADD"``, or ``"SELL"``.
        size_pct: Position size as % of equity at order time. For BUY and
            ADD this is **incremental** budget (ADD layers on top of the
            existing position; total deployment is still capped at
            ``max_position_pct``).
        rationale: Why the order was issued (journal context).
        issued_on: Decision date (YYYY-MM-DD) — fills on the next open.
    """

    ticker: str
    side: str
    size_pct: float = 0.0
    rationale: str = ""
    issued_on: str = ""


@dataclass
class DayBar:
    """One ticker's OHLCV bar for one date.

    Attributes:
        ticker: Stock ticker symbol.
        date: Bar date (YYYY-MM-DD).
        open: Opening price.
        close: Closing price.
    """

    ticker: str
    date: str
    open: float
    close: float


@dataclass
class Fill:
    """One executed order fill.

    Attributes:
        date: Fill date (YYYY-MM-DD, the next open after issuance).
        ticker: Stock ticker symbol.
        side: ``"BUY"`` or ``"SELL"``.
        shares: Shares filled.
        price: Fill price (after slippage).
        rationale: Order rationale (journal context).
    """

    date: str
    ticker: str
    side: str
    shares: int
    price: float
    rationale: str = ""


class PaperPortfolio:
    """Deterministic paper-portfolio simulator with persistence.

    Args:
        db_path: SQLite path for state persistence. Defaults to
            data/stocks.db.
        starting_cash: Initial cash (USD).
        max_position_pct: Max position size as % of equity.
        max_positions: Max concurrent positions.
        trailing_stop_pct: Equity drawdown from peak triggering risk-off.
        cooldown_days: Trading-day entry pause after liquidation.
        slippage_bps: Adverse slippage per fill (basis points).
    """

    def __init__(
        self,
        db_path: Optional[str] = None,
        starting_cash: float = DEFAULT_CASH,
        max_position_pct: float = DEFAULT_MAX_POSITION_PCT,
        max_positions: int = DEFAULT_MAX_POSITIONS,
        trailing_stop_pct: float = DEFAULT_TRAILING_STOP_PCT,
        cooldown_days: int = DEFAULT_COOLDOWN_DAYS,
        slippage_bps: float = DEFAULT_SLIPPAGE_BPS,
    ) -> None:
        self.db_path = Path(db_path) if db_path else _default_sqlite_path()
        self.starting_cash = starting_cash
        self.max_position_pct = max_position_pct
        self.max_positions = max_positions
        self.trailing_stop_pct = trailing_stop_pct
        self.cooldown_days = cooldown_days
        self.slippage_bps = slippage_bps

        self.cash: float = starting_cash
        self.positions: dict[str, Position] = {}
        self.peak_equity: float = starting_cash
        self.risk_off_until: Optional[int] = None  # trading-day index
        self.day_index: int = 0
        self.last_date: Optional[str] = None
        self._last_close: dict[str, float] = {}
        self.pending_orders: list[Order] = []
        self._init_sqlite()

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _init_sqlite(self) -> None:
        """Create the portfolio tables if they don't exist."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(str(self.db_path)) as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS portfolio_state (
                    key TEXT PRIMARY KEY,
                    value TEXT
                );
                CREATE TABLE IF NOT EXISTS portfolio_orders (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    date TEXT NOT NULL,
                    ticker TEXT NOT NULL,
                    side TEXT NOT NULL,
                    size_pct REAL,
                    status TEXT,
                    shares INTEGER,
                    price REAL,
                    rationale TEXT
                );
                CREATE TABLE IF NOT EXISTS portfolio_equity (
                    date TEXT PRIMARY KEY,
                    cash REAL,
                    equity REAL,
                    positions_json TEXT
                );
            """)

    def save(self) -> None:
        """Persist cash, positions, peak, cooldown, and last date."""
        with sqlite3.connect(str(self.db_path)) as conn:
            state = {
                "cash": self.cash,
                "positions": {t: asdict(p) for t, p in self.positions.items()},
                "peak_equity": self.peak_equity,
                "risk_off_until": self.risk_off_until,
                "day_index": self.day_index,
                "last_date": self.last_date,
            }
            conn.execute(
                "INSERT OR REPLACE INTO portfolio_state (key, value) VALUES (?, ?)",
                ("portfolio", json.dumps(state)),
            )
            conn.commit()

    @classmethod
    def load(cls, db_path: Optional[str] = None) -> "PaperPortfolio":
        """Load persisted state, or start fresh when none exists.

        Args:
            db_path: SQLite path. Defaults to data/stocks.db.

        Returns:
            A PaperPortfolio with persisted cash/positions/peak/cooldown,
            or a fresh one when no state row exists.
        """
        portfolio = cls(db_path=db_path)
        with sqlite3.connect(str(portfolio.db_path)) as conn:
            row = conn.execute(
                "SELECT value FROM portfolio_state WHERE key = 'portfolio'"
            ).fetchone()
        if not row:
            return portfolio

        state = json.loads(row[0])
        portfolio.cash = float(state.get("cash", portfolio.starting_cash))
        portfolio.peak_equity = float(state.get("peak_equity", portfolio.starting_cash))
        portfolio.risk_off_until = state.get("risk_off_until")
        portfolio.day_index = int(state.get("day_index", 0))
        portfolio.last_date = state.get("last_date")
        portfolio.positions = {
            t: Position(**p) for t, p in (state.get("positions") or {}).items()
        }
        return portfolio

    # ------------------------------------------------------------------
    # Valuation
    # ------------------------------------------------------------------

    def equity(self, closes: Optional[dict[str, float]] = None) -> float:
        """Compute mark-to-market equity (cash + positions at latest close).

        Args:
            closes: Optional ticker → close overrides (e.g. today's bars).

        Returns:
            Total equity in USD.
        """
        effective = {**self._last_close, **(closes or {})}
        value = self.cash
        for ticker, pos in self.positions.items():
            price = effective.get(ticker, pos.avg_entry)
            value += pos.shares * price
        return value

    def mark_to_market(
        self,
        bars: dict[str, DayBar],
        record: bool = True,
    ) -> float:
        """Update last-known closes and (re)compute peak equity.

        Args:
            bars: Ticker → DayBar for the current date.
            record: When True, append an equity row and persist.

        Returns:
            Equity after marking (USD).
        """
        self._last_close.update({
            t: bar.close for t, bar in bars.items()
        })
        equity = self.equity()
        self.peak_equity = max(self.peak_equity, equity)
        if record:
            self._record_equity(equity)
        return equity

    def _record_equity(self, equity: float) -> None:
        """Append today's equity snapshot."""
        if not self.last_date:
            return
        with sqlite3.connect(str(self.db_path)) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO portfolio_equity (date, cash, equity, positions_json)
                VALUES (?, ?, ?, ?)
                """,
                (
                    self.last_date, self.cash, equity,
                    json.dumps({t: asdict(p) for t, p in self.positions.items()}),
                ),
            )
            conn.commit()

    # ------------------------------------------------------------------
    # Risk management
    # ------------------------------------------------------------------

    def is_risk_off(self) -> bool:
        """True while the post-liquidation cooldown is active."""
        return self.risk_off_until is not None and self.day_index < self.risk_off_until

    def check_trailing_stop(self) -> bool:
        """Trigger risk-off liquidation when equity breaches the trailing stop.

        Call after :meth:`mark_to_market`. When equity ≤ peak × (1 −
        stop%), queue a full liquidation and set the entry cooldown.

        Returns:
            True when the stop fired on this call.
        """
        if not self.positions or self.is_risk_off():
            return False
        threshold = self.peak_equity * (1.0 - self.trailing_stop_pct / 100.0)
        if self.equity() > threshold:
            return False

        logger.warning(
            "Trailing stop hit: equity %.2f ≤ %.2f (peak %.2f) — liquidating",
            self.equity(), threshold, self.peak_equity,
        )
        self.pending_orders.extend(
            Order(ticker=t, side="SELL", rationale="trailing-stop liquidation")
            for t in sorted(self.positions)
        )
        self.risk_off_until = self.day_index + self.cooldown_days
        return True

    def liquidate_all(self) -> list[Order]:
        """Queue SELL orders for every open position (agent-driven exit).

        Returns:
            The queued orders.
        """
        orders = [
            Order(ticker=t, side="SELL", rationale="manual liquidation")
            for t in sorted(self.positions)
        ]
        self.pending_orders.extend(orders)
        return orders

    # ------------------------------------------------------------------
    # Entry gating
    # ------------------------------------------------------------------

    def can_enter(self, ticker: str, size_pct: float) -> tuple[bool, str]:
        """Check whether a new entry is allowed.

        Args:
            ticker: Stock ticker symbol.
            size_pct: Requested size as % of equity.

        Returns:
            (allowed, reason) — reason explains any rejection.
        """
        if self.is_risk_off():
            return False, "risk-off cooldown active"
        if ticker in self.positions:
            return False, "already held (use ADD semantics at verdict level)"
        if len(self.positions) >= self.max_positions:
            return False, f"position cap reached ({self.max_positions})"
        cost = self.equity() * size_pct / 100.0
        if cost > self.cash:
            return False, "insufficient cash"
        if size_pct > self.max_position_pct:
            return False, f"size exceeds {self.max_position_pct}% cap"
        return True, "ok"

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------

    def submit(self, orders: list[Order]) -> None:
        """Queue orders for next-open execution.

        Args:
            orders: Agent-issued orders (BUY/SELL).
        """
        self.pending_orders.extend(orders)

    def execute_next_open(
        self,
        bars: dict[str, DayBar],
        sector_map: Optional[dict[str, str]] = None,
    ) -> list[Fill]:
        """Fill all pending orders at today's open with slippage.

        BUY and ADD fills are re-verified against caps and cash; orders
        that fail verification are rejected and journaled. ADD layers
        onto an existing position with the total deployment capped at
        ``max_position_pct``. SELL fills close the position (a SELL of a
        missing position is a no-op).

        Args:
            bars: Ticker → DayBar for the fill date (uses ``open``).
            sector_map: Optional ticker → sector for position records.

        Returns:
            List of executed fills.
        """
        fills: list[Fill] = []
        slip = self.slippage_bps / 10_000.0

        for order in self.pending_orders:
            bar = bars.get(order.ticker)
            if bar is None:
                self._journal_order(order, status="rejected",
                                    note="no bar on fill date")
                logger.warning("Order rejected (no bar): %s %s", order.side, order.ticker)
                continue

            if order.side == "BUY":
                fill = self._fill_buy(order, bar, slip, sector_map or {})
            elif order.side == "ADD":
                fill = self._fill_add(order, bar, slip)
            elif order.side == "SELL":
                fill = self._fill_sell(order, bar, slip)
            else:
                self._journal_order(order, status="rejected", note=f"bad side {order.side}")
                continue
            if fill:
                fills.append(fill)

        self.pending_orders = []
        self.day_index += 1
        return fills

    def _fill_buy(
        self,
        order: Order,
        bar: DayBar,
        slip: float,
        sector_map: dict[str, str],
    ) -> Optional[Fill]:
        """Execute a BUY (new entry) at open × (1 + slippage), re-verifying caps."""
        if order.ticker in self.positions:
            self._journal_order(order, status="rejected", note="already held")
            return None
        if self.is_risk_off():
            self._journal_order(order, status="rejected", note="risk-off")
            return None

        equity = self.equity()
        size_pct = min(order.size_pct, self.max_position_pct)
        if size_pct > self.max_position_pct:
            size_pct = self.max_position_pct
        if len(self.positions) >= self.max_positions:
            self._journal_order(order, status="rejected", note="position cap")
            return None

        price = bar.open * (1.0 + slip)
        budget = min(equity * size_pct / 100.0, self.cash)
        shares = int(budget // price)
        if shares <= 0:
            self._journal_order(order, status="rejected", note="budget below 1 share")
            return None

        cost = shares * price
        self.cash -= cost
        self.positions[order.ticker] = Position(
            ticker=order.ticker,
            shares=shares,
            avg_entry=price,
            entry_date=bar.date,
            last_add_date=bar.date,
            sector=sector_map.get(order.ticker, ""),
        )
        fill = Fill(bar.date, order.ticker, "BUY", shares, price, order.rationale)
        self._journal_order(order, status="filled", shares=shares, price=price)
        return fill

    def _fill_add(
        self,
        order: Order,
        bar: DayBar,
        slip: float,
    ) -> Optional[Fill]:
        """Execute an ADD (pyramid) at open × (1 + slippage).

        The add budget is ``size_pct`` of equity, but total deployment on
        the ticker (existing cost basis + add cost) is capped at
        ``max_position_pct`` of equity. Risk-off blocks adds; a missing
        position rejects the order.
        """
        pos = self.positions.get(order.ticker)
        if pos is None:
            self._journal_order(order, status="rejected", note="no position")
            return None
        if self.is_risk_off():
            self._journal_order(order, status="rejected", note="risk-off")
            return None

        equity = self.equity()
        if equity <= 0:
            self._journal_order(order, status="rejected", note="non-positive equity")
            return None

        # Headroom under the per-position cap, in % of equity.
        deployed_pct = pos.cost_basis / equity * 100.0
        headroom_pct = max(0.0, self.max_position_pct - deployed_pct)
        size_pct = min(order.size_pct, headroom_pct)
        if size_pct <= 0:
            self._journal_order(order, status="rejected",
                                note="position already at cap")
            return None

        price = bar.open * (1.0 + slip)
        budget = min(equity * size_pct / 100.0, self.cash)
        shares = int(budget // price)
        if shares <= 0:
            self._journal_order(order, status="rejected", note="budget below 1 share")
            return None

        cost = shares * price
        self.cash -= cost
        pos.shares += shares
        pos.avg_entry = (pos.avg_entry * (pos.shares - shares) + price * shares) / pos.shares
        pos.last_add_date = bar.date

        fill = Fill(bar.date, order.ticker, "ADD", shares, price, order.rationale)
        self._journal_order(order, status="filled", shares=shares, price=price)
        return fill

    def _fill_sell(self, order: Order, bar: DayBar, slip: float) -> Optional[Fill]:
        """Execute a SELL at open × (1 − slippage), closing the position."""
        pos = self.positions.get(order.ticker)
        if pos is None:
            self._journal_order(order, status="rejected", note="no position")
            return None

        price = bar.open * (1.0 - slip)
        proceeds = pos.shares * price
        self.cash += proceeds
        del self.positions[order.ticker]
        fill = Fill(bar.date, order.ticker, "SELL", pos.shares, price,
                    order.rationale)
        self._journal_order(order, status="filled", shares=pos.shares, price=price)
        return fill

    def _journal_order(
        self,
        order: Order,
        status: str,
        shares: Optional[int] = None,
        price: Optional[float] = None,
        note: str = "",
    ) -> None:
        """Append an order row (filled or rejected) for auditability."""
        with sqlite3.connect(str(self.db_path)) as conn:
            conn.execute(
                """
                INSERT INTO portfolio_orders
                    (date, ticker, side, size_pct, status, shares, price, rationale)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    order.issued_on or self.last_date or "",
                    order.ticker, order.side, order.size_pct,
                    status if not note else f"{status}: {note}",
                    shares, price, order.rationale,
                ),
            )
            conn.commit()

    # ------------------------------------------------------------------
    # Day-loop integration
    # ------------------------------------------------------------------

    def open_tickers(self) -> list[str]:
        """Return sorted tickers with open positions."""
        return sorted(self.positions)