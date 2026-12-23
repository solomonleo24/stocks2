"""Drift strategy engine — the daily walk over the strategy tree.

Responsibilities:

1. Load bars from ``technical_data`` (yfinance cache, ``get_technical_or_fetch``).
2. Build the :class:`~src.strategy.drift.context.DayContext` for a date.
3. Update state bookkeeping (peaks, CC arm counters, marks, evaluated
   stops, post-bear trail re-arm).
4. Walk the entry tree, then walk every open position through its own
   exit tree, collecting :class:`~src.strategy.drift.models.Proposal`
   objects into the portfolio JSON.
5. ``apply`` records an accepted proposal: anchors the fill (options at
   the t+1 OPEN, shares at the signal-day close — Decision #6), creates
   or closes the position with its stop/TP, and journals the fill.

Advisory only — the engine never executes (AGENTS.md).
"""

from __future__ import annotations

import logging
import uuid
from datetime import date as date_type, datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from src.backtest.bs import bs_delta, bs_price
from src.ingest.technical_storage import TechnicalStorage, get_technical_or_fetch
from src.strategy.drift.context import Bar, DayContext, build_context
from src.strategy.drift.models import (
    position_from_dict,
    AccumSharePosition,
    AssignedSharePosition,
    CcOverlayPosition,
    CspPosition,
    NakedCallPosition,
    NormalSharePosition,
    PortfolioState,
    Position,
    Proposal,
    Sleeve,
)
from src.strategy.drift.nodes import build_entry_tree, build_exit_tree

logger = logging.getLogger(__name__)

DEFAULT_TICKER = "SPYM"
DEFAULT_DB = "data/stocks.db"
DEFAULT_STATE_DIR = "data/strategy_state"
RISK_FREE = 0.0
DIV_YIELD = 0.0


class DriftEngine:
    """Daily advisory engine for the SPYM drift strategy tree.

    Args:
        ticker: Underlying (default SPYM).
        db_path: SQLite path for ``technical_data``.
        state_dir: Directory for the portfolio JSON + journal.
    """

    def __init__(
        self,
        ticker: str = DEFAULT_TICKER,
        db_path: str = DEFAULT_DB,
        state_dir: str = DEFAULT_STATE_DIR,
    ) -> None:
        """Initialize storage handles and the entry tree."""
        self.ticker = ticker.upper()
        self.db_path = db_path
        self.state_dir = Path(state_dir)
        self.storage = TechnicalStorage(db_path)
        self.entry_tree = build_entry_tree()

    # --- paths / state ------------------------------------------------------

    @property
    def state_path(self) -> Path:
        """Portfolio JSON path for this ticker."""
        return PortfolioState.state_path(self.ticker, self.state_dir)

    def load_state(self) -> PortfolioState:
        """Load today's portfolio state (fresh $10k book if missing)."""
        return PortfolioState.load(self.state_path)

    def save_state(self, port: PortfolioState) -> None:
        """Persist the portfolio JSON atomically."""
        port.save(self.state_path)

    # --- data -----------------------------------------------------------------

    def load_bars(self, fetch: bool = True) -> list[Bar]:
        """Load the full ascending bar history for the ticker.

        Args:
            fetch: If True, pull from Yahoo Finance when the cache is
                empty (via ``get_technical_or_fetch``).

        Returns:
            Bars ordered by date ascending.

        Raises:
            ValueError: If no bars exist for the ticker.
        """
        rows = self.storage.query_range(self.ticker)
        if not rows and fetch:
            rows = get_technical_or_fetch(self.ticker, self.db_path)
        if not rows:
            raise ValueError(
                f"No technical_data rows for {self.ticker} in {self.db_path} — "
                f"run ingestion first (python -m src.ingest ...)"
            )
        bars = []
        for r in rows:
            if r["open"] is None or r["high"] is None or r["low"] is None or r["close"] is None:
                logger.warning("Skipping %s %s: null OHLC", self.ticker, r["date"])
                continue
            bars.append(
                Bar(
                    date=datetime.strptime(str(r["date"]), "%Y-%m-%d").date(),
                    open=float(r["open"]),
                    high=float(r["high"]),
                    low=float(r["low"]),
                    close=float(r["close"]),
                    volume=int(r["volume"] or 0),
                )
            )
        if not bars:
            raise ValueError(f"No usable OHLCV rows for {self.ticker} in {self.db_path}")
        return bars

    def context_at(self, bars: list[Bar], day: date_type) -> Optional[DayContext]:
        """Build the context for an exact date, or None if no bar exists.

        Args:
            bars: Full bar history.
            day: Target date.

        Returns:
            :class:`DayContext` or None.
        """
        for i, b in enumerate(bars):
            if b.date == day:
                return build_context(self.ticker, bars, i)
        return None

    # --- state bookkeeping ------------------------------------------------------

    def update_bookkeeping(self, ctx: DayContext, port: PortfolioState) -> None:
        """Refresh marks, peaks, arm counters, stops, and the post-bear re-arm.

        Runs before any tree walk each day. CC arm counters live here —
        they are state, not tree nodes (keeps the graph acyclic).
        """
        for pos in port.positions:
            pos.last_value = self._mark(pos, ctx)

            if pos.sleeve in (Sleeve.NORMAL_SHARE, Sleeve.ASSIGNED_SHARE):
                if ctx.bar.close > ctx.ema200:
                    port.cc_armed[pos.id] = port.cc_armed.get(pos.id, 0) + 1
                else:
                    port.cc_armed[pos.id] = 0

            if pos.sleeve in (Sleeve.NORMAL_SHARE, Sleeve.ACCUM_SHARE, Sleeve.ASSIGNED_SHARE):
                pos.peak_value = max(pos.peak_value, pos.last_value)
                pos.stop_loss = pos.evaluated_stop()

            # Accum shares: re-arm the -15% trail when the bear ends.
            if pos.sleeve is Sleeve.ACCUM_SHARE and not ctx.is_bear:
                accum = pos  # AccumSharePosition
                if accum.trail_rearmed_on is None:  # type: ignore[attr-defined]
                    accum.trail_rearmed_on = ctx.date  # type: ignore[attr-defined]
                    pos.peak_value = pos.last_value
                    pos.stop_loss = pos.evaluated_stop()

        port.equity = port.cash + sum(p.last_value for p in port.positions)
        port.as_of = ctx.date

    def _mark(self, pos: Position, ctx: DayContext) -> float:
        """Mark a position to market (BS for options, close for shares)."""
        close = ctx.bar.close
        if pos.sleeve in (Sleeve.NORMAL_SHARE, Sleeve.ACCUM_SHARE, Sleeve.ASSIGNED_SHARE):
            return pos.qty * close
        if pos.strike is None or pos.qty == 0:
            return 0.0
        tau = 1.0 / 365.25
        if pos.expiry is not None:
            tau = max((pos.expiry - ctx.date).days, 1) / 365.25
        if pos.sleeve is Sleeve.NAKED_CALL:
            return self._bs("call", ctx, pos.strike, tau) * pos.qty
        # Short options (CSP, CC): liability marked negative.
        otype = "put" if pos.sleeve is Sleeve.CSP else "call"
        return -self._bs(otype, ctx, pos.strike, tau) * pos.qty

    def _bs(self, otype: str, ctx: DayContext, strike: float, tau: float) -> float:
        """BS price with the day's IV proxy, floored away from degenerate inputs."""
        return bs_price(ctx.bar.close, strike, RISK_FREE, max(ctx.iv, 1e-4), max(tau, 1e-4), otype, DIV_YIELD)

    # --- daily walk -----------------------------------------------------------

    def _make_proposer(self, port: PortfolioState) -> Callable[..., Proposal]:
        """Build the day's proposal factory (sequential ids)."""

        def propose(
            action: str,
            sleeve: Sleeve,
            execute_at: str,
            pct_equity: float = 0.0,
            detail: Optional[dict] = None,
            rationale: str = "",
            position_id: Optional[str] = None,
        ) -> Proposal:
            seq = len(port.proposals) + 1
            return Proposal(
                id=f"prop-{port.as_of.strftime('%Y%m%d')}-{seq:03d}",
                signal_date=port.as_of,
                action=action,
                ticker=self.ticker,
                execute_at=execute_at,
                sleeve=sleeve.value,
                position_id=position_id,
                pct_equity=pct_equity,
                detail=detail or {},
                rationale=rationale,
            )

        return propose

    def advise(self, day: date_type, bars: Optional[list[Bar]] = None) -> PortfolioState:
        """Run the full tree walk for ``day`` and persist the proposals.

        Args:
            day: Signal date (must exist in the bar history).
            bars: Optional pre-loaded bar history.

        Returns:
            The updated :class:`PortfolioState` with today's proposals.

        Raises:
            ValueError: If no bar exists for ``day``.
        """
        bars = bars if bars is not None else self.load_bars()
        ctx = self.context_at(bars, day)
        if ctx is None:
            raise ValueError(f"No {self.ticker} bar for {day} — not a trading day?")

        port = self.load_state()
        port.proposals = []  # today's proposals replace yesterday's
        port.ticker = self.ticker

        self.update_bookkeeping(ctx, port)
        propose = self._make_proposer(port)

        # 1. entry tree
        self.entry_tree.run(ctx, port, propose)

        # 2. every open position through its own exit tree
        for pos in list(port.positions):
            build_exit_tree(pos.sleeve).run(ctx, port, propose, pos)

        self.save_state(port)
        logger.info(
            "%s %s: %d proposals, %d open positions, equity %.2f",
            self.ticker, day, len(port.proposals), len(port.positions), port.equity,
        )
        return port

    def replay(self, start: date_type, end: date_type) -> list[PortfolioState]:
        """Dry walk over a date range — proposals only, positions untouched.

        Positions in the JSON still get their marks/counters updated
        (so trail and arm counters behave), but no positions are created
        or closed during replay.

        Args:
            start: First signal date (inclusive).
            end: Last signal date (inclusive).

        Returns:
            One :class:`PortfolioState` snapshot per trading day.
        """
        bars = self.load_bars()
        snapshots = []
        for b in bars:
            if b.date < start or b.date > end:
                continue
            port = self.advise(b.date, bars)
            snapshots.append(port)
        return snapshots

    # --- apply -----------------------------------------------------------------

    def _strike_for_delta(self, spot: float, target_delta: float, ctx: DayContext, dte: int, otype: str) -> float:
        """Find the strike whose BS delta is closest to the target.

        Scans a ±20% grid around spot; good enough for advisory strikes
        on synthetic IV.
        """
        tau = dte / 365.25
        best_strike, best_err = spot, float("inf")
        for k in range(-40, 41):
            strike = round(spot * (1.0 + k * 0.005), 1)
            if strike <= 0:
                continue
            d = abs(abs(bs_delta(spot, strike, RISK_FREE, max(ctx.iv, 1e-4), tau, otype)) - target_delta)
            if d < best_err:
                best_err, best_strike = d, strike
        return best_strike

    def _anchor_price(
        self, proposal: Proposal, bars: list[Bar], ctx_by_date: dict[date_type, DayContext]
    ) -> tuple[Bar, DayContext]:
        """Resolve the execution bar for a proposal (Decision #6).

        Options fill at the t+1 OPEN bar; shares at the signal-day close.

        Returns:
            (execution bar, context at the execution bar).

        Raises:
            ValueError: If no execution bar exists (signal on final bar).
        """
        if proposal.execute_at == "signal_close":
            idx = next(i for i, b in enumerate(bars) if b.date == proposal.signal_date)
            bar = bars[idx]
            return bar, ctx_by_date[bar.date]

        idx = next(i for i, b in enumerate(bars) if b.date == proposal.signal_date)
        if idx + 1 >= len(bars):
            raise ValueError(
                f"Signal on final bar ({proposal.signal_date}) — no t+1 execution bar"
            )
        bar = bars[idx + 1]
        return bar, ctx_by_date[bar.date]

    def apply(self, proposal_id: str, bars: Optional[list[Bar]] = None) -> dict:
        """Record an accepted proposal as a fill and update the book.

        Anchors options at the t+1 open and shares at the signal-day
        close; creates or closes the concrete position with its
        stop/take-profit; appends to the journal.

        Args:
            proposal_id: The ``prop-...`` id from today's state.
            bars: Optional pre-loaded bar history.

        Returns:
            The fill record (also appended to the journal).

        Raises:
            ValueError: If the proposal is unknown or not ``proposed``.
        """
        bars = bars if bars is not None else self.load_bars()
        port = self.load_state()
        proposal = next((p for p in port.proposals if p.id == proposal_id), None)
        if proposal is None:
            raise ValueError(f"Unknown proposal {proposal_id} — run advise first")
        if proposal.status != "proposed":
            raise ValueError(f"Proposal {proposal_id} already {proposal.status}")

        exec_bar, exec_ctx = self._anchor_price(proposal, bars, self._ctx_index(bars))
        handler = {
            "BUY_SHARES": self._apply_buy_shares,
            "BUY_CALL": self._apply_buy_call,
            "SELL_CSP": self._apply_sell_csp,
            "SELL_CC": self._apply_sell_cc,
            "SELL_SHARES": self._apply_sell_shares,
            "BUY_PUT_TP": self._apply_buy_put_tp,
            "SETTLE_CALL": self._apply_settle_call,
            "SETTLE_CC": self._apply_settle_cc,
            "EXPIRE_CSP": self._apply_expire_csp,
            "ASSIGN_CSP": self._apply_assign_csp,
        }[proposal.action]
        record = handler(port, proposal, exec_bar, exec_ctx)

        proposal.status = "applied"
        port.applied.append(record)
        port.cash += record.get("cash_delta", 0.0)
        port.positions = [p for p in port.positions if p.id not in record.get("closed", [])]
        port.positions.extend(position_from_dict(d) for d in record.get("opened", []))
        port.equity = port.cash + sum(p.last_value for p in port.positions)
        self.save_state(port)
        port.append_journal(self.ticker, record, self.state_dir)
        logger.info("applied %s: %s", proposal_id, proposal.action)
        return record

    def _ctx_index(self, bars: list[Bar]) -> dict[date_type, DayContext]:
        """Context for every bar (built incrementally to avoid O(n^2) fits)."""
        out: dict[date_type, DayContext] = {}
        for i, b in enumerate(bars):
            try:
                out[b.date] = build_context(self.ticker, bars, i)
            except ValueError:
                continue  # regime fit needs >= MIN_OBSERVATIONS history
        return out

    def _fill_price(self, proposal: Proposal, bar: Bar) -> float:
        """Fill price: t+1 OPEN for options, signal-day CLOSE for shares."""
        return bar.open if proposal.execute_at == "t+1_open" else bar.close

    def _next_id(self, port: PortfolioState, sleeve: Sleeve, day: date_type) -> str:
        """Sequential position id like ``normal_share-20261218-1``."""
        prefix = f"{sleeve.value}-{day.strftime('%Y%m%d')}"
        n = sum(1 for p in port.positions if p.id.startswith(prefix)) + 1
        return f"{prefix}-{n}-{uuid.uuid4().hex[:4]}"

    def _apply_buy_shares(self, port, proposal, bar, ctx) -> dict:
        """Shares at signal-day close; qty from pct of equity."""
        px = self._fill_price(proposal, bar)
        stake = proposal.pct_equity * port.equity
        qty = int(stake // px)
        if qty <= 0:
            raise ValueError(f"Stake {stake:.2f} buys 0 shares at {px:.2f}")
        sleeve = Sleeve(proposal.sleeve)
        kwargs = dict(
            id=self._next_id(port, sleeve, bar.date),
            ticker=self.ticker,
            entry_date=bar.date,
            qty=qty,
            entry_price=px,
            cost_basis=px,
            peak_value=qty * px,
            last_value=qty * px,
        )
        pos = (
            AccumSharePosition(**kwargs)
            if sleeve is Sleeve.ACCUM_SHARE
            else NormalSharePosition(**kwargs)
        )
        return {
            "ts": datetime.now(timezone.utc).isoformat(),
            "proposal_id": proposal.id,
            "action": proposal.action,
            "fill_price": px,
            "cash_delta": -qty * px,
            "opened": [pos.model_dump(mode="json")],
            "closed": [],
            "detail": proposal.detail,
            "rationale": proposal.rationale,
        }

    def _apply_buy_call(self, port, proposal, bar, ctx) -> dict:
        """Naked call at t+1 open: strike from delta target, 30-DTE."""
        dte = int(proposal.detail.get("dte", 30))
        delta_t = float(proposal.detail.get("delta_target", 0.85))
        strike = self._strike_for_delta(bar.open, delta_t, ctx, dte, "call")
        premium = self._bs("call", ctx, strike, dte / 365.25)
        stake = proposal.pct_equity * port.equity
        contracts = int(stake // (100.0 * premium)) if premium > 0 else 0
        if contracts <= 0:
            raise ValueError(f"Stake {stake:.2f} buys 0 contracts at premium {premium:.2f}")
        expiry = bar.date + timedelta(days=dte)
        pos = NakedCallPosition(
            id=self._next_id(port, Sleeve.NAKED_CALL, bar.date),
            ticker=self.ticker,
            entry_date=bar.date,
            qty=contracts * 100,
            entry_price=premium,
            cost_basis=premium,
            peak_value=0.0,
            last_value=self._bs("call", ctx, strike, dte / 365.25) * contracts * 100,
            expiry=expiry,
            strike=strike,
            delta_target=delta_t,
            dte=dte,
        )
        return {
            "ts": datetime.now(timezone.utc).isoformat(),
            "proposal_id": proposal.id,
            "action": proposal.action,
            "fill_price": premium,
            "cash_delta": -premium * contracts * 100,
            "opened": [pos.model_dump(mode="json")],
            "closed": [],
            "detail": {**proposal.detail, "strike": strike, "contracts": contracts, "expiry": expiry.isoformat()},
            "rationale": proposal.rationale,
        }

    def _apply_sell_csp(self, port, proposal, bar, ctx) -> dict:
        """CSP at t+1 open: -2.0σ strike anchored to the execution bar."""
        dte = int(proposal.detail.get("dte", 25))
        strike = round(ctx.band_m2, 1)
        premium = self._bs("put", ctx, strike, dte / 365.25)
        stake = proposal.pct_equity * port.equity
        contracts = int(stake // (100.0 * strike)) if strike > 0 else 0  # cash-secured
        if contracts <= 0:
            raise ValueError(f"Stake {stake:.2f} secures 0 contracts at strike {strike:.2f}")
        pos = CspPosition(
            id=self._next_id(port, Sleeve.CSP, bar.date),
            ticker=self.ticker,
            entry_date=bar.date,
            qty=contracts * 100,
            entry_price=premium,
            cost_basis=premium,
            peak_value=0.0,
            last_value=-premium * contracts * 100,
            expiry=bar.date + timedelta(days=dte),
            strike=strike,
            premium_received=premium * contracts * 100,
            dte=dte,
            tier=proposal.detail.get("tier", "tier1"),
        )
        return {
            "ts": datetime.now(timezone.utc).isoformat(),
            "proposal_id": proposal.id,
            "action": proposal.action,
            "fill_price": premium,
            "cash_delta": premium * contracts * 100,
            "opened": [pos.model_dump(mode="json")],
            "closed": [],
            "detail": {**proposal.detail, "strike": strike, "contracts": contracts},
            "rationale": proposal.rationale,
        }

    def _apply_sell_cc(self, port, proposal, bar, ctx) -> dict:
        """CC overlay at t+1 open, 0.15Δ 30-DTE, linked to the underlying."""
        underlying = port.find(proposal.position_id or proposal.detail.get("underlying_id", ""))
        if underlying is None:
            raise ValueError("SELL_CC needs an open underlying share position")
        dte = int(proposal.detail.get("dte", 30))
        delta_t = float(proposal.detail.get("delta_target", 0.15))
        strike = self._strike_for_delta(bar.open, delta_t, ctx, dte, "call")
        premium = self._bs("call", ctx, strike, dte / 365.25)
        contracts = max(underlying.qty // 100, 0)
        if contracts <= 0:
            raise ValueError("Underlying holds < 100 shares — no covered call")
        pos = CcOverlayPosition(
            id=self._next_id(port, Sleeve.CC_OVERLAY, bar.date),
            ticker=self.ticker,
            entry_date=bar.date,
            qty=contracts * 100,
            entry_price=premium,
            cost_basis=premium,
            peak_value=0.0,
            last_value=-premium * contracts * 100,
            expiry=bar.date + timedelta(days=dte),
            strike=strike,
            premium_received=premium * contracts * 100,
            underlying_id=underlying.id,
            dte=dte,
        )
        return {
            "ts": datetime.now(timezone.utc).isoformat(),
            "proposal_id": proposal.id,
            "action": proposal.action,
            "fill_price": premium,
            "cash_delta": premium * contracts * 100,
            "opened": [pos.model_dump(mode="json")],
            "closed": [],
            "detail": {**proposal.detail, "strike": strike, "contracts": contracts},
            "rationale": proposal.rationale,
        }

    def _apply_sell_shares(self, port, proposal, bar, ctx) -> dict:
        """Sell shares at signal-day close; close linked CC at mark."""
        pos = port.find(proposal.position_id or "")
        if pos is None:
            raise ValueError(f"SELL_SHARES: unknown position {proposal.position_id}")
        px = self._fill_price(proposal, bar)
        cash_delta = pos.qty * px
        pnl = (px - pos.cost_basis) * pos.qty
        closed = [pos.id]
        opened = []
        # Close CC liability at mark when the exit calls for it (doc S2).
        if proposal.detail.get("close_cc"):
            cc = port.open_cc_for(pos.id, bar.date)
            if cc is not None:
                mark = self._bs("call", ctx, cc.strike, 1.0 / 365.25) * cc.qty
                cash_delta += cc.premium_received - mark  # keep premium, pay mark
                closed.append(cc.id)
        return {
            "ts": datetime.now(timezone.utc).isoformat(),
            "proposal_id": proposal.id,
            "action": proposal.action,
            "fill_price": px,
            "cash_delta": cash_delta,
            "pnl": pnl,
            "opened": opened,
            "closed": closed,
            "detail": proposal.detail,
            "rationale": proposal.rationale,
        }

    def _close_option(self, port, proposal, cash_delta: float, pnl: float, note: str) -> dict:
        """Shared close-out for option settlements."""
        pos = port.find(proposal.position_id or "")
        if pos is None:
            raise ValueError(f"{proposal.action}: unknown position {proposal.position_id}")
        return {
            "ts": datetime.now(timezone.utc).isoformat(),
            "proposal_id": proposal.id,
            "action": proposal.action,
            "fill_price": pos.entry_price,
            "cash_delta": cash_delta,
            "pnl": pnl,
            "opened": [],
            "closed": [pos.id],
            "detail": {**proposal.detail, "note": note},
            "rationale": proposal.rationale,
        }

    def _apply_buy_put_tp(self, port, proposal, bar, ctx) -> dict:
        """CSP take-profit: buy the put back at BS mark."""
        pos = port.find(proposal.position_id or "")
        if pos is None:
            raise ValueError("BUY_PUT_TP: unknown CSP")
        tau = max((pos.expiry - bar.date).days, 1) / 365.25
        mark = self._bs("put", ctx, pos.strike, tau)
        cash_delta = -mark * pos.qty
        pnl = (pos.premium_received - mark * pos.qty)
        return self._close_option(port, proposal, cash_delta, pnl, "tp buyback")

    def _apply_settle_call(self, port, proposal, bar, ctx) -> dict:
        """Naked call settles at intrinsic (0 if OTM)."""
        pos = port.find(proposal.position_id or "")
        if pos is None:
            raise ValueError("SETTLE_CALL: unknown call")
        intrinsic = max(bar.close - pos.strike, 0.0)
        pnl = (intrinsic - pos.entry_price) * pos.qty
        return self._close_option(port, proposal, 0.0, pnl, f"intrinsic {intrinsic:.2f}")

    def _apply_settle_cc(self, port, proposal, bar, ctx) -> dict:
        """CC settles at intrinsic; premium kept."""
        pos = port.find(proposal.position_id or "")
        if pos is None:
            raise ValueError("SETTLE_CC: unknown CC")
        intrinsic = max(bar.close - pos.strike, 0.0)
        cash_delta = (pos.entry_price - intrinsic) * pos.qty  # pay intrinsic, keep premium
        pnl = (pos.entry_price - intrinsic) * pos.qty
        return self._close_option(port, proposal, cash_delta, pnl, f"intrinsic {intrinsic:.2f}")

    def _apply_expire_csp(self, port, proposal, bar, ctx) -> dict:
        """CSP expires OTM — premium kept."""
        pos = port.find(proposal.position_id or "")
        if pos is None:
            raise ValueError("EXPIRE_CSP: unknown CSP")
        return self._close_option(port, proposal, 0.0, pos.premium_received, "expired OTM")

    def _apply_assign_csp(self, port, proposal, bar, ctx) -> dict:
        """CSP assigns: buy shares at the strike, open assigned position."""
        pos = port.find(proposal.position_id or "")
        if pos is None:
            raise ValueError("ASSIGN_CSP: unknown CSP")
        contracts = pos.qty // 100
        strike = pos.strike
        shares = AssignedSharePosition(
            id=self._next_id(port, Sleeve.ASSIGNED_SHARE, bar.date),
            ticker=self.ticker,
            entry_date=bar.date,
            qty=contracts * 100,
            entry_price=strike,
            cost_basis=strike - pos.entry_price,  # net of premium kept
            peak_value=contracts * 100 * max(bar.close, strike),
            last_value=contracts * 100 * bar.close,
        )
        return {
            "ts": datetime.now(timezone.utc).isoformat(),
            "proposal_id": proposal.id,
            "action": proposal.action,
            "fill_price": strike,
            "cash_delta": -strike * contracts * 100,
            "pnl": pos.premium_received,
            "opened": [shares.model_dump(mode="json")],
            "closed": [pos.id],
            "detail": proposal.detail,
            "rationale": proposal.rationale,
        }