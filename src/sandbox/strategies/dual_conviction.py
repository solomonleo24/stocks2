"""Dual-conviction signal-replay strategy — frozen ML candidates with conviction-weighted sizing.

Consumes the UNION of momentum (logreg full-85) and reversion (MLP pruned-70) candidate dates from
the opt-loop artifacts (``scripts/build_dual_conviction_map.py`` builds the JSON-able map offline).
Every candidate date fires (take-all program per ledger addenda 4-6); entries whose frozen model's
P(+1) cleared its q60 cut carry weight 1.25, everyone else 1.0 — so inverse-vol sizing × conviction
actually compounds through overlapping signals instead of being blocked by one-position-at-a-time
semantics (the sandbox engine holds whatever the orders buy; add-ons stack while buying power lasts,
same policy as :class:`~src.sandbox.strategies.ml_signal.MlSignalStrategy`).

Exit geometry lives in per-instance LOT bookkeeping (strategy-creator rule #4 — roll/exit rules live
in the strategy):
  * lots open when the portfolio position increases between bars (reconciled against actual fills,
    never predicted); entry reference = that bar's close quote;
  * ``rev`` lots: take-profit sells ``tp_frac`` (default 0.5 = HALF) of the lot once close >=
    entry*(1+tp_pct); the remainder then rides under a trail stop / timeout safety net;
  * ``mom`` lots: no take-profit — pure trail + timeout riders (iteration-7 winners);
  * partial sales are capped at each lot's remaining shares so half-sells never over-issue.

Design constraints honored (skill rules): plain-value params only (map arrives pre-parsed), no I/O
in __init__/on_bar, decisions use ctx.date vs today's close and fill NEXT close like every other
sandbox strategy, state is per-instance and reset in __init__.

Example CLI (maps pre-built by scripts/build_dual_conviction_map.py):

    python -m src.sandbox.run --symbol SPY --start 2024-01-02 --end 2026-12-29 \
        --strategy dual_conviction --cash 100000 \
        --params "$(python -c 'import json;m=json.load(open("signals_SPY.json"));print(json.dumps(m))')"
"""

from __future__ import annotations

from typing import Any

from src.sandbox.core.types import Leg, Order, Stock
from src.sandbox.strategies.base import Strategy


class DualConvictionStrategy(Strategy):
    """Take-all candidate replay with conviction sizing and per-lot exit geometry.

    Params:
        signals: list of ``(date_iso, weight)`` pairs — the union candidate map; ``weight`` is the
            conviction multiplier applied to inverse-vol size (q60 gate-pass = 1.25, else 1.0).
        kinds: parallel list of track labels ("mom"|"rev") per signal entry (default all "rev").
        rv_window: bars for annualized realized volatility (default 63).
        target_vol: inverse-vol target (default 0.20).
        fill_buffer: adverse-move cushion between decision close and next-close fill (default 0.02).
        tp_pct / tp_frac: reversion-lot take-profit level and fraction sold on trigger
            (defaults 0.08 / 0.50 = sell half at +8%).
        trail_pct / timeout_bars: shared safety-net exit for remainder/rider lots
            (defaults 0.10 / 60). Momentum lots skip TP entirely.
        max_fraction_per_trade: hard cap on single-order notional vs buying power (default 1.0).
    """

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        super().__init__(params)
        self.signals: list[tuple[str, float]] = [(str(d), float(w))
                                                 for d, w in (self.params.get("signals") or [])]
        kinds = self.params.get("kinds") or []
        self.kinds: list[str] = [str(kinds[i]) if i < len(kinds) else "rev"
                                 for i in range(len(self.signals))]
        self.rv_window: int = int(self.params.get("rv_window", 63))
        self.target_vol: float = float(self.params.get("target_vol", 0.20))
        self.fill_buffer: float = float(self.params.get("fill_buffer", 0.02))
        self.tp_pct: float = float(self.params.get("tp_pct", 0.08))
        self.tp_frac: float = float(self.params.get("tp_frac", 0.5))
        self.trail_pct: float = float(self.params.get("trail_pct", 0.10))
        self.timeout_bars: int = int(self.params.get("timeout_bars", 60))
        self.max_fraction: float = float(self.params.get("max_fraction_per_trade", 1.0))

        # per-instance state (rule #2): lot ledger + fill reconciliation bookkeeping
        self._lots: list[dict] = []              # {entry_date, entry_px, shares_open, kind, tp_done, peak}
        self._prev_held: int = 0                 # position observed at previous on_bar
        self._pending_kinds: list[str] = []      # kinds of buys emitted, awaiting next-close fills
        self._bar_count: int = 0
        self.signal_by_date: dict[str, tuple[float, str]] = {}
        for i, (d, w) in enumerate(self.signals):
            self.signal_by_date[d] = (w, self.kinds[i])

    # ------------------------------------------------------------------ helpers
    def _buy_amount(self, ctx: Any, weight: float) -> float:
        """Cash to deploy: buying power × inverse-vol scale × conviction weight, capped."""
        rv = ctx.realized_vol(self.rv_window)
        scale = 1.0 if not (rv > 0) else min(self.target_vol / rv, 1.0)
        # hard cap at buying power: long-only accounts cannot lever past cash, so the conviction
        # multiplier bites through CASH ALLOCATION across overlapping signals (crowding out later,
        # smaller flat entries), never through a rejected over-commit order.
        bp = ctx.portfolio.buying_power
        return min(bp * scale * weight * self.max_fraction, bp * self.max_fraction)

    def _reconcile_lots(self, ctx: Any, held: int) -> None:
        """Book any position increase since last bar as a new lot at today's close (FIFO kinds)."""
        stock = Stock(ctx.symbol)
        added = held - self._prev_held
        if added > 0 and self._pending_kinds:
            px = float(ctx.quote(stock).mid)
            n = min(added, len(self._pending_kinds))
            for kind in self._pending_kinds[:n]:
                self._lots.append({"entry_px": px, "shares_open": 0, "kind": kind,
                                   "tp_done": False, "peak": px, "opened_bar": self._bar_count})
            # attach the actual observed share count proportionally when multiple lots booked together
            per_lot = added // max(n, 1)
            for lot in self._lots[-n:]:
                lot["shares_open"] = per_lot
            remainder = added - per_lot * n
            if remainder and self._lots[-n:]:
                self._lots[-n]["shares_open"] += remainder
        elif added > 0:
            px = float(ctx.quote(stock).mid)   # unsolicited add-on (e.g. forced) — track generically
            self._lots.append({"entry_px": px, "shares_open": added, "kind": "rev",
                               "tp_done": False, "peak": px, "opened_bar": self._bar_count})
        self._prev_held = held

    def _exit_orders(self, ctx: Any, stock: Stock, held: int) -> list[Order]:
        """Evaluate each open lot against today's close; emit capped partial/full sells."""
        orders: list[Order] = []
        px = float(ctx.quote(stock).mid)
        budget = held                                   # never sell more than actually held
        for lot in self._lots:
            if lot["shares_open"] <= 0 or budget <= 0:
                continue
            if px > lot["peak"]:
                lot["peak"] = px
            age = self._bar_count - lot.get("opened_bar", 0)
            want = 0
            reason = ""
            is_rev = lot["kind"] == "rev"
            tp_hit = (is_rev and not lot["tp_done"]
                      and px >= lot["entry_px"] * (1.0 + self.tp_pct))
            trail_hit = self.trail_pct > 0 and px <= lot["peak"] * (1.0 - self.trail_pct)
            timeout_hit = self.timeout_bars > 0 and age >= self.timeout_bars
            if tp_hit:
                want = max(1, int(round(lot["shares_open"] * self.tp_frac)))
                lot["tp_done"] = True
                reason = "dc-tp-half"
            elif trail_hit or timeout_hit:
                want = lot["shares_open"]
                reason = "dc-trail" if trail_hit else "dc-timeout"
            if want > 0:
                qty = min(want, lot["shares_open"], budget)
                if qty > 0:
                    orders.append(Order(legs=(Leg(stock, -qty),), tag=reason))
                    lot["shares_open"] -= qty
                    budget -= qty
        return orders

    # ------------------------------------------------------------------ main loop hook
    def on_bar(self, ctx: Any) -> list[Order]:
        """Reconcile fills, manage exits, then emit conviction-weighted entries for today's map."""
        self._bar_count += 1
        stock = Stock(ctx.symbol)
        held = int(ctx.portfolio.positions.get(stock, 0))
        self._reconcile_lots(ctx, held)
        orders = self._exit_orders(ctx, stock, held)

        key = ctx.date.isoformat()
        entry = self.signal_by_date.get(key)
        if entry is None:
            self._pending_kinds.clear()
            return orders
        weight, kind = entry
        amount = self._buy_amount(ctx, weight)
        spot = float(ctx.quote(stock).mid)
        if amount <= 0 or spot <= 0:
            self._pending_kinds.clear()
            return orders
        shares = int(amount / (spot * (1.0 + self.fill_buffer)))
        if shares <= 0:
            self._pending_kinds.clear()
            return orders
        orders.append(Order(legs=(Leg(stock, shares),), tag=f"dc-enter-{kind}-w{weight:g}"))
        self._pending_kinds = [kind]                   # consumed by next bar's reconciliation
        return orders
