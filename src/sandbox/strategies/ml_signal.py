"""ML verdict signal-replay strategy — executes frozen per-date BUY signals.

Consumes the ``barrier_logreg`` EV-band artifact produced by
``scripts/train_ml_verdict_model.py``: for every panel row whose score lands in an
ENTER band with positive measured training expectancy (``Action.BUY == 1``), a buy order
is emitted that day and filled at the NEXT close (engine semantics). Overlapping signals
stack as add-ons while buying power allows (policy: take everything the model fires).

Position sizing is inverse-volatility targetting inside the strategy (the engine itself
has no sizing policy): notional = equity * min(target_vol / realized_annualized_vol, 1),
capped at available cash. Calmer names get more leverage toward the vol target; knife-edge
names get less — consistent with iter-23's finding that stop-detection was too weak to gate
entries directly, so risk comes from size instead of prediction.

Design constraints honored here:
  * Params are plain values only. The signal map arrives as JSON-able tuples/lists, never a
    loaded object, so ``__init__`` stays free of I/O (strategy-creator rule #3) — the driver
    script parses the file and passes parsed params.
  * No lookahead: decisions use ctx.date against the frozen map built offline from TRAIN-only
    or artifact-scored rows; orders fill next close like every other sandbox strategy.
  * SELL_ALL (-2) actions in the map demote existing position exposure by selling shares
    worth their current value fraction; AVOID/HOLD rows emit nothing (long-only program per
    notes iter-23).

Example CLI (map must be pre-built JSON: [[date_iso, action_int], ...]):

    python -m src.sandbox.run --symbol NVDA --start 2024-01-02 --end 2025-11-14 \
        --strategy ml_signal --params '{"signals": [["2024-01-08", 1]]}'
"""

from __future__ import annotations

import json
from typing import Any

from src.signals.base import Action
from src.sandbox.core.types import Leg, Order, Stock
from src.sandbox.strategies.base import Strategy


class MlSignalStrategy(Strategy):
    """Buy on model ENTER dates with inverse-vol sizing; hold otherwise.

    Params:
        signals: list of ``(date_iso, action_int)`` pairs covering the backtest window.
            Action vocabulary is :class:`~src.signals.base.Action`: BUY=1 emits a purchase,
            SELL_ALL=-2 sheds proportional exposure, HOLD/WATCH are informational no-ops.
        rv_window: lookback bars for annualized realized volatility (default 63 ~ one quarter).
        target_vol: annualized vol the position targets via leverage-free sizing cap (default 0.20).
        max_fraction_per_trade: hard cap on single-order notional vs buying power (default 1.0 = uncapped).
        fill_buffer: adverse-move cushion between decision price and NEXT-close fill (default 0.02):
            shares are sized off spot*(1+buffer) so a gap-up cannot reject the order for lack of funds.
            Symmetric with how BuyHold runs must be buffer-adjusted for fair comparison.
    """

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        super().__init__(params)
        self.signals: dict[str, int] = {str(d): int(a) for d, a in (self.params.get("signals") or [])}
        self.rv_window: int = int(self.params.get("rv_window", 63))
        self.target_vol: float = float(self.params.get("target_vol", 0.20))
        self.max_fraction: float = float(self.params.get("max_fraction_per_trade", 1.0))
        self.fill_buffer: float = float(self.params.get("fill_buffer", 0.02))

    # ------------------------------------------------------------------ helpers
    def _vol_scaled_amount(self, ctx: Any) -> float:
        """Cash to deploy this bar: equity * min(target/rv, 1), capped by buying power & max fraction."""
        rv = ctx.realized_vol(self.rv_window)
        scale = 1.0 if not (rv > 0) else min(self.target_vol / rv, 1.0)
        return ctx.portfolio.buying_power * scale * self.max_fraction

    # ------------------------------------------------------------------ main loop hook
    def on_bar(self, ctx: Any) -> list[Order]:
        """Emit orders for today's signal-map action; empty when nothing fires or warming up."""
        key = ctx.date.isoformat()
        action = self.signals.get(key)
        stock = Stock(ctx.symbol)

        if action == int(Action.SELL_ALL):
            # Long-only program: positions here are always >= 0 shares; shed everything.
            held = ctx.portfolio.positions.get(stock, 0)
            if not held or held <= 0:
                return []
            return [Order(legs=(Leg(stock, -abs(int(held))),), tag="ml-verdict-sellall")]

        if action != int(Action.BUY):
            return []                              # HOLD/WATCH/AVOID and non-map days stand aside

        amount = self._vol_scaled_amount(ctx)
        spot = float(ctx.quote(stock).mid)
        if amount <= 0 or spot <= 0:
            return []
        shares = int(amount / (spot * (1.0 + self.fill_buffer)))
        if shares <= 0:
            return []
        return [Order(legs=(Leg(stock, shares),), tag="ml-verdict-enter")]


def signals_from_json(path: str | None, inline: str | None = None) -> list[list[Any]]:
    """Parse the signal map from a JSON file path or an inline JSON string (CLI convenience).

    Args:
        path: Path to a JSON file containing ``[[date_iso, action], ...]``.
        inline: Raw JSON text alternative when no file is given.

    Returns:
        Plain list-of-pairs ready for :class:`MlSignalStrategy` params.
    """
    text = inline if inline is not None else open(path, "r").read()
    return json.loads(text)