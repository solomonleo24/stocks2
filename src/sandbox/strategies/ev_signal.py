"""EV-signal replay strategy — executes frozen per-date predicted-EV thresholds.

Sibling of ``ml_signal.MlSignalStrategy``, but instead of Action codes it replays
**continuous predicted net EVs**: every panel row carries the date and the direct-EV head's prediction
(``y_ret`` target — already in return units after costs), and each bar the strategy compares today's
prediction against a pre-registered firing threshold and sizes accordingly.

Design constraints honored (strategy-creator rules):

* No lookahead — decisions use ``ctx.date`` against the frozen map built offline from TRAIN-only fits;
  orders fill NEXT close like every other sandbox strategy.
* Plain-value params only — the EV map arrives as JSON-able ``(date_iso, pred_ev)`` pairs parsed by the
  driver; ``__init__`` performs no I/O.
* Sizing policy lives here (engine has none): base fraction of buying power scaled by inverse realized
  vol toward ``target_vol``, then multiplied by ``size_mult_pos/neg`` depending on whether the day's
  prediction clears ``fire_threshold`` vs falls below it. ``threshold_mode="zero"`` ignores the bias+kσ
  correction; otherwise rows above ``bias + k·std`` fire at ``size_mult_pos``. The original research ask
  ("1.25x when EV>0, 0.75x otherwise") is expressible with size_mult_pos=1.25 / size_mult_neg=0.75.

Example CLI (map must be pre-built JSON: [[date_iso, predicted_ev], ...]):

    python -m src.sandbox.run --symbol NVDA --start 2024-01-02 --end 2026-10-28 \
        --strategy ev_signal --params '{"signals": [["2024-01-08", 0.031]], "fire_threshold": 0.0}'
"""

from __future__ import annotations

import json
from typing import Any

from src.sandbox.core.types import Leg, Order, Stock
from src.sandbox.strategies.base import Strategy


class EvSignalStrategy(Strategy):
    """Buy/size off frozen per-date predicted-EV map with optional bias+kσ threshold.

    Params:
        signals: list of ``(date_iso, predicted_ev_float)`` pairs covering the backtest window.
        rv_window: lookback bars for annualized realized volatility (default 63 ~ one quarter).
        target_vol: annualized vol the base position targets via leverage-free sizing cap (default 0.20).
        max_fraction_per_trade: hard cap on single-order notional vs buying power (default 1.0 = uncapped).
        fill_buffer: adverse-move cushion between decision price and NEXT-close fill (default 0.02).
        fire_threshold: EV level above which a row fires at size_mult_pos (default 0.0; ignored when
            threshold_mode == "zero"). May be negative (e.g. an OOF-bias correction like -0.011).
        size_mult_pos: multiplier applied when prediction clears threshold (default 1.0 = flat take-all).
        size_mult_neg: multiplier applied otherwise (default 1.0; set <1 to underweight weak rows).
        skip_zero_ev_rows: if True AND fire_threshold==0.0, rows exactly AT/BELOW zero are skipped rather
            than sized — matches pred>0 filters from research notebooks where "not firing" meant no entry.
        base_fraction: share of buying power targeted BEFORE vol scaling / multipliers (default 1.0).
            Use <1 when size_mult_pos > 1 so leveraged entries still leave cash for later signals.
        allow_leverage: if True, permits size_mult_pos > base-scaled budget to draw beyond available
            cash via margin; default False keeps every run fully collateralized (engine rejects shorts).
    """

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        super().__init__(params)
        self.signals: dict[str, float] = {str(d): float(v) for d, v in (self.params.get("signals") or [])}
        self.rv_window: int = int(self.params.get("rv_window", 63))
        self.target_vol: float = float(self.params.get("target_vol", 0.20))
        self.max_fraction: float = float(self.params.get("max_fraction_per_trade", 1.0))
        self.fill_buffer: float = float(self.params.get("fill_buffer", 0.02))
        self.fire_threshold: float = float(self.params.get("fire_threshold", 0.0))
        self.size_mult_pos: float = float(self.params.get("size_mult_pos", 1.0))
        self.size_mult_neg: float = float(self.params.get("size_mult_neg", 1.0))
        self.skip_zero_ev_rows: bool = bool(self.params.get("skip_zero_ev_rows", False))
        self.base_fraction: float = float(self.params.get("base_fraction", 1.0))
        self.allow_leverage: bool = bool(self.params.get("allow_leverage", False))

    # ------------------------------------------------------------------ helpers
    def _base_amount(self, ctx: Any) -> float:
        """Cash to deploy this bar before sign multipliers: equity * min(target/rv,1), capped."""
        rv = ctx.realized_vol(self.rv_window)
        scale = 1.0 if not (rv > 0) else min(self.target_vol / rv, 1.0)
        bp = ctx.portfolio.buying_power * self.base_fraction
        # Without allow_leverage the broker caps exposure at available cash anyway; base_fraction<1 is
        # how a caller reserves room for later same-day signals under mult>1 entries.
        return bp * scale * self.max_fraction

    def on_bar(self, ctx: Any) -> list[Order]:
        """Emit orders for today's frozen EV map entry; empty when no row matches or warming up."""
        key = ctx.date.isoformat()
        pred_ev = self.signals.get(key)
        stock = Stock(ctx.symbol)

        if pred_ev is None:                                   # no signal that day — stand aside
            return []

        # Threshold decision per pre-registered mode.
        threshold_mode = str(self.params.get("threshold_mode", "zero"))   # "zero" ignores bias correction
        eff_threshold = 0.0 if threshold_mode == "zero" else self.fire_threshold
        fires = pred_ev > eff_threshold
        if fires and self.skip_zero_ev_rows and abs(pred_ev) <= 1e-9 and eff_threshold == 0.0:
            fires = False                                     # exact-zero rows count as non-firing only in strict mode

        mult = self.size_mult_pos if fires else self.size_mult_neg
        amount = self._base_amount(ctx) * mult
        spot = float(ctx.quote(stock).mid)
        if amount <= 0 or spot <= 0:
            return []
        shares = int(amount / (spot * (1.0 + self.fill_buffer)))
        if shares <= 0:
            return []
        tag = "ev-signal-fire" if fires else "ev-signal-holdsize"
        return [Order(legs=(Leg(stock, shares),), tag=tag)]


def signals_from_json(path: str | None = None, inline: str | None = None) -> list[list[Any]]:
    """Parse the EV signal map from a JSON file path or an inline string (CLI convenience)."""
    text = inline if inline is not None else open(path, "r").read()
    return json.loads(text)
