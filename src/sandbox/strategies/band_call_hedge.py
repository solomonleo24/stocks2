"""BandCallHedge — buy dip calls at regression bands, IV-sized DTE, put hedge.

Thesis: for a strong-upward-drift name sitting below its 5y log-regression
channel, own convexity into the dislocation — long calls struck OTM with a
DTE window of 30–90 days whose *target tenor and size scale inversely with
the volatility percentile* (buy cheap, far-dated convexity when vol is
quiet; shrink and pull in when vol is rich), while selling short puts as a
partial hedge whose count scales with open call contracts and *volatility
percentile* (sell more hedge paper exactly when the credit is richest).

Entry ladder (z = residual-sigma z-score vs the 5y regression line):

- tranche 1 fires when ``z`` crosses down through ``entry_tier1_z``
  (default -1.0) and no calls are open;
- tranche 2 fires when ``z`` crosses down through ``entry_tier2_z``
  (default -1.5) while tranche 1 is still held.

Sizing / DTE via synthetic IV-percentile proxy (documented caveat, same
as ``DriftRevEngine._iv_rank``): the chain has no real IV history, so the
"IV percentile" ranks today's RV30 within its trailing year. Low percentile
→ target DTE near ``max_dte`` (90) at full size; high percentile → target
DTE near ``min_dte`` (30) at reduced size. The mapping is linear between
the two anchors and clamps outside.

Hedge sleeve: each bar recomputes the desired put count from open call
contracts × ``hedge_ratio_lo + iv_pct · (hedge_ratio_hi − hedge_ratio_lo)``
(rich vol ⇒ richer credit ⇒ more hedges). Puts snap to the nearest listed
strike below spot (OTM-only rule; strike defaults to the tier-2 band level).
Excess puts are trimmed; missing ones are added only while z stays in the
dip zone. Every naked short collateralizes at strike × 100 — the engine's
buying-power check caps how many fit.

Call exits (v1, no rolls): take profit at ``call_tp_mult`` × entry mid,
hard stop at ``call_stop_mult``, close everything when z recovers above
``exit_z`` or remaining DTE drops under ``call_exit_min_dte``. Hedge puts
close at ``hedge_tp_credit`` of their credit (or expire/assign through the
lifecycle); a closed cycle can re-hedge on later bars while calls remain.

Trend overlay (:class:`BandCallHedge` variants via params):

- ``trend_mode="long"`` (default): always bullish book — dip calls +
  short-put hedges, regardless of trend state.
- ``trend_mode="gate"``: entries only while EMA(``ema_fast``, default 20)
  >= EMA(``ema_slow``, default 200) (uptrend). Open positions are still
  managed; new tranches stand aside in downtrends.
- ``trend_mode="flip"``: when EMA200 > EMA20 (downtrend), the long/short
  legs swap — buy OTM **puts** struck ~2% below spot on the same band
  ladder (betting on dislocation continuation), with short **calls** above
  spot as the volatility-scaled credit sleeve instead of short puts. The
  z-exit rule applies to both sides: a recovery back toward the regression
  line closes the book either way.

Volatility-regime entry gates: ``entry_iv_min`` / ``entry_iv_max``
restrict NEW tranche entries to an RV-percentile band (e.g. quiet-vol-only
runs set ``entry_iv_max=0.5``); existing positions manage regardless.

Synthetic-pricing caveats (per the sandbox contract): flat-vol BS pricing
ignores real put/call skew (the hedge's premium is optimistic, and flip
mode leans harder on that optimism — real put skew makes dip-put buying
dearer than modeled), and the IV percentile is an RV-rank proxy, not real
IV rank. This backtest proves mechanics and relative behavior — quote
live RH chain numbers for any real proposal.
"""

from __future__ import annotations

from datetime import date as date_type
from datetime import timedelta
from typing import Any

import numpy as np

from src.sandbox.core.calendar import dte
from src.sandbox.core.types import Leg, Order, Option, Right, Stock
from src.sandbox.indicators.regime import RegimeEngine, RegimeState
from src.sandbox.strategies.base import Strategy
from src.sandbox.pricing.chain import find_strike_by_delta
from src.sandbox.strategies.builders import strike_by_band


class BandCallHedge(Strategy):
    """Band-triggered dip-call buying with volatility-scaled sizing/hedges."""

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        super().__init__(params)
        # --- entry / regime ---
        self.window_years: float = self.params.get("window_years", 5.0)
        self.entry_tier1_z: float = self.params.get("entry_tier1_z", -1.0)
        self.entry_tier2_z: float = self.params.get("entry_tier2_z", -1.5)
        self.exit_z: float = self.params.get("exit_z", 0.0)
        self.cooldown_bars: int = self.params.get("cooldown_bars", 5)
        # --- call tenor (IV-percentile mapped within this window) ---
        self.min_dte: int = self.params.get("min_dte", 30)
        self.max_dte: int = self.params.get("max_dte", 90)
        self.iv_lo_pctile: float = self.params.get("iv_lo_pctile", 0.25)
        self.iv_hi_pctile: float = self.params.get("iv_hi_pctile", 0.75)
        # --- sizing ---
        self.risk_budget_pct: float = self.params.get("risk_budget_pct", 0.15)
        self.premium_cap_pct: float = self.params.get("premium_cap_pct", 0.10)
        self.hedge_ratio_lo: float = self.params.get("hedge_ratio_lo", 0.34)
        self.hedge_ratio_hi: float = self.params.get("hedge_ratio_hi", 1.0)
        self.max_hedge_contracts: int = self.params.get("max_hedge_contracts", 3)
        # --- hedge strike / management ---
        self.hedge_band_key: str = self.params.get("hedge_band_key", "-1.5")
        self.hedge_tp_credit: float = self.params.get("hedge_tp_credit", 0.5)
        self.call_tp_mult: float = self.params.get("call_tp_mult", 2.0)
        self.call_stop_mult: float = self.params.get("call_stop_mult", 0.5)
        self.call_exit_min_dte: int = self.params.get("call_exit_min_dte", 14)
        self.rv_window: int = self.params.get("rv_window", 30)
        # --- trend overlay / vol-regime entry gates ---
        self.trend_mode: str = self.params.get("trend_mode", "long")
        self.ema_fast: int = self.params.get("ema_fast", 20)
        self.ema_slow: int = self.params.get("ema_slow", 200)
        self.entry_iv_min: float = self.params.get("entry_iv_min", 0.0)
        self.entry_iv_max: float = self.params.get("entry_iv_max", 1.0)

        self._engine = RegimeEngine(window_years=self.window_years)
        self._state: RegimeState | None = None
        self._prev_z: float | None = None
        self._cooldown = 0
        self._tier1_fired = False
        self._tier2_fired = False
        self._calls: dict[str, dict] = {}   # tag -> {opt, entry_mid, contracts}
        self._puts: dict[str, dict] = {}    # tag -> {opt, credit, short_strike}

    # ------------------------------------------------------------------
    def on_bar(self, ctx: Any) -> list[Order]:
        """One bar of band-call + hedge logic."""
        self._cooldown = max(0, self._cooldown - 1)
        history = ctx.history()
        closes = history["Close"].to_numpy(dtype=float)
        if len(closes) < 60:
            return []
        try:
            self._engine.fit(list(history.index), closes)
        except ValueError:
            return []
        spot = float(closes[-1])
        self._state = self._engine.state(spot)
        z = self._state.z
        direction = self._trend_direction(closes)

        # Prune tracked calls that were never filled (rejected) or are
        # already flat, so a rejection can't wedge the entry ladder.
        # (Entries issued last bar have filled by now — the harness fills
        # before on_bar.)
        for tag in list(self._calls):
            opt = self._calls[tag]["opt"]
            if ctx.portfolio.position(opt) <= 0:
                del self._calls[tag]

        orders: list[Order] = []
        orders.extend(self._manage_calls(ctx))
        orders.extend(self._entries(ctx, spot, z))
        orders.extend(self._hedge_sleeve(ctx, spot, z))

        self._prev_z = z
        return orders

    # ------------------------------------------------------------------
    # Entries (band-crossing ladder)
    # ------------------------------------------------------------------
    def _open_call_count(self) -> int:
        return sum(info["contracts"] for info in self._calls.values())

    def _trend_direction(self, closes: np.ndarray) -> int:
        """+1 bullish book / -1 bearish (swapped) book, per ``trend_mode``.

        Uptrend is EMA(fast) >= EMA(slow); the swap condition is exactly
        the user's ``EMA200 > EMA20``. Returns +1 in default long mode.
        """
        if self.trend_mode == "long":
            return 1
        if len(closes) < self.ema_slow + 10:
            return 1 if self.trend_mode == "long" else 0  # unknown trend: no entries in gate/flip
        fast = self._ema(closes, self.ema_fast)
        slow = self._ema(closes, self.ema_slow)
        if self.trend_mode == "gate":
            return 1 if fast >= slow else 0
        # flip: swapped legs on the downtrend side
        return 1 if fast >= slow else -1

    @staticmethod
    def _ema(values: np.ndarray, span: int) -> float:
        """Final value of an EMA with the given span over ``values``."""
        alpha = 2.0 / (span + 1.0)
        e = float(values[0])
        for v in values[1:]:
            e += alpha * (float(v) - e)
        return e

    def _entries(self, ctx: Any, spot: float, z: float) -> list[Order]:
        """Fire tranche 1 at the -1σ cross and tranche 2 at -1.5σ."""
        assert self._state is not None
        orders: list[Order] = []
        prev = self._prev_z
        flat_open = self._open_call_count() == 0
        direction = self._trend_direction(ctx.history()["Close"].to_numpy(dtype=float))

        if prev is None:
            return orders  # first fittable bar: no crossings yet

        want_tier1 = prev > self.entry_tier1_z >= z and not self._tier1_fired
        want_tier2 = (
            self._tier1_fired
            and not self._tier2_fired
            and ((prev > self.entry_tier2_z >= z) or (flat_open and z <= self.entry_tier2_z))
        )
        if self._open_call_count() == 0:
            # fully exited cycle resets the ladder on a fresh dip
            self._tier1_fired = False
            self._tier2_fired = False

        target_tranche = 1 if want_tier1 else (2 if want_tier2 else None)
        if target_tranche is None or self._cooldown > 0:
            return orders
        # Trend overlay: gate mode stands aside in downtrends; flip mode
        # swaps legs (direction -1 buys puts); unknown trend blocks both.
        if direction == 0:
            return orders
        side = direction  # +1 call book / -1 put book (flip)

        iv_pctile = self.iv_percentile(ctx.history())
        # Volatility-regime entry gates (quiet-only / rich-only variants).
        if not (self.entry_iv_min <= iv_pctile <= self.entry_iv_max):
            return orders
        contracts = self._size_calls(ctx, spot, iv_pctile, side)
        opt = self._pick_long_leg(ctx, iv_pctile, side)
        if contracts <= 0 or opt is None:
            return orders

        quote = ctx.quote(opt)
        leg_name = "call" if side > 0 else "put"
        tag = f"bch-{leg_name}-t{target_tranche}-{ctx.date.isoformat()}"
        self._calls[tag] = {
            "opt": opt,
            "right": opt.right,
            "entry_mid": max(quote.mid, 1e-9),
            "contracts": contracts,
        }
        if target_tranche == 1:
            self._tier1_fired = True
        else:
            self._tier2_fired = True
        self._cooldown = self.cooldown_bars
        orders.append(Order(legs=(Leg(opt, contracts),), tag=tag))
        # Hedge paper follows the call within the same bar.
        orders.extend(self._hedge_sleeve(ctx, spot, z, extra_orders=True))
        return orders

    def _size_calls(self, ctx: Any, spot: float, iv_pctile: float, side: int = 1) -> int:
        """Budget-scaled contract count; rich vol shrinks size."""
        equity = ctx.portfolio.equity
        budget = equity * self.risk_budget_pct
        # linear size taper across the same percentile anchors as DTE:
        # full size in quiet vol, half in rich vol.
        t = (iv_pctile - self.iv_lo_pctile) / max(self.iv_hi_pctile - self.iv_lo_pctile, 1e-9)
        t = min(max(t, 0.0), 1.0)
        scale = 1.0 - 0.5 * t
        dte_target = self._target_dte(iv_pctile)
        ref_expiry = ctx.date + timedelta(days=int(round(dte_target)))
        right = Right.CALL if side > 0 else Right.PUT
        found = self._nearest_call_strike(ctx, ref_expiry, right)
        if found is None:
            return 0
        premium = ctx.quote(found).ask * 100
        cap = equity * self.premium_cap_pct
        by_budget = int(budget / max(premium, 1e-9))
        by_cap = int(cap / max(premium, 1e-9))
        base = min(by_budget, by_cap)
        return max(0, int(base * scale))

    def _pick_long_leg(self, ctx: Any, iv_pctile: float, side: int = 1) -> Option | None:
        """OTM long leg at the IV-percentile target DTE (calls up, puts down)."""
        right = Right.CALL if side > 0 else Right.PUT
        target = self._target_dte(iv_pctile)
        expiries: dict[date_type, None] = {}
        for opt in ctx.chain_builder.chain(ctx.date, self.min_dte - 5, self.max_dte + 5):
            if opt.right is not right:
                continue
            span = dte(ctx.date, opt.expiry)
            if self.min_dte <= span <= self.max_dte:
                expiries.setdefault(opt.expiry, None)
        if not expiries:
            return None
        best = min(expiries, key=lambda e: abs(dte(ctx.date, e) - target))
        spot = float(ctx.history()["Close"].iloc[-1])
        level = spot * (1.02 if side > 0 else 0.98)  # ~2% OTM on the book's side
        return strike_by_band(ctx.chain_builder, ctx.date, level, right,
                              dte(ctx.date, best), dte(ctx.date, best)) or \
               self._nearest_call_strike(ctx, best, right)

    def _nearest_call_strike(self, ctx: Any, expiry: date_type, right: Right) -> Option | None:
        """Listed contract at ``expiry`` whose strike sits nearest a level."""
        spot = float(ctx.history()["Close"].iloc[-1])
        lo = dte(ctx.date, expiry)
        return strike_by_band(
            ctx.chain_builder, ctx.date, spot * (0.98 if right is Right.PUT else 1.02),
            right, max(lo - 5, 0), lo + 5,
        )

    def _target_dte(self, iv_pctile: float) -> int:
        """Map IV percentile to target call DTE within [min, max].

        Quiet vol ⇒ far-dated convexity while it's cheap; rich vol ⇒ pull
        the tenor in toward the floor and rely on gamma instead of vega.
        """
        span = self.max_dte - self.min_dte
        if iv_pctile <= self.iv_lo_pctile:
            t = 0.0
        elif iv_pctile >= self.iv_hi_pctile:
            t = 1.0
        else:
            t = (iv_pctile - self.iv_lo_pctile) / max(self.iv_hi_pctile - self.iv_lo_pctile, 1e-9)
        return int(round(self.max_dte - t * span))

    # ------------------------------------------------------------------
    # Call management
    # ------------------------------------------------------------------
    def _manage_calls(self, ctx: Any) -> list[Order]:
        """TP / stop / z-recovery / time exits on open calls."""
        orders: list[Order] = []
        for tag in list(self._calls):
            info = self._calls[tag]
            opt: Option = info["opt"]
            qty = ctx.portfolio.position(opt)
            if qty <= 0:
                del self._calls[tag]
                continue
            quote = ctx.quote(opt)
            remaining = dte(ctx.date, opt.expiry)
            mid = quote.mid
            tp = mid >= info["entry_mid"] * self.call_tp_mult
            stop = mid <= info["entry_mid"] * (1.0 - self.call_stop_mult)
            line = self._state is not None and self._state.z >= self.exit_z
            time_out = remaining <= self.call_exit_min_dte
            if tp or stop or line or time_out:
                orders.append(Order(legs=(Leg(opt, -qty),), tag=tag))
                del self._calls[tag]
        return orders

    # ------------------------------------------------------------------
    # Hedge sleeve (short puts, IV-scaled count)
    # ------------------------------------------------------------------
    def _hedge_sleeve(self, ctx: Any, spot: float, z: float, extra_orders: bool = False) -> list[Order]:
        """Reconcile open hedge puts toward the desired IV-scaled count."""
        assert self._state is not None
        orders: list[Order] = []
        calls_open = self._open_call_count()

        # sync away closed/expired/assigned puts
        for tag in list(self._puts):
            info = self._puts[tag]
            short_qty = ctx.portfolio.position(info["opt"])
            if short_qty >= 0:
                del self._puts[tag]
                continue
            quote = ctx.quote(info["opt"])
            buyback = max(quote.ask, 1e-9)
            tp_hit = info["credit"] > 0 and buyback <= self.hedge_tp_credit * info["credit"]
            near_expiry = dte(ctx.date, info["opt"].expiry) <= 3
            if tp_hit or near_expiry:
                orders.append(Order(legs=(Leg(info["opt"], -short_qty),), tag=tag))
                del self._puts[tag]

        if calls_open == 0 and not self._puts:
            return orders

        # Hedge leg mirrors the open book: long calls → short puts below
        # spot; long puts (flip mode) → short calls above spot.
        rights = {info["right"] for info in self._calls.values()}
        hedge_right = Right.CALL if rights == {Right.PUT} else Right.PUT

        iv_pctile = self.iv_percentile(ctx.history())
        ratio = self.hedge_ratio_lo + iv_pctile * (self.hedge_ratio_hi - self.hedge_ratio_lo)
        desired = min(int(round(calls_open * ratio)), self.max_hedge_contracts)
        held = sum(-ctx.portfolio.position(i["opt"]) for i in self._puts.values())
        # Only ADD hedge paper on bars where a call was just entered
        # ("short puts at each call") — continuous re-adding churns fills
        # and friction after every rejection/TP. Trims always allowed.
        may_add = extra_orders and z <= self.entry_tier1_z

        diff = desired - held
        if diff < 0 and not extra_orders:
            excess = min(-diff, held)
            # buy back the highest-mark (most expensive) puts first
            ranked = sorted(self._puts, key=lambda t: ctx.quote(self._puts[t]["opt"]).mark, reverse=True)
            for tag in ranked[:excess]:
                qty = -ctx.portfolio.position(self._puts[tag]["opt"])
                orders.append(Order(legs=(Leg(self._puts[tag]["opt"], qty),), tag=tag))
                del self._puts[tag]
        elif diff > 0 and may_add:
            # Put hedges snap to the tier-2 band (OTM below spot); call
            # hedges (flip mode) sit ~3% above spot / ~0.25Δ. Deep
            # dislocations can push bands off the grid — fall back to a
            # delta-listed contract rather than pricing synthetically.
            if hedge_right is Right.PUT:
                hedge_level = min(self._state.bands[self.hedge_band_key], spot * 0.97)
                hedge_opt = strike_by_band(
                    ctx.chain_builder, ctx.date, hedge_level, Right.PUT, 25, max(self.min_dte, 30),
                )
                if hedge_opt is None or hedge_opt.strike >= spot:
                    found = find_strike_by_delta(
                        ctx.chain_builder, ctx.date, Right.PUT, 0.25, 25, max(self.min_dte, 45),
                    )
                    hedge_opt = found[0] if found is not None else None
            else:
                hedge_opt = strike_by_band(
                    ctx.chain_builder, ctx.date, spot * 1.03, Right.CALL, 25, max(self.min_dte, 30),
                )
                if hedge_opt is None or hedge_opt.strike <= spot:
                    found = find_strike_by_delta(
                        ctx.chain_builder, ctx.date, Right.CALL, 0.25, 25, max(self.min_dte, 45),
                    )
                    hedge_opt = found[0] if found is not None else None
            n_to_sell = min(diff, self.max_hedge_contracts - held)
            bp_avail = float(ctx.portfolio.buying_power)
            for k in range(max(n_to_sell, 0)):
                opt = hedge_opt
                if opt is None:
                    break
                quote = ctx.quote(opt)
                tag = f"bch-hedge-{ctx.date.isoformat()}-{k}"
                short_strike = opt.strike
                credit = quote.bid * 100
                # Buying-power check matching the broker: post-trade cash
                # minus collateral must stay ≥ 0. Selling locks strike×100
                # and pays only the credit, so net headroom change is
                # credit − strike×100 (≤ 0 → consumes headroom).
                bp_after = bp_avail - (short_strike * 100 - credit)
                if credit <= 0 or bp_after < 0:
                    break
                bp_avail = bp_after
                orders.append(Order(legs=(Leg(opt, -1),), tag=tag))
                self._puts[tag] = {"opt": opt, "credit": credit, "short_strike": short_strike}
        return orders

    # ------------------------------------------------------------------
    # Synthetic IV-percentile proxy (RV rank — documented caveat)
    # ------------------------------------------------------------------
    def iv_percentile(self, history) -> float:
        """Percentile of current RV30 within the trailing year of RV30."""
        closes = history["Close"].to_numpy(dtype=float)
        window = self.rv_window
        if len(closes) < window + 40:
            return 0.5
        series = []
        for i in range(window + 1, len(closes) + 1):
            seg = closes[i - window - 1 : i]
            rets = np.log(seg[1:] / seg[:-1])
            series.append(float(rets.std(ddof=1) * np.sqrt(252)))
        series = np.asarray(series[-252:], dtype=float)
        if len(series) < 20:
            return 0.5
        current = series[-1]
        return float(np.mean(series <= current))