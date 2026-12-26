"""DriftRevEngine — the etf-regime-unified strategy migrated to the sandbox.

Thesis: hold long-term-upward-drift assets through every regime and
monetize the expected reversion-to-the-mean drift around it — put
credit spreads for premium (capped risk), deep-ITM LEAPS at
dislocations with enhanced filters, and dip-cash staging for share
accumulation — all gated by a 5y log-regression z-score (residual σ),
with an IV/RV gate on new PCS entries (`pcs_iv_rv_min`).

Regime table (source of truth: the former ``etf-regime-unified``
skill, merged into ``drift-rev`` 2026-12-30; the original plan is
``.agents/plans/etf_regime_plan.md`):

=========================  =======================  ==================  =================
Regime                     PCS sleeve               LEAPS               Dip cash
=========================  =======================  ==================  =================
Extended (z ≥ +1.5)        -1.5σ/-2.0σ, 30-45 DTE   none                T-bill yield
Normal (-1.0 < z < +1.5)   -1.5σ/-2.0σ, 30-45 DTE   none                T-bill yield
Tier 1 dip (-2.0 < z ≤ -1.5)  -2.0σ/-2.5σ           none                30% at IBS < 0.20
Extreme (z ≤ -2.0)         paused (OTM-only rule)   enhanced filters    stage 70% at
                                                     (z ≤ -1.0)         -2.0σ/-2.5σ
=========================  =======================  ==================  =================

Synthetic-pricing caveats (documented, per the sandbox contract):

- **IV filters are logic tests, not valuations.** The chain has no real
  IV history, so IV/RV and IV rank are computed from the synthetic vol
  model (IV = model sigma; IV rank = percentile of current RV30 within
  the trailing year of RV30 — a proxy). Live proposals always use real
  RH chain numbers; this backtest only proves the gate logic fires.
- **Re-entry confirmation** is interpreted as: after a dip regime has
  been observed, the close trades back above the -1σ band at least
  once (knife caught / stabilized). LEAPS entries then require that
  confirmation plus z ≤ -1.0.
- **Diagonalize at 0σ** is simplified to closing the LEAPS when z ≥ 0
  (the old monolith's behavior) — no diagonal construction in v1.
- Stops are evaluated at closes (EOD discipline); no intraday stops.
- **Deep-OTM PCS friction is a synthetic artifact.** The chain's
  ``max($0.02, 2% of mid)`` half-spread floor dwarfs deep-OTM mid
  values (~1¢), so far-OTM spreads open near a net debit and each
  rolled lifecycle pays roughly the bid-ask friction (~$6-7/contract
  here) regardless of signal quality. Treat PCS sleeve P&L in
  synthetic runs as a logic check, not an edge estimate; the
  achievable-price (bid/ask) credit estimate keeps the take-profit
  comparison honest even so.
"""

from __future__ import annotations

from datetime import date as date_type
from typing import Any

import numpy as np

from src.sandbox.core.calendar import dte
from src.sandbox.core.types import Leg, Order, Option, Right, Stock
from src.sandbox.indicators.atr import atr as atr_of
from src.sandbox.indicators.atr import ibs as ibs_of
from src.sandbox.indicators.regime import Regime, RegimeEngine, RegimeState
from src.sandbox.strategies.base import Strategy
from src.sandbox.strategies.builders import (
    atr_contracts,
    spread_from_bands,
)
from src.sandbox.pricing.chain import find_strike_by_delta

# Regime → (short-strike band, long-strike band) for the PCS sleeve.
_PCS_BANDS = {
    Regime.EXTENDED: ("-1.5", "-2.0"),
    Regime.NORMAL: ("-1.5", "-2.0"),
    Regime.TIER1_DIP: ("-2.0", "-2.5"),
    Regime.EXTREME_DISLOCATION: None,  # paused by the OTM-only rule
}


class DriftRevEngine(Strategy):
    """Regime-gated drift mean-reversion program (single ticker).

    Params:
        core_fraction: Fraction of equity bought as the core hold
            (default 0.6).
        dip_cash_fraction: Fraction of equity reserved for dip staging
            (default 0.2).
        window_years: Regime regression window (default 5).
        pcs_min_dte / pcs_max_dte: PCS DTE window (default 30/45).
        pcs_roll_dte: Roll PCS at or below this DTE (default 21).
        pcs_tp_credit: Close PCS when buyback ≤ this × credit (default 0.5).
        pcs_iv_rv_min: Only open NEW spreads when short-leg IV / RV ≥
            this (default 0 = gate off). Open positions are still
            managed regardless of the gate.
        pcs_rv_window: Lookback (days) for the RV used in the IV/RV
            gate (default 30).
        leaps_enabled: Master switch for the LEAPS sleeve (default True;
            TSLA-style names pass False).
        leaps_z_max: Enter LEAPS when z ≤ this (default -1.0).
        leaps_delta: LEAPS target delta (default 0.80).
        leaps_min_dte / leaps_max_dte: LEAPS DTE window (default 400/900).
        leaps_iv_rv_max: IV/RV gate (default 1.1; NVDA 1.2).
        leaps_iv_rank_max: IV-rank gate (default 0.40; NVDA 0.50).
        leaps_stop_pct: Hard stop on LEAPS mid (default 0.45).
        leaps_time_stop_dte: Time stop (default 180).
        cooldown_bars: Bars between entries (default 10).
        atr_risk_pct / atr_cap_pct: ATR sizing (default 0.02 / 0.20).
    """

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        super().__init__(params)
        self.core_fraction: float = self.params.get("core_fraction", 0.6)
        self.dip_cash_fraction: float = self.params.get("dip_cash_fraction", 0.2)
        self.pcs_min_dte: int = self.params.get("pcs_min_dte", 30)
        self.pcs_max_dte: int = self.params.get("pcs_max_dte", 45)
        self.pcs_roll_dte: int = self.params.get("pcs_roll_dte", 21)
        self.pcs_tp_credit: float = self.params.get("pcs_tp_credit", 0.5)
        self.pcs_iv_rv_min: float = self.params.get("pcs_iv_rv_min", 0.0)
        self.pcs_rv_window: int = self.params.get("pcs_rv_window", 30)
        self.leaps_enabled: bool = self.params.get("leaps_enabled", True)
        self.leaps_z_max: float = self.params.get("leaps_z_max", -1.0)
        self.leaps_delta: float = self.params.get("leaps_delta", 0.80)
        self.leaps_min_dte: int = self.params.get("leaps_min_dte", 400)
        self.leaps_max_dte: int = self.params.get("leaps_max_dte", 900)
        self.leaps_iv_rv_max: float = self.params.get("leaps_iv_rv_max", 1.1)
        self.leaps_iv_rank_max: float = self.params.get("leaps_iv_rank_max", 0.40)
        self.leaps_stop_pct: float = self.params.get("leaps_stop_pct", 0.45)
        self.leaps_time_stop_dte: int = self.params.get("leaps_time_stop_dte", 180)
        self.cooldown_bars: int = self.params.get("cooldown_bars", 10)
        self.atr_risk_pct: float = self.params.get("atr_risk_pct", 0.02)
        self.atr_cap_pct: float = self.params.get("atr_cap_pct", 0.20)

        self._engine = RegimeEngine(window_years=self.params.get("window_years", 5.0))
        self._state: RegimeState | None = None
        self._bars = 0
        self._cooldown = 0
        self._core_bought = False
        self._pcs: dict[str, dict] = {}
        self._leaps: Option | None = None
        self._leaps_entry_mid = 0.0
        self._leaps_tag: str | None = None
        self._dip_seen = False
        self._reentry = False
        self._dip_deployed: dict[str, bool] = {
            "tier1": False,
            "extreme_20": False,
            "extreme_25": False,
        }

    # ------------------------------------------------------------------
    def on_bar(self, ctx: Any) -> list[Order]:
        """Run the regime-gated sleeve logic for one bar."""
        self._bars += 1
        self._cooldown = max(0, self._cooldown - 1)

        history = ctx.history()
        if len(history) < 60:
            return []  # not enough history to fit the regression
        closes = history["Close"].to_numpy(dtype=float)
        try:
            self._engine.fit(list(history.index), closes)
        except ValueError:
            return []
        spot = float(closes[-1])
        self._state = self._engine.state(spot)
        self._track_reentry(ctx, spot)

        orders: list[Order] = []
        orders.extend(self._core_sleeve(ctx, spot))
        orders.extend(self._pcs_sleeve(ctx, spot))
        orders.extend(self._leaps_sleeve(ctx, spot))
        orders.extend(self._dip_sleeve(ctx, spot, history))
        return orders

    # ------------------------------------------------------------------
    # Regime tracking
    # ------------------------------------------------------------------
    def _track_reentry(self, ctx: Any, spot: float) -> None:
        """Flag re-entry once a dip has been seen and price recovers
        above the -1σ band (falling-knife confirmation)."""
        assert self._state is not None
        if self._state.regime in (Regime.TIER1_DIP, Regime.EXTREME_DISLOCATION):
            self._dip_seen = True
        if self._dip_seen and not self._reentry:
            if spot > self._state.bands["-1.0"]:
                self._reentry = True

    # ------------------------------------------------------------------
    # Sleeves
    # ------------------------------------------------------------------
    def _core_sleeve(self, ctx: Any, spot: float) -> list[Order]:
        """Buy the core hold once, on the first fittable bar."""
        if self._core_bought:
            return []
        self._core_bought = True
        amount = ctx.portfolio.equity * self.core_fraction
        shares = int(amount / spot)
        if shares <= 0:
            return []
        return [Order(legs=(Leg(Stock(ctx.symbol), shares),), tag="drift-core")]

    def _pcs_sleeve(self, ctx: Any, spot: float) -> list[Order]:
        """Sell/roll/take-profit the regime-banded put credit spreads."""
        assert self._state is not None
        orders: list[Order] = []
        self._sync_pcs(ctx)

        for tag in list(self._pcs):
            close = self._pcs_exit_order(ctx, tag)
            if close is not None:
                orders.append(close)

        if self._pcs or orders or self._cooldown > 0:
            return orders

        bands = _PCS_BANDS.get(self._state.regime)
        if bands is None:
            return []  # extreme dislocation: PCS paused
        short_band = self._state.bands[bands[0]]
        # OTM-only rule: a short put is OTM only when its strike is
        # BELOW spot. Pause when the band sits at/above spot (the
        # strike would be ATM/ITM — e.g. after a crash drags spot
        # under the regression bands).
        if short_band >= spot:
            return []

        order = spread_from_bands(
            ctx.chain_builder,
            ctx.date,
            short_band,
            self._state.bands[bands[1]],
            contracts=1,
            min_dte=self.pcs_min_dte,
            max_dte=self.pcs_max_dte,
            tag=f"drift-pcs-{ctx.date.isoformat()}",
        )
        if order is None:
            return []
        short_leg, long_leg = order.legs
        # IV/RV entry gate: only sell premium when implied vol is rich
        # relative to recent realized vol. Existing spreads keep being
        # managed; only new entries are gated.
        if self.pcs_iv_rv_min > 0:
            rv = ctx.realized_vol(self.pcs_rv_window)
            if rv <= 0 or ctx.quote(short_leg.instrument).iv / rv < self.pcs_iv_rv_min:
                return []
        # Achievable-price credit: sells fill at bid, buys at ask. Using
        # mids here would overstate the credit for deep-OTM spreads
        # (where the spread floor dominates) and bias the take-profit
        # comparison, which buys back at ask/bid.
        sq_s = ctx.quote(short_leg.instrument)
        sq_l = ctx.quote(long_leg.instrument)
        est_credit = (sq_s.bid - sq_l.ask) * 100
        self._pcs[order.tag] = {
            "short": short_leg.instrument,
            "long": long_leg.instrument,
            "credit": est_credit,
        }
        return [order]

    def _sync_pcs(self, ctx: Any) -> None:
        """Drop tracked spreads whose short leg is no longer short."""
        for tag in list(self._pcs):
            if ctx.portfolio.position(self._pcs[tag]["short"]) >= 0:
                del self._pcs[tag]

    def _pcs_exit_order(self, ctx: Any, tag: str) -> Order | None:
        """Close a spread on take-profit or the 21-DTE roll rule."""
        info = self._pcs[tag]
        short: Option = info["short"]
        long: Option = info["long"]
        remaining = dte(ctx.date, short.expiry)
        short_quote = ctx.quote(short)
        buyback = (short_quote.ask - ctx.quote(long).bid) * 100

        roll = remaining <= self.pcs_roll_dte
        take_profit = info["credit"] > 0 and buyback <= self.pcs_tp_credit * info["credit"]
        if not (roll or take_profit):
            return None
        # Lifecycle orders reuse the entry tag so per-tag P&L is one
        # round trip (entry credit + exit debit grouped together).
        return Order(
            legs=(Leg(short, 1), Leg(long, -1)),
            tag=tag,
        )

    def _leaps_sleeve(self, ctx: Any, spot: float) -> list[Order]:
        """Entry (all four gates + ATR sizing) and exit management."""
        assert self._state is not None
        orders: list[Order] = []

        if self._leaps is not None:
            if ctx.portfolio.position(self._leaps) <= 0:
                self._leaps = None  # assigned/expired away
                self._leaps_entry_mid = 0.0
                self._leaps_tag = None
            else:
                quote = ctx.quote(self._leaps)
                remaining = dte(ctx.date, self._leaps.expiry)
                stop_hit = (
                    self._leaps_entry_mid > 0
                    and quote.mid <= self._leaps_entry_mid * (1.0 - self.leaps_stop_pct)
                )
                time_stop = remaining <= self.leaps_time_stop_dte
                line_take = self._state.z >= 0.0  # diagonalize simplification
                if stop_hit or time_stop or line_take:
                    orders.append(
                        Order(
                            legs=(Leg(self._leaps, -1),),
                            tag=self._leaps_tag or "drift-leaps-close",
                        )
                    )
                    self._leaps = None
                    self._leaps_tag = None
                return orders

        if not self.leaps_enabled or self._cooldown > 0:
            return orders
        if self._state.z > self.leaps_z_max or not self._reentry:
            return orders

        found = find_strike_by_delta(
            ctx.chain_builder,
            ctx.date,
            Right.CALL,
            self.leaps_delta,
            self.leaps_min_dte,
            self.leaps_max_dte,
        )
        if found is None:
            return []
        opt, _ = found
        quote = ctx.quote(opt)
        rv = ctx.realized_vol(30)
        if rv <= 0 or quote.iv / rv >= self.leaps_iv_rv_max:
            return []
        if self._iv_rank(ctx.history()) >= self.leaps_iv_rank_max:
            return []

        contracts = atr_contracts(
            ctx.portfolio.equity,
            atr_of(ctx.history(), 14),
            risk_pct=self.atr_risk_pct,
            cap_pct=self.atr_cap_pct,
            premium_per_share=quote.ask,
        )
        if contracts <= 0:
            return []
        self._leaps = opt
        self._leaps_entry_mid = quote.mid
        self._leaps_tag = f"drift-leaps-{ctx.date.isoformat()}"
        self._cooldown = self.cooldown_bars
        return [Order(legs=(Leg(opt, contracts),), tag=self._leaps_tag)]

    def _dip_sleeve(self, ctx: Any, spot: float, history) -> list[Order]:
        """Stage dip-cash into shares at regime bands / IBS triggers."""
        assert self._state is not None
        orders: list[Order] = []
        budget = ctx.portfolio.equity * self.dip_cash_fraction

        def buy(amount: float, tag: str) -> Order | None:
            shares = int(amount / spot)
            if shares <= 0:
                return None
            return Order(legs=(Leg(Stock(ctx.symbol), shares),), tag=tag)

        if self._state.regime is Regime.TIER1_DIP and not self._dip_deployed["tier1"]:
            if ibs_of(history) < 0.20:
                order = buy(budget * 0.30, f"drift-dip-t1-{ctx.date.isoformat()}")
                if order is not None:
                    self._dip_deployed["tier1"] = True
                    orders.append(order)

        if self._state.regime is Regime.EXTREME_DISLOCATION:
            if spot <= self._state.bands["-2.0"] and not self._dip_deployed["extreme_20"]:
                order = buy(budget * 0.35, f"drift-dip-e20-{ctx.date.isoformat()}")
                if order is not None:
                    self._dip_deployed["extreme_20"] = True
                    orders.append(order)
            if spot <= self._state.bands["-2.5"] and not self._dip_deployed["extreme_25"]:
                order = buy(budget * 0.35, f"drift-dip-e25-{ctx.date.isoformat()}")
                if order is not None:
                    self._dip_deployed["extreme_25"] = True
                    orders.append(order)
        return orders

    # ------------------------------------------------------------------
    # Synthetic IV-rank proxy
    # ------------------------------------------------------------------
    @staticmethod
    def _iv_rank(history) -> float:
        """Percentile of current RV30 within the trailing year of RV30.

        Synthetic proxy (documented caveat): the chain has no real IV
        history, so rank the current 30-day realized vol against its
        own trailing-year distribution.

        Args:
            history: OHLC frame (Close column), oldest first.

        Returns:
            Rank in [0, 1]; 0.5 when there is not enough history.
        """
        closes = history["Close"].to_numpy(dtype=float)
        if len(closes) < 60:
            return 0.5
        window = 30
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