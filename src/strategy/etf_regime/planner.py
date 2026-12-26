"""Sleeve planner — live, advisory trade proposals per regime.

Maps the fitted regime + stored option chain into concrete sleeve
proposals: put credit spreads at sigma-band strikes (short leg at the
band, long leg half a sigma lower), covered calls, deep-ITM LEAPS, and
staged dip-cash deployment. Premiums and deltas are Black-Scholes
estimates off the chain's IV (fallback: RV + the per-ETF variance-risk
premium). **Advisory only** — proposals are for
human approval, never order placement (AGENTS.md).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from src.backtest.bs import bs_delta, bs_price, prob_itm_short_put
from src.strategy.etf_regime.regime import Regime, RegimeState
from src.technical.options_stats import OptionsSnapshot


@dataclass
class RegimeConfig:
    """Per-ETF tunables for the regime-income strategy.

    All values are plain (picklable) so the config round-trips through
    the permutation harness and config files. Defaults follow the
    strategy table in ``.agents/plans/etf_regime_plan.md``.
    """

    # Regression / regime
    window_years: float = 5.0
    extended_z: float = 1.5
    normal_lo_z: float = -1.0
    tier1_z: float = -2.0

    # Put credit spreads (short put at the band, long put width_sigma lower)
    pcs_delta_max: float = 0.25         # Max delta for short leg (conservative)
    pcs_dte_min: int = 30               # Min DTE for entry (was 20-30)
    pcs_dte_normal: tuple[int, int] = (30, 45)
    pcs_dte_tier1: tuple[int, int] = (30, 45)  # Aligned with normal
    pcs_dte_dislocation: tuple[int, int] = (30, 45)  # Aligned with normal
    pcs_width_sigma: float = 0.5        # long strike = short band - 0.5σ
    tp_fraction: float = 0.50           # 50% take-profit on net credit
    tp_multiple_max: float = 2.0        # Exit at 2.0× credit received (was 1.5×-2.0×)
    roll_dte: int = 21                  # roll spreads at 21 DTE

    # Covered calls (extended regime, optional)
    cc_delta: tuple[float, float] = (0.10, 0.15)
    cc_share_fraction: float = 0.25     # on 25% of held shares

    # LEAPS (extreme dislocation)
    leaps_delta: float = 0.80
    leaps_min_years: float = 2.0
    leaps_cap_pct: float = 0.20         # 15–20% of portfolio cap (deprecated, using ATR sizing)
    leaps_stop_pct: float = 0.45        # -40% to -50% hard stop (midpoint)
    leaps_time_stop_dte: int = 180
    leaps_buy_z: float = 1.0            # Buy LEAPS at z <= -1.0σ (was -2.0σ)
    leaps_iv_rv_max: float = 1.1        # Only buy when IV/RV < 1.1 (low vol regime)
    leaps_iv_rank_max: float = 0.40     # Only buy when IV Rank < 40% (historically cheap)
    leaps_use_atr: bool = True          # Use ATR-based sizing for LEAPS
    leaps_reentry_required: bool = True # Wait for price to close back above -1σ (avoid falling knife)

    # Dip-cash staging
    dip_deploy_tier1: float = 0.30      # deploy 30% on fast exhaustion
    dip_strikes: tuple[float, float] = (-2.0, -2.5)  # staged σ touches
    ibs_exhaust: float = 0.20           # fast-exhaustion IBS trigger

    # Pricing / carry
    vrp: float = 0.03                   # variance-risk premium (PER ETF)
    tbill_rate: float = 0.04            # idle-cash yield / BS risk-free
    strike_increment: float = 1.0       # listed strike grid (SPY = $1)
    contract_multiplier: int = 100

    # Backtester allocation (see src.backtest.options_backtest)
    core_fraction: float = 0.70         # initial core equity deployment
    pcs_allocation_pct: float = 0.10    # share of reserve committed to spreads (reduced from 0.50)
    allow_cc: bool = False              # covered calls disabled (minimal impact)
    allow_leaps: bool = True            # LEAPS in extreme dislocation
    core_trend_gate: bool = False       # sell core on negative slope (table
                                        # says hold 100% in every regime)


@dataclass
class SleeveProposal:
    """One advisory sleeve proposal for the current regime.

    Attributes:
        structure: "put_credit_spread", "covered_call", "leaps", or
            "cash_deploy".
        regime: Regime the proposal belongs to.
        strike: Short-leg strike (None for staged cash-deploy levels).
        long_strike: Long-leg strike (put credit spreads only).
        width: Short minus long strike (spreads only).
        max_loss: Width minus net credit — the capped risk per share.
        level: Sigma-band price level anchoring the short strike, if any.
        expiration: Suggested expiration (YYYY-MM-DD) or "" for
            backtest-synthetic / level-based proposals.
        dte: Calendar days to the suggested expiration (0 if n/a).
        target_delta: The delta the short leg targets.
        est_delta: BS delta of the short strike (None if unpriced).
        est_premium: Net credit per share (None if unpriced).
        pop: Approx probability the short leg expires worthless
            (full credit kept).
        pop_profit: Approx probability of any profit (price above the
            breakeven short strike - credit).
        size_pct: Fraction of the deployable sleeve this proposal uses.
        rationale: Human-readable rule citation.
        notes: Extra execution/monitoring notes.
    """

    structure: str
    regime: Regime
    strike: Optional[float] = None
    long_strike: Optional[float] = None
    width: Optional[float] = None
    max_loss: Optional[float] = None
    level: Optional[float] = None
    expiration: str = ""
    dte: float = 0.0
    target_delta: Optional[float] = None
    est_delta: Optional[float] = None
    est_premium: Optional[float] = None
    pop: Optional[float] = None
    pop_profit: Optional[float] = None
    size_pct: float = 0.0
    rationale: str = ""
    notes: str = ""

    def to_dict(self) -> dict:
        """Serialize to a JSON-friendly dict.

        Returns:
            Dict representation with the regime value as a string.
        """
        return {
            "structure": self.structure,
            "regime": self.regime.value,
            "strike": self.strike,
            "long_strike": self.long_strike,
            "width": self.width,
            "max_loss": self.max_loss,
            "level": self.level,
            "expiration": self.expiration,
            "dte": self.dte,
            "target_delta": self.target_delta,
            "est_delta": self.est_delta,
            "est_premium": self.est_premium,
            "pop": self.pop,
            "pop_profit": self.pop_profit,
            "size_pct": self.size_pct,
            "rationale": self.rationale,
            "notes": self.notes,
        }


class SleevePlanner:
    """Build sleeve proposals from a fitted regime state + chain snapshot.

    Args:
        config: Per-ETF :class:`RegimeConfig` tunables.
    """

    def __init__(self, config: Optional[RegimeConfig] = None) -> None:
        self.config = config or RegimeConfig()

    def plan(
        self,
        state: RegimeState,
        snapshot: Optional[OptionsSnapshot],
        rv: Optional[float] = None,
        spot: Optional[float] = None,
    ) -> list[SleeveProposal]:
        """Propose sleeve actions for the current regime.

        Args:
            state: Fitted :class:`RegimeState` (z, regime, bands).
            snapshot: Live chain snapshot (None → level-only proposals,
                premiums via RV + VRP when ``spot`` is given).
            rv: Annualized realized vol (fallback pricing input).
            spot: Current underlying price (fallback when the snapshot
                has no spot / no chain at all).

        Returns:
            List of :class:`SleeveProposal` for the regime's rules.
        """
        cfg = self.config
        sigma = self._pricing_sigma(snapshot, rv)
        if snapshot is None and spot is not None:
            # Chain-less pricing: synthesize a spot-only pseudo-snapshot
            # so premium/POP estimates still render (no strikes/DTE from
            # a real chain — flagged as synthetic in the proposal).
            snapshot = OptionsSnapshot(ticker=state_ticker(state), as_of="",
                                       spot=float(spot))
        proposals: list[SleeveProposal] = []

        if state.regime is Regime.EXTENDED:
            proposals.append(self._put_credit_spread(
                state, snapshot, sigma, dte_range=cfg.pcs_dte_normal,
                band_k=-1.5, delta_target=cfg.pcs_delta_extended))
            mid_cc = sum(cfg.cc_delta) / 2
            proposals.append(self._covered_call(state, snapshot, sigma, mid_cc))

        elif state.regime is Regime.NORMAL:
            p = self._put_credit_spread(
                state, snapshot, sigma, dte_range=cfg.pcs_dte_normal,
                band_k=-1.5, delta_target=cfg.pcs_delta_normal)
            p.notes = (f"50% take-profit at {cfg.tp_fraction:.0%} of net credit; "
                       f"roll at {cfg.roll_dte} DTE; capped loss, no assignment.")
            proposals.append(p)

        elif state.regime is Regime.TIER1_DIP:
            proposals.append(self._put_credit_spread(
                state, snapshot, sigma, dte_range=cfg.pcs_dte_tier1,
                band_k=-2.0, delta_target=cfg.pcs_delta_tier1))
            proposals.append(SleeveProposal(
                structure="cash_deploy", regime=state.regime,
                level=state.bands["-2.0"], size_pct=cfg.dip_deploy_tier1,
                rationale=(f"Tier-1 dip: deploy {cfg.dip_deploy_tier1:.0%} of dip "
                           f"reserve on fast exhaustion (IBS < {cfg.ibs_exhaust})"),
                notes="Conditional — fires only when IBS confirms exhaustion.",
            ))

        else:  # EXTREME_DISLOCATION
            pcs = self._put_credit_spread(
                state, snapshot, sigma, dte_range=cfg.pcs_dte_dislocation,
                band_k=-2.0, delta_target=cfg.pcs_delta_tier1)
            pcs.notes = ("Compressed DTE; PAUSE new spreads if already over-allocated "
                         "(max-loss margin vs reserve).")
            proposals.append(pcs)
            proposals.append(self._leaps(state, snapshot, sigma))
            for k in cfg.dip_strikes:
                proposals.append(SleeveProposal(
                    structure="cash_deploy", regime=state.regime,
                    level=state.bands[f"{k}"], size_pct=(1.0 - cfg.dip_deploy_tier1)
                    / len(cfg.dip_strikes),
                    rationale=(f"Extreme dislocation: staged deploy on {k}σ touch "
                               f"(remaining {1.0 - cfg.dip_deploy_tier1:.0%} of reserve)"),
                ))
        return proposals

    # --- Structure builders ---------------------------------------------

    def _put_credit_spread(
        self,
        state: RegimeState,
        snapshot: Optional[OptionsSnapshot],
        sigma: float,
        dte_range: tuple[int, int],
        band_k: float,
        delta_target: float,
    ) -> SleeveProposal:
        """Put credit spread proposal at a sigma-band strike.

        Short put at the regime's band (``band_k`` sigma), long put
        ``pcs_width_sigma`` below it — the tested -2.0σ / -2.5σ grid at
        the default 0.5 width. When a chain matches, both strikes come
        from the listed grid; otherwise both are rounded band levels and
        the proposal is flagged synthetic.

        Args:
            state: Fitted regime state.
            snapshot: Optional live chain.
            sigma: Pricing vol (annualized).
            dte_range: (min, max) DTE window for this regime.
            band_k: Sigma multiple of the short-strike band (e.g. -2.0).
            delta_target: Delta cross-check for the short strike.

        Returns:
            Put-credit-spread :class:`SleeveProposal`.
        """
        cfg = self.config
        target_dte = int(round(sum(dte_range) / 2))
        short_level = state.line * float(np.exp(band_k * state.sigma))
        long_level = state.line * float(np.exp(
            (band_k - cfg.pcs_width_sigma) * state.sigma))
        expiration, dte = "", 0.0
        short_strike = self._round_strike(short_level)
        long_strike = self._round_strike(long_level)
        if long_strike >= short_strike:  # degenerate width — widen one increment
            long_strike = short_strike - cfg.strike_increment
        est_delta: Optional[float] = None
        est_credit: Optional[float] = None
        width: Optional[float] = None
        max_loss: Optional[float] = None
        pop: Optional[float] = None
        pop_profit: Optional[float] = None

        synthetic = True
        if snapshot is not None and snapshot.spot:
            exp = snapshot.nearest_expiration(float(target_dte))
            if exp is not None:
                expiration = exp
                dte = _dte_between(snapshot.as_of, exp)
                listed_short = self._pick_strike(snapshot, exp, "put", short_level)
                listed_long = self._pick_strike(snapshot, exp, "put", long_level)
                if listed_short is not None:
                    short_strike = listed_short
                if listed_long is not None and listed_long < short_strike:
                    long_strike = listed_long
                synthetic = listed_short is not None and listed_long is not None
            # Price at the real DTE when a chain matched, else the window
            # midpoint (synthetic estimate, flagged in notes).
            tau = (dte if dte > 0 else float(target_dte)) / 365.0
            p_short = bs_price(snapshot.spot, short_strike, cfg.tbill_rate,
                               sigma, tau, "put")
            p_long = bs_price(snapshot.spot, long_strike, cfg.tbill_rate,
                              sigma, tau, "put")
            est_credit = max(p_short - p_long, 0.0)
            est_delta = bs_delta(snapshot.spot, short_strike, cfg.tbill_rate,
                                 sigma, tau, "put")
            width = short_strike - long_strike
            max_loss = max(width - est_credit, 0.0)
            pop = 1.0 - prob_itm_short_put(snapshot.spot, short_strike, sigma,
                                           tau, cfg.tbill_rate)
            breakeven = short_strike - est_credit
            pop_profit = (
                1.0 - prob_itm_short_put(snapshot.spot, breakeven, sigma, tau,
                                         cfg.tbill_rate)
                if breakeven > 0 else pop
            )

        return SleeveProposal(
            structure="put_credit_spread", regime=state.regime,
            strike=short_strike, long_strike=long_strike, width=width,
            max_loss=max_loss, level=short_level, expiration=expiration,
            dte=dte, target_delta=delta_target, est_delta=est_delta,
            est_premium=est_credit, pop=pop, pop_profit=pop_profit,
            size_pct=0.0,  # sized by reserve allocation at execution time
            rationale=(f"{state.regime.value}: put credit spread at -σ band "
                       f"({dte_range[0]}–{dte_range[1]} DTE window), long leg "
                       f"{cfg.pcs_width_sigma}σ lower"),
            notes=(
                f"~{pop:.0%} prob of keeping the full credit, "
                f"~{pop_profit:.0%} of any profit; capped loss = width - credit "
                "(no assignment)"
                + (" (synthetic strikes/DTE — no listed chain)" if synthetic else "")
                if pop is not None
                else "Premium unpriced — no spot available"
            ),
        )

    def _covered_call(
        self,
        state: RegimeState,
        snapshot: Optional[OptionsSnapshot],
        sigma: float,
        delta_target: float,
    ) -> SleeveProposal:
        """Optional covered-call proposal (extended regime).

        Args:
            state: Fitted regime state.
            snapshot: Optional live chain.
            sigma: Pricing vol.
            delta_target: Midpoint of the CC delta band.

        Returns:
            Covered-call :class:`SleeveProposal`.
        """
        cfg = self.config
        if snapshot is None or not snapshot.spot:
            return SleeveProposal(
                structure="covered_call", regime=state.regime,
                target_delta=delta_target,
                size_pct=cfg.cc_share_fraction,
                rationale="Extended: optional CC on 25% of shares (no spot — unpriced)",
            )
        exp = snapshot.nearest_expiration(30.0)
        strike: Optional[float] = None
        if exp is not None:
            strike = self._pick_strike_by_delta(snapshot, exp, "call", delta_target)
        dte = _dte_between(snapshot.as_of, exp) if exp else 0.0
        premium = (
            bs_price(snapshot.spot, strike, cfg.tbill_rate, sigma, max(dte, 1) / 365.0, "call")
            if strike is not None else None
        )
        return SleeveProposal(
            structure="covered_call", regime=state.regime, strike=strike,
            expiration=exp or "", dte=dte, target_delta=delta_target,
            est_delta=(bs_delta(snapshot.spot, strike, cfg.tbill_rate, sigma,
                                max(dte, 1) / 365.0, "call")
                       if strike is not None else None),
            est_premium=premium, size_pct=cfg.cc_share_fraction,
            rationale=(f"Extended (z ≥ {cfg.extended_z}): optional CC on "
                       f"{cfg.cc_share_fraction:.0%} of shares"),
            notes="Optional — skip if share count < lot size.",
        )

    def _leaps(
        self,
        state: RegimeState,
        snapshot: Optional[OptionsSnapshot],
        sigma: float,
    ) -> SleeveProposal:
        """Deep-ITM LEAPS proposal for extreme dislocation.

        Strike solved so BS delta ≈ config.leaps_delta at 2y tenor
        (bisection); the live chain rarely lists 2y expirations, so the
        proposal is priced synthetically and flagged.

        Args:
            state: Fitted regime state.
            snapshot: Optional live chain (used only for spot).
            sigma: Pricing vol.

        Returns:
            LEAPS :class:`SleeveProposal`.
        """
        cfg = self.config
        spot = snapshot.spot if snapshot is not None else None
        if spot is None or spot <= 0:
            return SleeveProposal(
                structure="leaps", regime=state.regime,
                target_delta=cfg.leaps_delta, size_pct=cfg.leaps_cap_pct,
                rationale="Extreme: 2+yr ITM LEAPS (no spot available)",
                notes=f"Cap {cfg.leaps_cap_pct:.0%}; stop -{cfg.leaps_stop_pct:.0%}; "
                      f"time stop {cfg.leaps_time_stop_dte} DTE; diagonalize at 0σ.",
            )
        tau = cfg.leaps_min_years
        # Bisection: delta decreases as strike rises → find K with delta = target.
        lo, hi = spot * 0.3, spot * 3.0
        for _ in range(60):
            mid = (lo + hi) / 2
            if bs_delta(spot, mid, cfg.tbill_rate, sigma, tau, "call") > cfg.leaps_delta:
                lo = mid
            else:
                hi = mid
        strike = self._round_strike((lo + hi) / 2)
        premium = bs_price(spot, strike, cfg.tbill_rate, sigma, tau, "call")
        return SleeveProposal(
            structure="leaps", regime=state.regime, strike=strike,
            expiration="", dte=tau * 365, target_delta=cfg.leaps_delta,
            est_delta=cfg.leaps_delta, est_premium=premium,
            size_pct=cfg.leaps_cap_pct,
            rationale=(f"Extreme: {tau:.0f}y ITM call, {cfg.leaps_delta:.0%}Δ, "
                       f"capped at {cfg.leaps_cap_pct:.0%}"),
            notes=(f"Hard stop -{cfg.leaps_stop_pct:.0%} vs cost; "
                   f"{cfg.leaps_time_stop_dte}-DTE time stop; diagonalize at 0σ. "
                   "Synthetic BS pricing — verify real 2y chain before trading."),
        )

    # --- Helpers ----------------------------------------------------------

    def _pricing_sigma(
        self, snapshot: Optional[OptionsSnapshot], rv: Optional[float]
    ) -> float:
        """Pricing vol = chain IV preferred, else RV, plus the VRP.

        Args:
            snapshot: Optional live chain snapshot.
            rv: Annualized realized vol fallback.

        Returns:
            Annualized vol (decimal) including the per-ETF VRP.
        """
        cfg = self.config
        base: Optional[float] = None
        if snapshot is not None:
            base = snapshot.iv30 or snapshot.atm_iv
        if base is None:
            base = rv
        if base is None:
            base = 0.15  # last-resort placeholder; flagged in output
        return float(base) + cfg.vrp

    def _round_strike(self, level: float) -> float:
        """Round a price level to the listed strike grid.

        Args:
            level: Raw price level.

        Returns:
            Nearest strike-grid price.
        """
        inc = self.config.strike_increment
        return round(round(level / inc) * inc, 2)

    def _pick_strike(
        self, snapshot: OptionsSnapshot, expiration: str, otype: str, target: float
    ) -> Optional[float]:
        """Listed strike closest to a target price level.

        Args:
            snapshot: Live chain snapshot.
            expiration: Expiration to search.
            otype: "call" or "put".
            target: Target price level.

        Returns:
            Nearest listed strike, or None if the chain lacks the leg.
        """
        frame = snapshot.chain_for(expiration)
        if frame is None:
            return None
        legs = frame[frame["option_type"] == otype]
        if legs.empty:
            return None
        strikes = legs["strike"].to_numpy(dtype=float)
        idx = int(np.argmin(np.abs(strikes - target)))
        return float(strikes[idx])

    def _pick_strike_by_delta(
        self, snapshot: OptionsSnapshot, expiration: str, otype: str, target_delta: float
    ) -> Optional[float]:
        """Listed strike whose BS delta is closest to a target delta.

        Args:
            snapshot: Live chain snapshot.
            expiration: Expiration to search.
            otype: "call" or "put".
            target_delta: Target delta magnitude (positive).

        Returns:
            Best strike, or None if the chain lacks the leg.
        """
        cfg = self.config
        frame = snapshot.chain_for(expiration)
        if frame is None or not snapshot.spot:
            return None
        legs = frame[(frame["option_type"] == otype) & frame["implied_volatility"].notna()]
        if legs.empty:
            return None
        dte = max(_dte_between(snapshot.as_of, expiration), 1) / 365.0
        best_strike: Optional[float] = None
        best_dist = float("inf")
        sigma_fallback = cfg.vrp + 0.15
        for _, row in legs.iterrows():
            iv = float(row["implied_volatility"]) or sigma_fallback
            d = abs(bs_delta(snapshot.spot, float(row["strike"]), cfg.tbill_rate,
                             iv, dte, otype))
            dist = abs(d - target_delta)
            if dist < best_dist:
                best_dist = dist
                best_strike = float(row["strike"])
        return best_strike


def state_ticker(state: RegimeState) -> str:
    """Ticker placeholder for synthetic snapshots (planner is ticker-agnostic).

    Args:
        state: The regime state (no ticker field).

    Returns:
        Empty string — snapshots built here carry no chain data anyway.
    """
    return ""


def _dte_between(snapshot_ts: str, expiration: str) -> float:
    """Calendar days from the snapshot timestamp to an expiration.

    Args:
        snapshot_ts: ISO timestamp of the chain snapshot.
        expiration: Expiration date (YYYY-MM-DD).

    Returns:
        Days to expiry (negative if already past).
    """
    from datetime import datetime, timezone

    from src.technical.options_stats import _dte_from

    return _dte_from(snapshot_ts, expiration)


__all__ = ["RegimeConfig", "SleeveProposal", "SleevePlanner"]