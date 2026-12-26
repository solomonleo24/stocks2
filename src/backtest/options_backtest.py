"""Options-aware walk-forward backtester for the ETF regime strategy.

Extends the equity-engine contract (``run_backtest``: open/close
evaluations, refit at every bar's close, no lookahead) with an option
position sleeve: put credit spreads (short put at the sigma band, long
put half a sigma lower) with 50% take-profit on the net credit / 21-DTE
roll / capped-loss expiry settlement (no assignment), covered calls, and
deep-ITM LEAPS with hard and time stops, on top of the core equity hold
and a T-bill-yielding reserve.

**Synthetic pricing (plan decision #5A).** yfinance stores no historical
chains, so premiums are Black-Scholes quotes off the rolling realized-vol
path plus a per-ETF variance-risk premium (``RegimeConfig.vrp``), with
strikes on the sigma-band grid — not live listed strikes. This backtests
the *mechanics and economics* of the sleeve, not real IV dynamics; the
forward chain corpus (stored by the CLI on every run) is the path to
real-data validation later.

Documented simplifications:
    - Expirations are synthetic: DTE windows map to the first bar on or
      after entry + DTE calendar days.
    - "Diagonalize at 0σ" is modeled as closing the LEAPS at its BS mark
      when z >= 0 (no spread construction in v1).
    - Options are managed at bar closes (MOC); LEAPS stops are also
      checked at the open (gap protection).
    - No commissions/slippage (matches the equity engine's convention).
    - Core-sleeve sales (trend gate) close against the most recent open
      core trade row (average-basis accounting).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Optional

import numpy as np
import pandas as pd

from src.backtest.bs import bs_delta, bs_price
from src.backtest.engine import TRADING_DAYS_PER_YEAR, _validate_data, technical_from_bars
from src.strategy.etf_regime.planner import RegimeConfig
from src.strategy.etf_regime.regime import Regime, RegimeState
from src.strategy.etf_regime.strategy import EtfRegimeStrategy

LOOKBACK_MARGIN_BARS = 63

# Skip option sales quoting below this per-share premium (net credit for
# spreads) — deep-OTM quotes at dislocation strikes can round to ~zero
# and would churn the ledger for no economic gain.
MIN_PREMIUM = 0.05


@dataclass
class _OptionLeg:
    """One open option position in the sleeve ledger.

    Attributes:
        structure: "put_credit_spread" or "covered_call" (short) or
            "leaps" (long).
        option_type: "put" or "call".
        strike: Short-leg strike (the spread's short put; the CC strike;
            the LEAPS strike).
        long_strike: Long-leg strike (put credit spreads only).
        contracts: Number of contracts (×100 shares each).
        entry_bar: Bar index of entry.
        expiry_bar: Bar index of settlement (None → open-ended).
        entry_premium: Per-share premium paid (long) or net credit
            received (short).
        collateral: Cash reserved as max-loss margin for spreads
            (released at close).
        called_shares: Shares pledged to a covered call.
    """

    structure: str
    option_type: str
    strike: float
    contracts: int
    entry_bar: int
    expiry_bar: Optional[int]
    entry_premium: float
    long_strike: Optional[float] = None
    collateral: float = 0.0
    called_shares: int = 0


@dataclass
class _OptionTrade:
    """A closed option position (ledger row).

    Attributes:
        structure: Structure name.
        entry_time / exit_time: Bar timestamps.
        strike: Short-leg strike.
        long_strike: Long-leg strike (put credit spreads only).
        width: Short minus long strike (spreads only).
        contracts: Contracts traded.
        entry_premium / exit_premium: Per-share premiums (net credit at
            entry for spreads; exit = buy-back price or settlement value).
        pl: Total P&L in USD (short legs include premium + settlement).
        outcome: "tp", "roll", "expired_otm", "expired_itm",
            "expired_itm_capped", "called_away", "stop", "time_stop",
            "diagonalize", or "eod".
        margin: Max-loss margin reserved at entry for spreads (0 for CCs /
            LEAPS) — the per-trade loss bound: pl >= -margin.
    """

    structure: str
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    strike: float
    contracts: int
    entry_premium: float
    exit_premium: float
    pl: float
    outcome: str
    long_strike: Optional[float] = None
    width: Optional[float] = None
    margin: float = 0.0


@dataclass
class OptionsBacktestResult:
    """Result of :func:`run_options_backtest`.

    Attributes:
        ticker: Ticker symbol.
        equity_curve: End-of-bar equity series (cash + reserved collateral
            + shares×close + long options − short options).
        trades: DataFrame of closed core-equity trades.
        option_trades: DataFrame of closed option positions.
        stats: Headline stats (return, CAGR, Sharpe, max DD, premiums,
            ITM expiries).
        open_positions: Summary of positions still open at data end.
    """

    ticker: str
    equity_curve: pd.Series
    trades: pd.DataFrame
    option_trades: pd.DataFrame
    stats: dict
    open_positions: list[dict] = field(default_factory=list)
    dip_opens: list = field(default_factory=list)

    def summary(self) -> str:
        """Return a human-readable one-screen summary.

        Returns:
            Multi-line summary string.
        """
        s = self.stats
        lines = [
            f"=== {self.ticker} options backtest ===",
            f"  period:        {s['start'].date()} → {s['end'].date()}",
            f"  return:        {s['return_pct']:+.1f}%  "
            f"(buy&hold {s['benchmark_return_pct']:+.1f}%)",
            f"  annualized:    {s['annualized_return_pct']:+.1f}%",
            f"  Sharpe:        {s['sharpe']:.2f}",
            f"  max drawdown:  {s['max_drawdown_pct']:.1f}%",
            f"  core trades:   {s['n_core_trades']}   "
            f"option trades: {s['n_option_trades']}",
            f"  premiums:      ${s['premiums_collected']:,.0f} collected / "
            f"${s['premiums_paid']:,.0f} paid back",
            f"  ITM expiries:  {s['n_itm_expiries']} (capped)   "
            f"called away: {s['n_called_away']}",
            f"  equity final:  ${s['equity_final']:,.0f}",
        ]
        return "\n".join(lines)


class _OptionsBacktester:
    """Bar-loop state machine for the regime options sleeve.

    One instance per run/ticker. Mirrors ``run_backtest``'s evaluation
    contract: opens evaluated on the prior bar's fitted state, refit at
    every bar's close, close evaluations see the current bar.

    Args:
        config: Per-ETF :class:`RegimeConfig` tunables.
        strategy: Core-sleeve strategy (provides the refit + trend gate).
        cash: Initial capital in USD.
        index: Bar timestamps (DatetimeIndex), used for synthetic
            expirations and trade logs.
    """

    def __init__(
        self,
        config: RegimeConfig,
        strategy: EtfRegimeStrategy,
        cash: float,
        index: pd.DatetimeIndex,
    ) -> None:
        self.cfg = config
        self.strategy = strategy
        self.index = index
        self.cash = float(cash)
        self.start_cash = float(cash)

        # Rolling fit window (dates + closes), capped like the engine.
        self.dates_buf: deque[str] = deque()
        self.closes_buf: deque[float] = deque()
        self.capacity = self._fit_capacity()

        # Position state.
        self.shares = 0
        self.core_bought = False
        self.reserve_deployed_tier1 = False
        self.deployed_levels: set[float] = set()
        self.prev_price: Optional[float] = None
        
        # LEAPS state tracking
        self.leaps_below_sigma: bool = False  # Track if we've been below -1σ
        self.leaps_entry_armed: bool = False  # Ready to enter after re-entry

        # Option ledger.
        self.open_legs: list[_OptionLeg] = []
        self.option_trades: list[_OptionTrade] = []
        self.core_trades: list[dict] = []
        # Timestamps of core_dip deployments (the core sleeve's ledger only
        # closes rows on trend-gate sells, which rarely fire — this list is
        # the audit trail of dip-buy activity for window stats).
        self.dip_opens: list[pd.Timestamp] = []
        self.premiums_collected = 0.0
        self.premiums_paid = 0.0
        self.n_itm_expiries = 0
        self.n_called_away = 0

        self.equity_values: list[float] = []
        self.exposure_flags: list[int] = []
        self.fitted = False
        self.state: Optional[RegimeState] = None

    # --- Fit / window ----------------------------------------------------

    def _fit_capacity(self) -> Optional[int]:
        """Rolling-window capacity in bars (window years + margin).

        Returns:
            Max bars retained in the fit window, or None if unbounded.
        """
        years = self.strategy.required_lookback_years
        if not years:
            return None
        return int(years * TRADING_DAYS_PER_YEAR) + LOOKBACK_MARGIN_BARS

    def refit(self, ticker: str = "") -> None:
        """Refit the strategy on the rolling window.

        Args:
            ticker: Ticker for the Technical snapshot (cosmetic).
        """
        technical = technical_from_bars(
            ticker,
            np.asarray(self.dates_buf, dtype=object),
            np.asarray(self.closes_buf, dtype=float),
        )
        try:
            self.strategy.fit(technical)
            self.fitted = True
        except ValueError:
            # Insufficient data (warmup) — stay flat until it fits.
            self.fitted = False
        self.state = None
        if self.fitted:
            try:
                self.state = self.strategy.engine.state(float(self.closes_buf[-1]))
            except (RuntimeError, ValueError):
                # Degenerate sigma (perfectly smooth series) or bad price —
                # treat as unfitted until the window produces a real fit.
                self.fitted = False

    def realized_vol(self, lookback: int = 20) -> Optional[float]:
        """Annualized RV over the window's most recent closes.

        Args:
            lookback: Number of daily returns.

        Returns:
            Annualized RV, or None if the window is too short.
        """
        arr = np.asarray(self.closes_buf, dtype=float)
        if len(arr) < lookback + 1:
            return None
        recent = arr[-(lookback + 1):]
        returns = np.diff(recent) / recent[:-1]
        return float(np.std(returns, ddof=1) * math.sqrt(TRADING_DAYS_PER_YEAR))

    def pricing_sigma(self) -> Optional[float]:
        """RV(20) + the per-ETF variance-risk premium, or None.

        Returns:
            Annualized vol (decimal) including VRP, or None during
            warmup.
        """
        rv = self.realized_vol()
        return None if rv is None else rv + self.cfg.vrp
    
    def _get_current_iv(self) -> Optional[float]:
        """Get current IV estimate (using RV + VRP as proxy).
        
        Returns:
            Annualized IV (decimal), or None if unavailable.
        """
        # In backtest, we use RV + VRP as a proxy for IV
        # This is a simplification - in live trading, this would come from option chains
        return self.pricing_sigma()
    
    def _calculate_iv_rank(self, bar: int, lookback: int = 252) -> Optional[float]:
        """Calculate IV Rank (percentile of current IV in historical range).
        
        IV Rank = (Current IV - Min IV) / (Max IV - Min IV) over lookback period
        
        Args:
            bar: Current bar index.
            lookback: Lookback period in bars (default 252 = 1 year).
            
        Returns:
            IV Rank in [0, 1], or None if insufficient data.
        """
        if bar < lookback:
            return None
        
        # Get historical IV (using RV + VRP as proxy)
        iv_history = []
        for i in range(bar - lookback, bar + 1):
            # Calculate RV at this point in history
            arr = np.asarray(self.closes_buf, dtype=float)
            if len(arr) < 21:
                continue
            recent = arr[-21:] if i == bar else arr[:-(len(arr) - i - 1)][-21:]
            if len(recent) < 21:
                continue
            returns = np.diff(recent) / recent[:-1]
            rv = float(np.std(returns, ddof=1) * math.sqrt(TRADING_DAYS_PER_YEAR))
            iv = rv + self.cfg.vrp
            iv_history.append(iv)
        
        if len(iv_history) < 50:  # Need minimum data
            return None
        
        current_iv = iv_history[-1]
        min_iv = min(iv_history)
        max_iv = max(iv_history)
        
        if max_iv <= min_iv:
            return 0.5  # Neutral if no variation
        
        iv_rank = (current_iv - min_iv) / (max_iv - min_iv)
        return max(0.0, min(1.0, iv_rank))

    def _stamp(self, bar: int) -> pd.Timestamp:
        """Timestamp for a bar index.

        Args:
            bar: Bar index.

        Returns:
            The bar's timestamp.
        """
        return self.index[bar]
    
    def _calculate_atr(self, bar: int, period: int = 14) -> Optional[float]:
        """Calculate ATR (Average True Range) for position sizing.
        
        Args:
            bar: Current bar index.
            period: ATR period (default 14).
            
        Returns:
            ATR value, or None if insufficient data.
        """
        # Get OHLC data from the frame
        # For simplicity, we'll use close-to-close volatility as a proxy
        # In a full implementation, we'd need High/Low data
        if bar < period:
            return None
        
        # Use the closes buffer to calculate a proxy ATR
        # This is a simplification - in production, we'd use actual High/Low
        arr = np.asarray(self.closes_buf, dtype=float)
        if len(arr) < period + 1:
            return None
        
        # Simple proxy: average true range ≈ daily volatility × price
        recent = arr[-period:]
        returns = np.diff(recent) / recent[:-1]
        daily_vol = float(np.std(returns, ddof=1))
        current_price = arr[-1]
        
        # ATR proxy ≈ daily vol × price
        atr_proxy = daily_vol * current_price
        return atr_proxy

    # --- Bar loop hooks ----------------------------------------------------

    def on_open(self, price: float, bar: int) -> None:
        """Open evaluation: gap protection on LEAPS stops only.

        Args:
            price: Bar open.
            bar: Bar index.
        """
        for leg in list(self.open_legs):
            if leg.structure != "leaps":
                continue
            value = self._bs_value(leg, price, bar)
            if value is not None and value <= leg.entry_premium * (
                1.0 - self.cfg.leaps_stop_pct
            ):
                self._close_leap(leg, bar, value, "stop")

    def on_close(self, price: float, bar: int, highs: np.ndarray,
                 lows: np.ndarray, ticker: str = "") -> None:
        """Close evaluation: carry accrual, core deployment, sleeve rules.

        Args:
            price: Bar close.
            bar: Bar index.
            highs: Full-frame high array (for IBS).
            lows: Full-frame low array (for IBS).
            ticker: Ticker for refit snapshots (cosmetic).
        """
        # T-bill carry on idle cash (once per bar).
        self.cash *= 1.0 + self.cfg.tbill_rate / TRADING_DAYS_PER_YEAR

        if not self.fitted or self.state is None:
            self.prev_price = price
            return

        regime = self.state.regime

        # Initial core purchase: deploy core_fraction of starting cash.
        if not self.core_bought and self.cash > 0:
            units = int(self.start_cash * self.cfg.core_fraction // price)
            if units >= 1:
                cost = units * price
                self.cash -= cost
                self.shares += units
                self.core_bought = True
                self._log_core("core", bar, units, price)

        # Optional core trend gate (off by default — the table holds 100%).
        if (
            self.cfg.core_trend_gate
            and self.shares > 0
            and self.strategy.engine.slope < 0
        ):
            self._sell_core(self.shares, bar, price)

        self._manage_options(bar, price)
        self._open_sleeve(bar, price, regime)
        self._deploy_reserve(bar, price, regime, highs, lows)

        self.prev_price = price

    # --- Core sleeve -------------------------------------------------------

    def _log_core(self, structure: str, bar: int, units: int, price: float) -> None:
        """Append an open core-equity trade row.

        Args:
            structure: "core" or "core_dip".
            bar: Entry bar.
            units: Shares.
            price: Entry price.
        """
        self.core_trades.append({
            "entry_time": self._stamp(bar), "exit_time": None,
            "structure": structure, "size": units,
            "entry_price": price, "exit_price": None, "pl": None, "pl_pct": None,
        })

    def _sell_core(self, units: int, bar: int, price: float) -> None:
        """Sell core shares against the most recent open core row.

        Args:
            units: Shares to sell.
            bar: Bar index.
            price: Fill price.
        """
        units = min(units, self.shares)
        if units <= 0:
            return
        for trade in reversed(self.core_trades):
            if trade["exit_time"] is None:
                entry = float(trade["entry_price"])
                trade["exit_time"] = self._stamp(bar)
                trade["exit_price"] = price
                trade["pl"] = (price - entry) * units
                trade["pl_pct"] = (price / entry - 1.0) * 100.0
                break
        self.cash += units * price
        self.shares -= units

    def _deploy_reserve(self, bar: int, price: float, regime: Regime,
                        highs: np.ndarray, lows: np.ndarray) -> None:
        """Stage dip-cash deployment per the regime table.

        Tier-1 dip: 30% of reserve on fast exhaustion (IBS < threshold).
        Extreme: remaining reserve in stages on fresh -2.0σ / -2.5σ
        touches (price crossing the band between evaluations). Staged
        levels re-arm once z reclaims above -1.5σ.

        Args:
            bar: Bar index.
            price: Bar close.
            regime: Current regime.
            highs: Full-frame high array.
            lows: Full-frame low array.
        """
        cfg = self.cfg
        if self.state is None:
            return

        if regime is Regime.TIER1_DIP and not self.reserve_deployed_tier1:
            ibs = _ibs_at(highs, lows, price, bar)
            if ibs is not None and ibs < cfg.ibs_exhaust:
                self._deploy(cfg.dip_deploy_tier1, bar, price)
                self.reserve_deployed_tier1 = True
            return

        if regime is Regime.EXTREME_DISLOCATION and self.prev_price is not None:
            for k in cfg.dip_strikes:
                level = self.strategy.band_level(k)
                if level is None or k in self.deployed_levels:
                    continue
                if self.prev_price > level >= price:
                    remaining = 1.0 - cfg.dip_deploy_tier1
                    self._deploy(remaining / len(cfg.dip_strikes), bar, price)
                    self.deployed_levels.add(k)

        if self.state.z > -1.5 and (self.deployed_levels or self.reserve_deployed_tier1):
            self.deployed_levels.clear()
            self.reserve_deployed_tier1 = False

    def _deploy(self, fraction: float, bar: int, price: float) -> None:
        """Buy shares with ``fraction`` of current reserve cash.

        Args:
            fraction: Fraction of available cash to deploy.
            bar: Bar index.
            price: Fill price.
        """
        units = int(self.cash * fraction // price)
        if units < 1:
            return
        cost = units * price
        self.cash -= cost
        self.shares += units
        self.dip_opens.append(self._stamp(bar))
        self._log_core("core_dip", bar, units, price)

    # --- Option sleeve -------------------------------------------------------

    def _open_sleeve(self, bar: int, price: float, regime: Regime) -> None:
        """Open new spreads / CCs / LEAPS per the regime rules.

        Args:
            bar: Bar index.
            price: Bar close.
            regime: Current regime.
        """
        cfg = self.cfg
        if not self.fitted or self.state is None:
            return
        sigma = self.pricing_sigma()
        if sigma is None:
            return

        if not any(l.structure == "put_credit_spread" for l in self.open_legs):
            self._maybe_sell_pcs(bar, price, regime, sigma)

        if (
            cfg.allow_cc
            and regime is Regime.EXTENDED
            and not any(l.structure == "covered_call" for l in self.open_legs)
        ):
            self._maybe_sell_cc(bar, price, sigma)

        # LEAPS: buy at z <= -1.0σ with IV/RV < 1.1 AND IV Rank < 40%
        # Wait for re-entry (price closes back above -1σ) to avoid falling knife
        if (
            cfg.allow_leaps
            and not any(l.structure == "leaps" for l in self.open_legs)
            and self.state is not None
        ):
            z = self.state.z
            
            # Track if we've been below -1σ (for re-entry logic)
            if z <= -cfg.leaps_buy_z:
                self.leaps_below_sigma = True
                self.leaps_entry_armed = False
            elif self.leaps_below_sigma and z > -cfg.leaps_buy_z:
                # Price has closed back above -1σ — arm the entry
                self.leaps_entry_armed = True
            
            # Check if we should enter
            should_enter = False
            if cfg.leaps_reentry_required:
                # Re-entry mode: wait for price to close back above -1σ
                if self.leaps_entry_armed:
                    should_enter = True
            else:
                # Touch mode: enter immediately when below -1σ
                if z <= -cfg.leaps_buy_z:
                    should_enter = True
            
            if should_enter:
                # Check IV/RV filter (only buy when IV is low relative to RV)
                iv = self._get_current_iv()
                rv = self.realized_vol()
                if iv is not None and rv is not None and rv > 0:
                    iv_rv_ratio = iv / rv
                    if iv_rv_ratio < cfg.leaps_iv_rv_max:
                        # Check IV Rank filter (only buy when IV is historically cheap)
                        iv_rank = self._calculate_iv_rank(bar)
                        if iv_rank is not None and iv_rank < cfg.leaps_iv_rank_max:
                            self._maybe_buy_leaps(bar, price, sigma)

    def _maybe_sell_pcs(self, bar: int, price: float, regime: Regime,
                        sigma: float) -> None:
        """Sell a put credit spread at the regime's band strike.

        Short put: -1.5σ band (extended/normal) or -2.0σ band (tier-1 /
        dislocation); long put: ``pcs_width_sigma`` below the short band.
        DTE: regime window midpoint. Sized against ``pcs_allocation_pct``
        of reserve cash using max-loss margin (width - net credit); paused
        when the margin would exceed available cash, and when the short
        strike is already at/below the current price (OTM-only — a deep-ITM
        spread is a financing position whose max-loss sizing diverges).

        Survivability: the reserved margin (plus the credit received) fully
        funds the worst-case settlement outflow (width), so cash never goes
        negative and an ITM expiry can never hurt beyond width - credit.

        Args:
            bar: Bar index.
            price: Bar close.
            regime: Current regime.
            sigma: Pricing vol (RV + VRP).
        """
        cfg = self.cfg
        if regime is Regime.EXTENDED or regime is Regime.NORMAL:
            k, dte_range = -1.5, cfg.pcs_dte_normal
        elif regime is Regime.TIER1_DIP:
            k, dte_range = -2.0, cfg.pcs_dte_tier1
        else:
            k, dte_range = -2.0, cfg.pcs_dte_dislocation

        short_level = self.strategy.band_level(k)
        long_level = self.strategy.band_level(k - cfg.pcs_width_sigma)
        if short_level is None or long_level is None:
            return
        short_strike = round(short_level, 2)
        long_strike = round(long_level, 2)
        if long_strike >= short_strike:
            return
        # OTM-only rule: a short strike already at/below the current price
        # is a near-certain max-loss financing position (credit ~ width),
        # where max-loss sizing diverges (margin per contract -> 0, so
        # contract counts explode on synthetic pricing). The regime table
        # pauses short premium at dislocation for the same reason — the
        # backward-looking band stays above a crashed price for months.
        if price <= short_strike:
            return
        
        # Enforce minimum DTE (30+ days)
        dte = int(round(sum(dte_range) / 2))
        if dte < cfg.pcs_dte_min:
            dte = cfg.pcs_dte_min
        
        tau = dte / 365.0

        # Check delta constraint (max 0.25 delta for short leg)
        short_delta = abs(bs_delta(price, short_strike, cfg.tbill_rate, sigma, tau, "put"))
        if short_delta > cfg.pcs_delta_max:
            return  # Delta too high, skip this spread
        
        credit = (bs_price(price, short_strike, cfg.tbill_rate, sigma, tau, "put")
                  - bs_price(price, long_strike, cfg.tbill_rate, sigma, tau, "put"))
        if credit < MIN_PREMIUM:
            return
        width = short_strike - long_strike
        max_loss = max(width - credit, 0.0)
        per_contract_margin = max_loss * self.cfg.contract_multiplier
        if per_contract_margin <= 0:
            return

        available = self.cash * cfg.pcs_allocation_pct
        contracts = int(available // per_contract_margin)
        if contracts < 1:
            return
        margin = per_contract_margin * contracts
        if margin > self.cash:
            contracts = int(self.cash // per_contract_margin)
            if contracts < 1:
                return
            margin = per_contract_margin * contracts

        self.cash -= margin  # reserve max-loss margin (pre-funds settlement)
        credit_total = credit * self.cfg.contract_multiplier * contracts
        self.cash += credit_total
        self.premiums_collected += credit_total
        self.open_legs.append(_OptionLeg(
            structure="put_credit_spread", option_type="put",
            strike=short_strike, long_strike=long_strike,
            contracts=contracts, entry_bar=bar,
            expiry_bar=self._expiry_bar(bar, dte),
            entry_premium=credit, collateral=margin,
        ))

    def _maybe_sell_cc(self, bar: int, price: float, sigma: float) -> None:
        """Sell a covered call on 25% of held shares (extended regime).

        Strike solved so BS delta matches the CC delta-band midpoint at
        30 DTE (synthetic — no listed grid in the backtest).

        Args:
            bar: Bar index.
            price: Bar close.
            sigma: Pricing vol (RV + VRP).
        """
        cfg = self.cfg
        lots = self.shares // self.cfg.contract_multiplier
        pledged = min(lots, int(lots * cfg.cc_share_fraction))
        if pledged < 1:
            return
        dte = 30
        tau = dte / 365.0
        target = sum(cfg.cc_delta) / 2
        strike = self._solve_delta(price, target, tau, "call")
        if strike is None:
            return
        premium = bs_price(price, strike, cfg.tbill_rate, sigma, tau, "call")
        if premium < MIN_PREMIUM:
            return
        premium_total = premium * self.cfg.contract_multiplier * pledged
        self.cash += premium_total
        self.premiums_collected += premium_total
        self.open_legs.append(_OptionLeg(
            structure="covered_call", option_type="call", strike=strike,
            contracts=pledged, entry_bar=bar,
            expiry_bar=self._expiry_bar(bar, dte),
            entry_premium=premium,
            called_shares=pledged * self.cfg.contract_multiplier,
        ))

    def _maybe_buy_leaps(self, bar: int, price: float, sigma: float) -> None:
        """Buy deep-ITM LEAPS with ATR-based sizing.

        Strike solved so BS delta matches ``leaps_delta`` at the
        ``leaps_min_years`` tenor; contracts sized using ATR method
        (2% risk per trade) with 20% cap.

        Args:
            bar: Bar index.
            price: Bar close.
            sigma: Pricing vol (RV + VRP).
        """
        cfg = self.cfg
        equity = self._equity(price, bar)
        tau = cfg.leaps_min_years
        strike = self._solve_delta(price, cfg.leaps_delta, tau, "call")
        if strike is None:
            return
        premium = bs_price(price, strike, cfg.tbill_rate, sigma, tau, "call")
        if premium <= 0:
            return
        
        # ATR-based sizing (2% risk per trade)
        if cfg.leaps_use_atr:
            # Calculate ATR for position sizing
            atr = self._calculate_atr(bar, period=14)
            if atr is not None and atr > 0:
                # Risk 2% of equity per LEAPS position
                risk_amount = equity * 0.02
                stop_distance = atr * 2.0  # 2N ATR stop
                contracts = int(risk_amount / (stop_distance * self.cfg.contract_multiplier))
            else:
                # Fallback to cap-based sizing
                contracts = int((equity * cfg.leaps_cap_pct) // (premium * self.cfg.contract_multiplier))
        else:
            # Fallback to cap-based sizing
            contracts = int((equity * cfg.leaps_cap_pct) // (premium * self.cfg.contract_multiplier))
        
        if contracts < 1:
            return
        cost = premium * self.cfg.contract_multiplier * contracts
        if cost > self.cash:
            return
        self.cash -= cost
        self.premiums_paid += cost
        self.open_legs.append(_OptionLeg(
            structure="leaps", option_type="call", strike=strike,
            contracts=contracts, entry_bar=bar,
            expiry_bar=self._expiry_bar(bar, int(tau * 365)),
            entry_premium=premium,
        ))

    def _solve_delta(self, spot: float, target_delta: float, tau: float,
                     otype: str) -> Optional[float]:
        """Solve for the strike whose BS delta matches a target.

        Bisection over a [0.3×, 3×] spot bracket.

        Args:
            spot: Underlying price.
            target_delta: Target delta magnitude (0-1).
            tau: Tenor in years.
            otype: "call" or "put".

        Returns:
            Strike as float, or None when pricing vol is unavailable.
        """
        sigma = self.pricing_sigma()
        if sigma is None:
            return None
        lo, hi = spot * 0.3, spot * 3.0
        for _ in range(80):
            mid = (lo + hi) / 2
            d = abs(bs_delta(spot, mid, self.cfg.tbill_rate, sigma, tau, otype))
            if otype == "call":
                # Call delta decreases as strike rises.
                if d > target_delta:
                    lo = mid
                else:
                    hi = mid
            else:
                # Put |delta| decreases as strike falls.
                if d > target_delta:
                    hi = mid
                else:
                    lo = mid
        return round((lo + hi) / 2, 2)

    # --- Option management ----------------------------------------------------

    def _manage_options(self, bar: int, price: float) -> None:
        """Run TP / roll / stop / expiry rules on open legs.

        Args:
            bar: Bar index.
            price: Bar close.
        """
        cfg = self.cfg
        for leg in list(self.open_legs):
            if leg.structure == "leaps":
                self._manage_leap(leg, bar, price)
                continue

            # Short options: expiry first, then TP, then roll.
            if leg.expiry_bar is not None and bar >= leg.expiry_bar:
                self._settle_short(leg, bar, price)
                continue
            value = self._bs_value(leg, price, bar)
            if value is None:
                continue
            if leg.structure == "put_credit_spread":
                # TP at 50% of credit
                if value <= leg.entry_premium * (1.0 - cfg.tp_fraction):
                    self._buy_back(leg, bar, value, "tp")
                    continue
                remaining_dte = self._dte_to_bar(leg.expiry_bar, bar)
                if remaining_dte is not None and remaining_dte <= cfg.roll_dte:
                    self._buy_back(leg, bar, value, "roll")
                    # Immediately re-sell in the current regime band.
                    if self.state is not None:
                        sigma = self.pricing_sigma()
                        if sigma is not None:
                            self._maybe_sell_pcs(bar, price, self.state.regime, sigma)

    def _manage_leap(self, leg: _OptionLeg, bar: int, price: float) -> None:
        """Apply LEAPS stop / time-stop / diagonalize / expiry rules.

        Args:
            leg: The LEAPS leg.
            bar: Bar index.
            price: Bar close.
        """
        cfg = self.cfg
        value = self._bs_value(leg, price, bar)
        if value is not None and value <= leg.entry_premium * (1.0 - cfg.leaps_stop_pct):
            self._close_leap(leg, bar, value, "stop")
            return
        remaining_dte = self._dte_to_bar(leg.expiry_bar, bar)
        if remaining_dte is not None and remaining_dte <= cfg.leaps_time_stop_dte:
            if value is not None:
                self._close_leap(leg, bar, value, "time_stop")
                return
        if self.state is not None and self.state.z >= 0.0:
            if value is not None:
                self._close_leap(leg, bar, value, "diagonalize")
                return
        if leg.expiry_bar is not None and bar >= leg.expiry_bar:
            self._settle_leap(leg, bar, price)

    def _bs_value(self, leg: _OptionLeg, price: float, bar: int) -> Optional[float]:
        """Mark an open leg to market with BS(RV_t + VRP).

        Args:
            leg: The open leg.
            price: Current underlying price.
            bar: Current bar index.

        Returns:
            Per-share BS value, or None when unpriceable.
        """
        sigma = self.pricing_sigma()
        if sigma is None:
            return None
        dte = self._dte_to_bar(leg.expiry_bar, bar)
        if dte is None:
            dte = 30.0  # open-ended placeholder
        tau = max(dte, 0.5) / 365.0
        try:
            if leg.long_strike is not None:
                # Put credit spread: short put minus long put.
                return (bs_price(price, leg.strike, self.cfg.tbill_rate, sigma,
                                 tau, "put")
                        - bs_price(price, leg.long_strike, self.cfg.tbill_rate,
                                   sigma, tau, "put"))
            return bs_price(price, leg.strike, self.cfg.tbill_rate, sigma, tau,
                            leg.option_type)
        except ValueError:
            return None

    def _buy_back(self, leg: _OptionLeg, bar: int, value: float,
                  outcome: str) -> None:
        """Buy back a short leg, release collateral, and log the trade.

        Args:
            leg: The short leg.
            bar: Bar index.
            value: Per-share buy-back price.
            outcome: Trade outcome tag.
        """
        mult = self.cfg.contract_multiplier
        self.cash += leg.collateral
        self.cash -= value * mult * leg.contracts
        self.premiums_paid += value * mult * leg.contracts
        pl = (leg.entry_premium - value) * mult * leg.contracts
        self._log_option_trade(leg, bar, value, pl, outcome)
        self.open_legs.remove(leg)

    def _settle_short(self, leg: _OptionLeg, bar: int, price: float) -> None:
        """Settle a short position at expiry: spread settlement, CC
call-away, or worthless.

        Spreads settle in cash — short intrinsic minus long intrinsic,
        capped at width; the reserved margin (plus the credit kept) fully
        funds the outflow, so no shares change hands and cash never goes
        negative (survivability).

        Args:
            leg: The short leg at (or past) its expiry bar.
            bar: Bar index.
            price: Settlement price (bar close).
        """
        mult = self.cfg.contract_multiplier
        if leg.structure == "put_credit_spread":
            long_strike = (leg.long_strike if leg.long_strike is not None
                           else leg.strike)
            settle = (max(leg.strike - price, 0.0)
                      - max(long_strike - price, 0.0))
            width = leg.strike - long_strike
            pl = (leg.entry_premium - settle) * mult * leg.contracts
            if settle <= 0.0:
                outcome = "expired_otm"
            elif settle >= width - 1e-9:
                outcome = "expired_itm_capped"
            else:
                outcome = "expired_itm"
            if outcome != "expired_otm":
                self.n_itm_expiries += 1
            # Release the reserved margin and pay the settlement out of it:
            # margin + credit >= settle fully pre-funds the outflow, so cash
            # never goes negative (survivability).
            self.cash += leg.collateral
            self.cash -= settle * mult * leg.contracts
            self._log_option_trade(leg, bar, settle, pl, outcome)
        else:  # covered call
            if price > leg.strike:
                # Shares called away at the strike.
                self.cash += leg.strike * leg.called_shares
                shares_sold = leg.called_shares
                self.shares -= shares_sold
                self.n_called_away += 1
                self._sell_core(shares_sold, bar, leg.strike)
                pl = leg.entry_premium * mult * leg.contracts
                outcome = "called_away"
            else:
                pl = leg.entry_premium * mult * leg.contracts
                outcome = "expired_otm"
            exit_prem = 0.0 if price > leg.strike else leg.entry_premium
            self._log_option_trade(leg, bar, exit_prem, pl, outcome)
        self.open_legs.remove(leg)

    def _close_leap(self, leg: _OptionLeg, bar: int, value: Optional[float],
                    outcome: str) -> None:
        """Sell a LEAPS leg at its BS mark and log the trade.

        Args:
            leg: The LEAPS leg.
            bar: Bar index.
            value: Per-share exit value (BS mark).
            outcome: Trade outcome tag.
        """
        if value is None:
            return
        mult = self.cfg.contract_multiplier
        self.cash += value * mult * leg.contracts
        pl = (value - leg.entry_premium) * mult * leg.contracts
        self._log_option_trade(leg, bar, value, pl, outcome)
        self.open_legs.remove(leg)

    def _settle_leap(self, leg: _OptionLeg, bar: int, price: float) -> None:
        """Settle a LEAPS at expiry against the close (intrinsic only).

        Args:
            leg: The LEAPS leg.
            bar: Bar index.
            price: Settlement price.
        """
        mult = self.cfg.contract_multiplier
        intrinsic = max(price - leg.strike, 0.0)
        self.cash += intrinsic * mult * leg.contracts
        pl = (intrinsic - leg.entry_premium) * mult * leg.contracts
        self._log_option_trade(leg, bar, intrinsic, pl, "eod")
        self.open_legs.remove(leg)

    def _log_option_trade(self, leg: _OptionLeg, bar: int, exit_premium: float,
                          pl: float, outcome: str) -> None:
        """Append a closed option position to the ledger.

        Args:
            leg: The closed leg.
            bar: Exit bar index.
            exit_premium: Per-share exit price (buy-back price, settlement
                value, or 0 if expired worthless).
            pl: Total P&L in USD.
            outcome: Outcome tag.
        """
        self.option_trades.append(_OptionTrade(
            structure=leg.structure,
            entry_time=self._stamp(leg.entry_bar),
            exit_time=self._stamp(bar),
            strike=leg.strike, contracts=leg.contracts,
            entry_premium=leg.entry_premium, exit_premium=exit_premium,
            pl=pl, outcome=outcome,
            long_strike=leg.long_strike,
            width=((leg.strike - leg.long_strike)
                   if leg.long_strike is not None else None),
            margin=leg.collateral,
        ))

    # --- Calendar helpers ------------------------------------------------------

    def _expiry_bar(self, entry_bar: int, dte: int) -> int:
        """Map a DTE (calendar days) to a bar index in the frame.

        Args:
            entry_bar: Entry bar index.
            dte: Calendar days to expiry.

        Returns:
            First bar on/after entry + DTE (clamped to the last bar).
        """
        target = self.index[entry_bar] + timedelta(days=dte)
        for b in range(entry_bar + 1, len(self.index)):
            if self.index[b] >= target:
                return b
        return len(self.index) - 1

    def _dte_to_bar(self, expiry_bar: Optional[int], bar: int) -> Optional[float]:
        """Calendar days between the current bar and a leg's expiry bar.

        Args:
            expiry_bar: Expiry bar index (None → open-ended).
            bar: Current bar index.

        Returns:
            Days to expiry, or None for open-ended legs.
        """
        if expiry_bar is None:
            return None
        return float((self.index[expiry_bar] - self.index[bar]).days)

    # --- Accounting -------------------------------------------------------------

    def _equity(self, price: float, bar: int) -> float:
        """Mark-to-market equity at a price.

        Reserved collateral/margin is ring-fenced cash — still an asset —
        so it is added back while the securing leg is open (it returns to
        free cash at close).

        Args:
            price: Underlying price.
            bar: Current bar index (for option DTE).

        Returns:
            Cash + reserved collateral + shares×price + long option values
            − short values.
        """
        eq = self.cash + self.shares * price
        for leg in self.open_legs:
            eq += leg.collateral
            value = self._bs_value(leg, price, bar)
            if value is None:
                continue
            notional = value * self.cfg.contract_multiplier * leg.contracts
            eq += notional if leg.structure == "leaps" else -notional
        return eq

    def mark(self, price: float, bar: int) -> float:
        """End-of-bar equity mark.

        Args:
            price: Bar close.
            bar: Bar index.

        Returns:
            Equity value.
        """
        return self._equity(price, bar)


def _ibs_at(highs: np.ndarray, lows: np.ndarray, price: float,
            bar: int) -> Optional[float]:
    """IBS at one bar from full-frame arrays.

    Args:
        highs: Frame high array.
        lows: Frame low array.
        price: Bar close.
        bar: Bar index.

    Returns:
        IBS in [0, 1], or None on a zero-range bar.
    """
    high, low = float(highs[bar]), float(lows[bar])
    if high <= low:
        return None
    return (price - low) / (high - low)


def run_options_backtest(
    data: pd.DataFrame,
    *,
    config: Optional[RegimeConfig] = None,
    strategy: Optional[EtfRegimeStrategy] = None,
    ticker: str = "",
    cash: float = 100_000.0,
) -> OptionsBacktestResult:
    """Run the options-aware walk-forward backtest.

    Args:
        data: OHLCV DataFrame (Open/High/Low/Close, DatetimeIndex).
        config: Per-ETF tunables (default RegimeConfig()).
        strategy: Core-sleeve strategy (default: EtfRegimeStrategy with
            the config's window).
        ticker: Ticker recorded on the result.
        cash: Initial capital (default $100k).

    Returns:
        :class:`OptionsBacktestResult` with equity curve, ledgers, stats.

    Raises:
        ValueError: If data is empty or missing required columns.
    """
    _validate_data(data)
    cfg = config or RegimeConfig()
    strategy = strategy or EtfRegimeStrategy(window_years=cfg.window_years)

    runner = _OptionsBacktester(cfg, strategy, cash, data.index)
    opens = data["Open"].to_numpy(dtype=float)
    closes = data["Close"].to_numpy(dtype=float)
    highs = data["High"].to_numpy(dtype=float)
    lows = data["Low"].to_numpy(dtype=float)
    index = data.index
    date_strings = [d.strftime("%Y-%m-%d") for d in index]

    for bar in range(len(data)):
        # 1) Open evaluation on the prior bar's fitted state.
        runner.on_open(opens[bar], bar)

        # 2) Append close, refit (rolling window).
        runner.dates_buf.append(date_strings[bar])
        runner.closes_buf.append(closes[bar])
        if runner.capacity is not None and len(runner.closes_buf) > runner.capacity:
            runner.dates_buf.popleft()
            runner.closes_buf.popleft()
        runner.refit(ticker)

        # 3) Close evaluation (fit includes this bar).
        runner.on_close(closes[bar], bar, highs, lows, ticker)

        runner.equity_values.append(runner.mark(closes[bar], bar))
        runner.exposure_flags.append(1 if runner.shares > 0 else 0)

    return _build_options_result(runner, data, ticker)


def _build_options_result(
    runner: _OptionsBacktester,
    data: pd.DataFrame,
    ticker: str,
) -> OptionsBacktestResult:
    """Assemble the result object with stats and trade frames.

    Args:
        runner: Completed backtester state.
        data: OHLCV frame (benchmark closes).
        ticker: Ticker symbol.

    Returns:
        Populated :class:`OptionsBacktestResult`.
    """
    index = data.index
    closes = data["Close"].to_numpy(dtype=float)
    equity = pd.Series(runner.equity_values, index=index, dtype=float)
    final = float(equity.iloc[-1]) if len(equity) else runner.start_cash
    n = len(equity)
    growth = final / runner.start_cash if runner.start_cash else 1.0
    return_pct = (growth - 1.0) * 100.0
    annualized = (growth ** (TRADING_DAYS_PER_YEAR / n) - 1.0) * 100.0 if n else 0.0
    if n > 2:
        bar_returns = (
            np.diff(runner.equity_values) / np.asarray(runner.equity_values[:-1])
        )
        vol_ann = float(
            np.std(bar_returns, ddof=1) * math.sqrt(TRADING_DAYS_PER_YEAR) * 100.0
        )
    else:
        vol_ann = float("nan")
    sharpe = (
        annualized / vol_ann
        if vol_ann and vol_ann > 0 and not math.isnan(vol_ann)
        else float("nan")
    )
    running_max = np.maximum.accumulate(np.asarray(runner.equity_values))
    drawdowns = np.asarray(runner.equity_values) / running_max - 1.0
    max_dd = float(drawdowns.min() * 100.0) if n else 0.0

    closed_core = [t for t in runner.core_trades if t["exit_time"] is not None]
    trades_df = pd.DataFrame(closed_core)
    opt_df = pd.DataFrame([t.__dict__ for t in runner.option_trades])

    stats = {
        "start": index[0],
        "end": index[-1],
        "return_pct": return_pct,
        "benchmark_return_pct": float((closes[-1] / closes[0] - 1.0) * 100.0),
        "annualized_return_pct": annualized,
        "volatility_ann_pct": vol_ann,
        "sharpe": sharpe,
        "max_drawdown_pct": max_dd,
        "n_core_trades": len(runner.core_trades),
        "n_option_trades": len(runner.option_trades),
        "premiums_collected": runner.premiums_collected,
        "premiums_paid": runner.premiums_paid,
        "n_itm_expiries": runner.n_itm_expiries,
        "n_called_away": runner.n_called_away,
        "equity_final": final,
    }

    open_summary = [
        {
            "structure": leg.structure,
            "strike": leg.strike,
            "contracts": leg.contracts,
            "entry_premium": leg.entry_premium,
        }
        for leg in runner.open_legs
    ]

    return OptionsBacktestResult(
        ticker=ticker or str(getattr(data, "name", "") or ""),
        equity_curve=equity,
        trades=trades_df,
        option_trades=opt_df,
        stats=stats,
        open_positions=open_summary,
        dip_opens=list(runner.dip_opens),
    )