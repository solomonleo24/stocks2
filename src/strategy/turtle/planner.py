"""Turtle planner — regime-gated classic Turtle mechanics (advisory).

The backtest engine (:func:`src.backtest.engine.run_backtest`) is
long-only with whole-share ``position_fraction`` / ``target_vol`` /
``stop_loss_pct`` sizing and populates only ``raw.close``; it cannot
express ATR unit sizing, per-trade 2N stops, or Wilder ADX (needs
High/Low). This module computes those layers from full OHLCV history
for the advisory CLI — mechanics are classic, but **not backtested**
(known gap, see ``.agents/skills/osc-breakout/SKILL.md``).

Regime state machine (v2, human-approved 2026-12):

- **Entry gate:** EMA50 > EMA200 (bull trend) required for any entry.
- **ADX(14) regime** decides which side of the channel you trade:
  - ``ADX < adx_chop`` (CHOP): buy lower-band touches (close ≤ 10d
    low); exit at the upper band (close ≥ 20d high) or on a regime
    flip (ADX ≥ chop threshold).
  - ``ADX > adx_trend`` (TREND): classic breakout — buy 20d-high
    breaks (System-1 filter applies); exit on 10d-low breakdowns.
  - NEUTRAL (20–40): no new entries; positions ride until their
    mode's exit fires.
- The same channel events flip meaning by regime: a close below the
  10d low is a SELL in trend mode but a BUY in chop mode; a close
  above the 20d high is a BUY (breakout) in trend mode but a SELL
  (upper-band target) in chop mode.

Scope (human decisions, 2026-12): long-only, **no pyramiding** (one
unit per ticker), System 1 by default, advisory-only sizing lane.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from src.signals.utils import ema_series
from src.strategy.turtle.indicators import (
    adx_series,
    donchian_channels,
    log_slope,
    log_slope_series,
    wilder_atr,
)

REGIME_CHOP = "CHOP"
REGIME_NEUTRAL = "NEUTRAL"
REGIME_TREND = "TREND"

TRADE_BREAKOUT = "breakout"
TRADE_CHANNEL = "channel"


@dataclass(frozen=True)
class TurtleConfig:
    """Picklable tunables for the Turtle advisory planner.

    Args:
        entry_window: Donchian high lookback for entries (bars, default 20).
        exit_window: Donchian low lookback for exits (bars, default 10).
        atr_window: Wilder ATR lookback for N (default 20).
        risk_pct: Fraction of equity risked per unit (default 0.01 = 1%).
        system: 1 = skip a breakout when the previous completed
            *breakout* was a winner; 2 = take every breakout.
        ema_gate: Require EMA(fast) > EMA(slow) for any entry
            (default True — the bull-trend entry gate).
        ema_fast / ema_slow: EMA spans for the gate (default 50 / 200).
        adx_window: Wilder ADX lookback (default 14).
        adx_chop: ADX below this = chop regime (default 20).
        adx_trend: ADX above this = trend regime (default 40).
        trend_gate: Optional extra gate: log-regression slope >=
            ``min_slope`` for entries, forced exit on slope flip
            (orthogonal add-on, default off).
        slope_lookback / min_slope / slope_exit: trend-gate params.
    """

    entry_window: int = 20
    exit_window: int = 10
    atr_window: int = 20
    risk_pct: float = 0.01
    system: int = 1
    ema_gate: bool = True
    ema_fast: int = 50
    ema_slow: int = 200
    adx_window: int = 14
    adx_chop: int = 20
    adx_trend: int = 40
    trend_gate: bool = False
    slope_lookback: int = 252
    min_slope: float = 0.0
    slope_exit: bool = True

    def __post_init__(self) -> None:
        if self.system not in (1, 2):
            raise ValueError("system must be 1 or 2")
        if self.entry_window < 1 or self.exit_window < 1 or self.atr_window < 1:
            raise ValueError("windows must be >= 1")
        if not (0.0 < self.risk_pct <= 1.0):
            raise ValueError("risk_pct must be in (0, 1]")
        if self.adx_window < 2:
            raise ValueError("adx_window must be >= 2")
        if self.adx_chop >= self.adx_trend:
            raise ValueError("adx_chop must be < adx_trend")
        if self.ema_gate and self.ema_fast >= self.ema_slow:
            raise ValueError("ema_fast must be < ema_slow")

    @property
    def min_bars(self) -> int:
        """Minimum history length (bars) the planner can work with."""
        need = max(self.entry_window, self.exit_window, self.atr_window) + 1
        need = max(need, 2 * self.adx_window + 1)  # first ADX value
        if self.ema_gate:
            need = max(need, self.ema_slow + 1)
        if self.trend_gate:
            need = max(need, self.slope_lookback + 1)
        return need


@dataclass
class BreakoutRecord:
    """One historical trade found by the regime-machine replay.

    Attributes:
        entry_index: Position of the entry bar in the close series.
        entry_date: Date string of the entry bar.
        entry_close: Close of the entry bar.
        trade_type: ``"breakout"`` (trend-regime entry) or
            ``"channel"`` (chop-regime lower-band entry).
        exit_index: Position of the exit bar, or None while open.
        exit_date: Date string of the exit bar, or None while open.
        exit_close: Close of the exit bar, or None while open.
        exit_reason: What closed it (``upper_band`` / ``regime_flip``
            / ``breakdown`` / ``slope_exit``), or None while open.
    """

    entry_index: int
    entry_date: str
    entry_close: float
    trade_type: str
    exit_index: Optional[int] = None
    exit_date: Optional[str] = None
    exit_close: Optional[float] = None
    exit_reason: Optional[str] = None

    @property
    def is_open(self) -> bool:
        """True while the trade has no exit bar yet."""
        return self.exit_index is None

    @property
    def won(self) -> Optional[bool]:
        """True if the exit closed above the entry; None while open."""
        if self.exit_close is None:
            return None
        return self.exit_close > self.entry_close

    @property
    def return_pct(self) -> Optional[float]:
        """Exit-vs-entry return in percent; None while open."""
        if self.exit_close is None:
            return None
        return (self.exit_close / self.entry_close - 1.0) * 100.0


@dataclass
class TickerProposal:
    """The planner's read + advisory proposal for one ticker.

    Attributes:
        ticker / date / close: Identity and the evaluated bar.
        entry_high / exit_low: Donchian levels (prior bars only).
        atr_n: Wilder ATR (the classic ``N``).
        regime: ``CHOP`` / ``NEUTRAL`` / ``TREND`` from ADX.
        adx: Current ADX value (None during warmup).
        ema_fast / ema_slow / ema_ok: Gate state (None when gate off).
        slope: Log-regression slope when ``trend_gate`` is on, else None.
        state: ``ENTRY`` / ``EXIT`` / ``HOLD``.
        reason: Human-readable rationale (suppression cause for HOLDs).
        trade_type: ``breakout`` / ``channel`` for the proposed or open
            trade; None when flat with no signal.
        system_filter: ``PASS`` / ``SKIP`` / ``N/A`` for breakout
            entries (chop entries are ``N/A (channel trade)``).
        last_trade: Most recent *completed* breakout (filter basis).
        open_trade: Currently open trade, if any.
        unit_shares: Advisory unit size ``floor(risk_pct·equity / 2N)``.
        stop: Advisory stop level ``close − 2N`` (ENTRY proposals).
        risk_dollars: ``unit_shares × 2N`` dollars at risk on the unit.
        long: True when the replay is currently long.
    """

    ticker: str
    date: str
    close: float
    entry_high: float
    exit_low: float
    atr_n: float
    regime: str
    adx: Optional[float]
    ema_fast: Optional[float]
    ema_slow: Optional[float]
    ema_ok: Optional[bool]
    slope: Optional[float]
    state: str
    reason: str
    trade_type: Optional[str]
    system_filter: str
    last_trade: Optional[BreakoutRecord]
    open_trade: Optional[BreakoutRecord]
    unit_shares: int
    stop: Optional[float]
    risk_dollars: float
    long: bool


def classify_regime(adx_value: Optional[float], config: TurtleConfig) -> str:
    """Map an ADX value to a regime label.

    NaN/None (Wilder warmup) classifies as NEUTRAL — no entries until
    the indicator is defined.

    Args:
        adx_value: Current ADX (or None/NaN during warmup).
        config: Planner config (thresholds).

    Returns:
        ``"CHOP"``, ``"NEUTRAL"``, or ``"TREND"``.
    """
    if adx_value is None or (isinstance(adx_value, float) and math.isnan(adx_value)):
        return REGIME_NEUTRAL
    if adx_value < config.adx_chop:
        return REGIME_CHOP
    if adx_value > config.adx_trend:
        return REGIME_TREND
    return REGIME_NEUTRAL


def replay_signals(
    closes: np.ndarray,
    highs: Sequence[float],
    lows: Sequence[float],
    dates: Sequence[str],
    config: TurtleConfig,
) -> list[BreakoutRecord]:
    """Replay the regime state machine over the full history.

    Walks the series bar by bar (channels on closes strictly before
    each evaluated bar; ADX/EMA from the indicator series) and records
    every trade with its type. Flat bars: chop-regime lower-band
    touches and trend-regime breakouts (System-1 filter applies to
    breakouts only) open trades. Long bars: channel trades exit at the
    upper band or on a regime flip; breakout trades ride until the
    10d-low breakdown. A breakout while long is ignored — **no
    pyramiding** (scope decision, 2026-12).

    Args:
        closes: Close prices, oldest first.
        highs / lows: Bar highs/lows aligned with ``closes`` (for ADX).
        dates: Date strings aligned with ``closes``.
        config: Planner config (windows, regime thresholds, gate).

    Returns:
        Trade records in chronological order; the last one may be open.

    Raises:
        ValueError: If the series is too short for the config.
    """
    if len(closes) < config.min_bars:
        raise ValueError(
            f"need {config.min_bars} bars for replay, have {len(closes)}"
        )

    adx = adx_series(highs, lows, closes, config.adx_window)
    ema_f = ema_series(closes, config.ema_fast)
    ema_s = ema_series(closes, config.ema_slow) if config.ema_gate else None
    slope = (
        log_slope_series(closes, config.slope_lookback)
        if config.trend_gate
        else None
    )

    records: list[BreakoutRecord] = []
    open_rec: Optional[BreakoutRecord] = None

    start = max(config.entry_window, config.exit_window)
    for t in range(start, len(closes)):
        prior = closes[:t]
        close_t = float(closes[t])
        entry_hi = float(np.max(prior[-config.entry_window:]))
        exit_lo = float(np.min(prior[-config.exit_window:]))
        regime = classify_regime(adx[t], config)

        ema_ok = True
        if config.ema_gate:
            ef, es = ema_f[t], ema_s[t]
            ema_ok = bool(
                not (math.isnan(ef) or math.isnan(es)) and ef > es
            )

        slope_neg = False
        if config.trend_gate and slope is not None:
            s = slope[t]
            slope_neg = bool(not math.isnan(s) and s < config.min_slope)

        if open_rec is None:
            if not ema_ok or slope_neg:
                continue
            if (
                regime == REGIME_CHOP
                and close_t <= exit_lo
            ):
                open_rec = BreakoutRecord(
                    entry_index=t,
                    entry_date=str(dates[t]),
                    entry_close=close_t,
                    trade_type=TRADE_CHANNEL,
                )
            elif (
                regime == REGIME_TREND
                and close_t > entry_hi
            ):
                # System-1 filter: skip after a winning breakout.
                prior_breakouts = [
                    r for r in records
                    if r.trade_type == TRADE_BREAKOUT and not r.is_open
                ]
                if (
                    config.system == 1
                    and prior_breakouts
                    and prior_breakouts[-1].won
                ):
                    continue
                open_rec = BreakoutRecord(
                    entry_index=t,
                    entry_date=str(dates[t]),
                    entry_close=close_t,
                    trade_type=TRADE_BREAKOUT,
                )
        else:
            exit_reason: Optional[str] = None
            if open_rec.trade_type == TRADE_CHANNEL:
                if close_t >= entry_hi:
                    exit_reason = "upper_band"
                elif regime != REGIME_CHOP:
                    exit_reason = "regime_flip"
                elif config.trend_gate and config.slope_exit and slope_neg:
                    exit_reason = "slope_exit"
            else:  # breakout rides until the breakdown
                if close_t < exit_lo:
                    exit_reason = "breakdown"
                elif config.trend_gate and config.slope_exit and slope_neg:
                    exit_reason = "slope_exit"

            if exit_reason is not None:
                open_rec.exit_index = t
                open_rec.exit_date = str(dates[t])
                open_rec.exit_close = close_t
                open_rec.exit_reason = exit_reason
                records.append(open_rec)
                open_rec = None

    if open_rec is not None:
        records.append(open_rec)
    return records


class TurtlePlanner:
    """Advisory planner: regime machine + System-1 filter + classic sizing.

    Args:
        config: :class:`TurtleConfig` tunables.
        equity: Account equity used for unit sizing (default $100k).
    """

    def __init__(self, config: TurtleConfig, equity: float = 100_000.0) -> None:
        if equity <= 0:
            raise ValueError("equity must be positive")
        self.config = config
        self.equity = float(equity)

    def propose(
        self, ticker: str, rows: Sequence[dict]
    ) -> TickerProposal:
        """Compute the current read and advisory proposal for one ticker.

        Args:
            ticker: Ticker symbol (for the report).
            rows: OHLCV dicts (``date``/``open``/``high``/``low``/
                ``close``), oldest first — as returned by
                :func:`src.ingest.technical_storage.get_technical_or_fetch`.

        Returns:
            :class:`TickerProposal` with regime, state, filter verdict,
            and sizing.

        Raises:
            ValueError: If rows are missing fields or history is too
                short (the CLI treats this as a per-ticker warning).
        """
        cfg = self.config
        if not rows:
            raise ValueError(f"{ticker}: no OHLCV rows")

        dates: list[str] = []
        closes_list: list[float] = []
        highs_list: list[float] = []
        lows_list: list[float] = []
        for row in rows:
            try:
                close = float(row["close"])
                high = float(row["high"])
                low = float(row["low"])
            except (KeyError, TypeError, ValueError):
                continue  # skip malformed/partial bars
            if not (close > 0 and high > 0 and low > 0):
                continue
            dates.append(str(row["date"]))
            closes_list.append(close)
            highs_list.append(high)
            lows_list.append(low)

        closes = np.asarray(closes_list, dtype=float)
        if len(closes) < cfg.min_bars:
            raise ValueError(
                f"{ticker}: need {cfg.min_bars} bars, have {len(closes)}"
            )

        entry_high, exit_low = donchian_channels(
            closes, cfg.entry_window, cfg.exit_window
        )
        atr_n = wilder_atr(highs_list, lows_list, closes_list, cfg.atr_window)
        adx_arr = adx_series(highs_list, lows_list, closes_list, cfg.adx_window)
        adx_now: Optional[float] = (
            None if math.isnan(adx_arr[-1]) else float(adx_arr[-1])
        )
        regime = classify_regime(adx_now, cfg)

        ema_f_now: Optional[float] = None
        ema_s_now: Optional[float] = None
        ema_ok: Optional[bool] = None
        if cfg.ema_gate:
            ef = ema_series(closes, cfg.ema_fast)[-1]
            es = ema_series(closes, cfg.ema_slow)[-1]
            ema_f_now = None if math.isnan(ef) else float(ef)
            ema_s_now = None if math.isnan(es) else float(es)
            ema_ok = bool(
                ema_f_now is not None
                and ema_s_now is not None
                and ema_f_now > ema_s_now
            )

        slope_now: Optional[float] = None
        if cfg.trend_gate:
            slope_arr = log_slope_series(closes, cfg.slope_lookback)
            slope_now = (
                None if math.isnan(slope_arr[-1]) else float(slope_arr[-1])
            )

        # Position state as of the START of the evaluated (last) bar:
        # replay everything up to the prior bar, so a signal on the
        # evaluated bar reads as ENTRY, not as an exit/hold artifact.
        records = replay_signals(
            closes[:-1], highs_list[:-1], lows_list[:-1], dates[:-1], cfg
        )
        open_trade = records[-1] if records and records[-1].is_open else None
        completed_breakouts = [
            r
            for r in records
            if r.trade_type == TRADE_BREAKOUT and not r.is_open
        ]
        last_trade = completed_breakouts[-1] if completed_breakouts else None

        close = float(closes[-1])
        long = open_trade is not None
        unit_shares = int(math.floor(self.equity * cfg.risk_pct / (2.0 * atr_n)))
        risk_dollars = unit_shares * 2.0 * atr_n
        stop = close - 2.0 * atr_n

        state = "HOLD"
        reason = "no signal"
        trade_type: Optional[str] = None
        system_filter = "N/A"

        ema_neg = cfg.ema_gate and ema_ok is False
        slope_neg = (
            cfg.trend_gate
            and slope_now is not None
            and slope_now < cfg.min_slope
        )

        def _ema_reason() -> str:
            return (
                f"ema gate: EMA{cfg.ema_fast} {ema_f_now:.2f} <= "
                f"EMA{cfg.ema_slow} {ema_s_now:.2f}"
            )

        if long:
            trade_type = open_trade.trade_type
            if open_trade.trade_type == TRADE_CHANNEL:
                if close >= entry_high:
                    state = "EXIT"
                    reason = (
                        f"upper-band target: close {close:.2f} >= "
                        f"{cfg.entry_window}d high {entry_high:.2f}"
                    )
                elif regime != REGIME_CHOP:
                    state = "EXIT"
                    reason = (
                        f"regime flip: ADX {adx_now:.1f} >= {cfg.adx_chop} "
                        f"(chop over)"
                    )
                elif cfg.trend_gate and cfg.slope_exit and slope_neg:
                    state = "EXIT"
                    reason = f"trend gate: slope {slope_now:.5f} < {cfg.min_slope}"
                else:
                    reason = (
                        f"channel trade riding (since "
                        f"{open_trade.entry_date} @ {open_trade.entry_close:.2f})"
                    )
            else:  # breakout
                if close < exit_low:
                    state = "EXIT"
                    reason = (
                        f"breakdown: close {close:.2f} < "
                        f"{cfg.exit_window}d low {exit_low:.2f}"
                    )
                elif cfg.trend_gate and cfg.slope_exit and slope_neg:
                    state = "EXIT"
                    reason = f"trend gate: slope {slope_now:.5f} < {cfg.min_slope}"
                else:
                    reason = (
                        f"breakout riding (since {open_trade.entry_date} "
                        f"@ {open_trade.entry_close:.2f})"
                    )
        else:
            if close <= exit_low:
                if regime == REGIME_CHOP:
                    if ema_neg:
                        reason = _ema_reason()
                    elif slope_neg:
                        reason = f"trend gate: slope {slope_now:.5f} < {cfg.min_slope}"
                    else:
                        state = "ENTRY"
                        trade_type = TRADE_CHANNEL
                        system_filter = "N/A (channel trade)"
                        reason = (
                            f"chop lower-band touch: close {close:.2f} <= "
                            f"{cfg.exit_window}d low {exit_low:.2f} "
                            f"(ADX {adx_now:.1f} < {cfg.adx_chop})"
                        )
                else:
                    reason = (
                        f"lower-band touch is a SELL signal in "
                        f"{regime} regime — no entry"
                    )
            elif close > entry_high:
                if regime == REGIME_TREND:
                    if ema_neg:
                        reason = _ema_reason()
                    elif slope_neg:
                        reason = f"trend gate: slope {slope_now:.5f} < {cfg.min_slope}"
                    elif (
                        cfg.system == 1
                        and last_trade is not None
                        and last_trade.won
                    ):
                        system_filter = "SKIP"
                        reason = (
                            f"System-1 filter: previous breakout WON "
                            f"({last_trade.entry_date} → "
                            f"{last_trade.exit_date}, "
                            f"{last_trade.return_pct:+.1f}%)"
                        )
                    else:
                        state = "ENTRY"
                        trade_type = TRADE_BREAKOUT
                        if cfg.system == 2:
                            system_filter = "N/A"
                        elif last_trade is None:
                            system_filter = "PASS (no history)"
                        else:
                            system_filter = "PASS"
                        reason = (
                            f"breakout: close {close:.2f} > "
                            f"{cfg.entry_window}d high {entry_high:.2f} "
                            f"(ADX {adx_now:.1f} > {cfg.adx_trend})"
                        )
                elif regime == REGIME_CHOP:
                    reason = (
                        f"upper-band touch is a SELL signal in chop "
                        f"regime — no entry"
                    )
                else:
                    reason = (
                        f"neutral regime (ADX {adx_now:.1f} in "
                        f"[{cfg.adx_chop}, {cfg.adx_trend}]) — no entries"
                    )
            elif regime == REGIME_TREND:
                reason = (
                    f"trend regime (ADX {adx_now:.1f}); no channel touch"
                )

        return TickerProposal(
            ticker=ticker.upper(),
            date=dates[-1],
            close=close,
            entry_high=entry_high,
            exit_low=exit_low,
            atr_n=atr_n,
            regime=regime,
            adx=adx_now,
            ema_fast=ema_f_now,
            ema_slow=ema_s_now,
            ema_ok=ema_ok,
            slope=slope_now,
            state=state,
            reason=reason,
            trade_type=trade_type,
            system_filter=system_filter,
            last_trade=last_trade,
            open_trade=open_trade,
            unit_shares=unit_shares,
            stop=stop if state == "ENTRY" else None,
            risk_dollars=risk_dollars,
            long=long,
        )