"""Pure daily engine for the turtle-revol state machine (MCP server side).

This is the per-ticker daily read — NOT a backtest (D7: the server must
stay fast; backtest context is a separate concern). It reuses the
validated v4 pieces:

- :func:`~src.strategy.turtle_rev.features.compute_oscillator_features`
  with the tuned ``ema_span`` / ``bound_mult`` knobs,
- :func:`~src.strategy.turtle_rev.features.compute_adx` (Wilder 14 on the
  stored daily bars) mapped onto the 5m index via
  :func:`~src.strategy.turtle_rev.features.map_adx_to_index`,
- :func:`~src.strategy.turtle_rev.backtest.solve_delta_strike` and
  :func:`src.backtest.bs.bs_price` for synthetic strike/premium hints,
- rolling-RV sigma (same formula as ``run_osc_backtest``) for synthetic
  marks only.

Operations (see ``.agents/plans/turtle_rev_mcp_plan.md``):

- :func:`merge_bars` — D3 bounded-queue merge (enqueue RH latest,
  dequeue oldest; corrections replace overlapping timestamps).
- :func:`resolve_target_expiry` — D6 expiry rule (2 DTE range sleeve:
  first listed expiry strictly after the next trading day; breakout
  sleeves: nearest listed >= target DTE).
- :func:`evaluate_ticker` — feature build, regime read, signal scan on
  the last bar, open-position management vs new bars, changes diff vs
  the previous run. Deterministic; no I/O.

Advisory only — never places orders (AGENTS.md).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta

import numpy as np
import pandas as pd

from src.backtest.bs import bs_price
from src.strategy.turtle_rev.backtest import (
    BARS_PER_DAY,
    TRADING_DAYS_PER_YEAR,
    solve_delta_strike,
)
from src.strategy.turtle_rev.features import (
    BOUND_WINDOW,
    EMA_SPAN,
    SMA_SPAN,
    VOL_WINDOW,
    compute_adx,
    compute_oscillator_features,
    map_adx_to_index,
)
from src.strategy.turtle_rev.models import (
    Position,
    SignalCandidate,
    SyntheticSpec,
    TurtleConfig,
)

#: Eastern time — session context and the 5m trading-day window.
ET = "America/New_York"

#: Rolling-RV window (bars) and risk-free rate — identical to
#: ``run_osc_backtest`` defaults so synthetic marks stay comparable.
RV_WINDOW = 390
R_FREE = 0.04

#: Approximate option expiry instant (UTC): end of the expiry date. Bars
#: after this point have tau <= 0 → expiry exit trigger. Synthetic
#: approximation only; live marks gate every human decision (D10).
_EXPIRY_HOUR_UTC = 24  # Timestamp(expiry_date) + 24h == end of expiry day

SLEEVE_BUDGETS = {
    "burst": "burst_budget",
    "breakout": "breakout_budget",
    "underlying_breakout": "underlying_breakout_budget",
    "put_breakout": "put_breakout_budget",
}


# ---------------------------------------------------------------------------
# Bar merge (D3)
# ---------------------------------------------------------------------------

_BAR_COLUMNS = ("open", "high", "low", "close", "volume")


def merge_bars(
    existing: pd.DataFrame,
    incoming: list[dict],
    *,
    interval: str,
    window_5m_days: int,
    window_daily_bars: int,
) -> pd.DataFrame:
    """Bounded-queue merge of Robinhood bars into stored history (D3).

    Enqueue RH latest, dequeue oldest: incoming bars replace existing
    timestamps (corrections win), new bars append in ``begins_at`` order,
    then the front is dequeued until the series is within the window
    (5m: ``window_5m_days`` distinct ET trading days; daily:
    ``window_daily_bars`` bars). No special-case tail handling — the
    state always ends with RH's newest completed bar.

    Args:
        existing: Stored bars (oldest first, UTC DatetimeIndex on
            ``begins_at``); may be empty.
        incoming: RH wire fields — ``begins_at`` plus OHLCV (and
            ``interpolated`` for 5m bars, optional).
        interval: ``"five_minute"`` or ``"daily"``.
        window_5m_days: Trading-day window for 5m bars.
        window_daily_bars: Bar-count window for daily bars.

    Returns:
        Merged, trimmed DataFrame (oldest first, UTC DatetimeIndex).

    Raises:
        ValueError: On unknown interval, a row missing required fields,
            or non-numeric OHLCV values.
    """
    if interval not in ("five_minute", "daily"):
        raise ValueError(f"interval must be 'five_minute' or 'daily', got {interval!r}")

    if incoming:
        rows = []
        for k, row in enumerate(incoming):
            if "begins_at" not in row:
                raise ValueError(f"incoming bar {k}: missing 'begins_at'")
            rec: dict = {"begins_at": pd.Timestamp(row["begins_at"])}
            for col in _BAR_COLUMNS:
                if col not in row:
                    raise ValueError(f"incoming bar {k}: missing '{col}'")
                rec[col] = float(row[col])
            if interval == "five_minute":
                rec["interpolated"] = bool(row.get("interpolated", False))
            rows.append(rec)
        inc = pd.DataFrame(rows)
        inc.index = pd.DatetimeIndex(inc["begins_at"]).tz_convert("UTC")
        inc.index.name = "begins_at"
        inc = inc.drop(columns="begins_at").sort_index()
    else:
        inc = pd.DataFrame(columns=[*_BAR_COLUMNS] + (["interpolated"] if interval == "five_minute" else []))

    if existing.empty and inc.empty:
        raise ValueError("no bars to merge (existing and incoming both empty)")

    # Concatenate; incoming wins on overlapping timestamps (corrections).
    # Both indexes are normalized to UTC first — concat of differently-
    # tz-aware DatetimeIndexes upcasts to an object Index otherwise.
    if existing.empty:
        merged = inc
    elif inc.empty:
        merged = existing.copy()
    else:
        ex = existing.copy()
        if ex.index.tz is None:
            ex.index = ex.index.tz_localize("UTC")
        else:
            ex.index = ex.index.tz_convert("UTC")
        cols = list(inc.columns)
        for col in ex.columns:
            if col not in cols:
                cols.append(col)
        merged = pd.concat([ex.reindex(columns=cols), inc.reindex(columns=cols)])
    merged = merged[~merged.index.duplicated(keep="last")].sort_index()
    if not isinstance(merged.index, pd.DatetimeIndex):
        merged.index = pd.DatetimeIndex(pd.to_datetime(merged.index, utc=True))
    elif merged.index.tz is None:
        merged.index = merged.index.tz_localize("UTC")
    merged.index.name = "begins_at"

    # Dequeue oldest until within the window.
    if interval == "daily":
        if len(merged) > window_daily_bars:
            merged = merged.iloc[-window_daily_bars:]
    else:
        if "interpolated" not in merged.columns:
            merged["interpolated"] = False
        et_norm = merged.index.tz_convert(ET).normalize()
        uniq = et_norm.unique()  # sorted — index is sorted
        if len(uniq) > window_5m_days:
            cutoff = uniq[-window_5m_days]
            merged = merged[et_norm >= cutoff]

    return merged


# ---------------------------------------------------------------------------
# Expiry resolution (D6 / D12)
# ---------------------------------------------------------------------------


def next_trading_day_default(as_of: date) -> date:
    """Next trading day assuming no holidays: ``as_of`` + 1, skipping weekends.

    Holiday discovery is agent-side (D12): the caller passes the RH-
    discovered ``next_trading_day`` hint when it matters; this fallback
    only applies when no hint is given.

    Args:
        as_of: Signal date (ET date of the signal bar).

    Returns:
        The following weekday.
    """
    d = as_of + timedelta(days=1)
    while d.weekday() >= 5:  # Sat=5, Sun=6
        d += timedelta(days=1)
    return d


def resolve_target_expiry(
    *,
    sleeve: str,
    dte_target: int,
    listed_expirations: list[str] | None,
    as_of_date: date,
    next_trading_day: str | None = None,
) -> tuple[str | None, str | None]:
    """Resolve a candidate's target expiry per D6.

    Range sleeve (burst, 2 DTE): the first listed expiration *strictly
    after* the next trading day — avoids holiday-compressed contracts
    (Dec 23 run: next td Dec 24 → Dec 31, not the half-day Dec 24).
    Breakout sleeves (30 DTE): the nearest listed expiration with
    DTE >= target (default, unchanged from the dry run).

    Args:
        sleeve: Signal sleeve (``burst`` uses the range rule).
        dte_target: Target days-to-expiry for the sleeve.
        listed_expirations: Listed expiration dates (``YYYY-MM-DD``);
            None/empty → unresolved (agent resolves at propose time).
        as_of_date: Signal date (ET date of the signal bar).
        next_trading_day: Optional RH-discovered next trading day (D12);
            None → :func:`next_trading_day_default`.

    Returns:
        ``(target_expiry_iso_or_None, rule)`` — rule is ``"range_2dte"``,
        ``"nearest_ge_target"``, or None for non-option sleeves.
    """
    if sleeve == "underlying_breakout":
        return None, None
    if not listed_expirations:
        return None, ("range_2dte" if sleeve == "burst" else "nearest_ge_target")

    exps = sorted({date.fromisoformat(str(e)[:10]) for e in listed_expirations})
    if sleeve == "burst":
        ntd = (
            date.fromisoformat(next_trading_day)
            if next_trading_day
            else next_trading_day_default(as_of_date)
        )
        after = [e for e in exps if e > ntd]
        return (after[0].isoformat() if after else None), "range_2dte"

    ge = [e for e in exps if (e - as_of_date).days >= dte_target]
    return (ge[0].isoformat() if ge else None), "nearest_ge_target"


# ---------------------------------------------------------------------------
# Snapshot helpers
# ---------------------------------------------------------------------------


def _iso_utc(ts: pd.Timestamp) -> str:
    """Format a Timestamp as a UTC ISO-8601 string (``...Z``)."""
    if ts is None or pd.isna(ts):
        return ""
    ts = pd.Timestamp(ts)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    return ts.tz_convert("UTC").isoformat().replace("+00:00", "Z")


def _rolling_sigma(close: pd.Series) -> np.ndarray:
    """Rolling realized vol (annualized), same formula as ``run_osc_backtest``.

    Args:
        close: 5m close series.

    Returns:
        Annualized sigma array aligned with ``close`` (NaN during warmup).
    """
    log_ret = np.log(close.astype(float)).diff()
    ann = math.sqrt(BARS_PER_DAY * TRADING_DAYS_PER_YEAR)
    rv = log_ret.rolling(RV_WINDOW, min_periods=RV_WINDOW // 2).std() * ann
    return rv.to_numpy(float)


def _daily_adx_mapped(daily: pd.DataFrame, close_index: pd.DatetimeIndex) -> pd.Series:
    """Wilder ADX(14) on stored daily bars, mapped onto the 5m index.

    Args:
        daily: Daily OHLC bars (may be empty / too short → all-NaN).
        close_index: 5m index to align onto.

    Returns:
        ADX series aligned with ``close_index`` (all NaN if daily bars
        are insufficient — the burst gate then fails closed).
    """
    if daily.empty or len(daily) < 15:
        return pd.Series(np.nan, index=close_index)
    adx = compute_adx(
        daily["high"].astype(float),
        daily["low"].astype(float),
        daily["close"].astype(float),
        period=14,
    )
    return map_adx_to_index(adx, close_index)


def _market_snapshot(five_minute: pd.DataFrame) -> dict:
    """Spot + session context at the last completed bar (ET session read)."""
    close = five_minute["close"].astype(float)
    last_ts = five_minute.index[-1]
    et_idx = five_minute.index.tz_convert(ET)
    today = et_idx[-1].date()
    todays_mask = et_idx.date == today
    prev_close_mask = ~todays_mask
    prev_close = (
        float(close[prev_close_mask].iloc[-1]) if prev_close_mask.any() else float("nan")
    )
    spot = float(close.iloc[-1])
    chg = round((spot / prev_close - 1.0) * 100.0, 2) if not math.isnan(prev_close) else None
    return {
        "spot": spot,
        "as_of_bar": _iso_utc(last_ts),
        "as_of_et": str(pd.Timestamp(last_ts).tz_convert(ET)),
        "session": {
            "date": str(today),
            "open": float(five_minute["open"][todays_mask].iloc[0]),
            "high": float(five_minute["high"][todays_mask].max()),
            "low": float(five_minute["low"][todays_mask].min()),
            "close": spot,
            "chg_vs_prev_close_pct": chg,
            "bars_today": int(todays_mask.sum()),
        },
    }


def _candidate_id(ticker: str, ts: pd.Timestamp, sleeve: str, typ: str) -> str:
    """Deterministic candidate id: ``TSM-20261223T2055Z-burst-call``."""
    return f"{ticker}-{ts.strftime('%Y%m%dT%H%M')}Z-{sleeve}-{typ}"


def _synthetic_option(
    *,
    spot: float,
    sigma: float,
    typ: str,
    target_delta: float,
    dte: int,
    budget: float,
    r: float = R_FREE,
) -> tuple[float, float, int]:
    """Synthetic strike / premium / contracts hint (mirrors backtest entry).

    Args:
        spot: Underlying price at the signal bar.
        sigma: Rolling RV at the signal bar (annualized).
        typ: ``"call"`` or ``"put"``.
        target_delta: Target |delta| for the strike solve.
        dte: Target days-to-expiry (pricing tau, NOT the resolved expiry).
        budget: Dollar budget for the position.
        r: Risk-free rate.

    Returns:
        ``(strike, premium_est, contracts_est)``.
    """
    tau = dte / 365.25
    strike = solve_delta_strike(spot, target_delta, tau, sigma, typ, r)
    premium = bs_price(spot, strike, r, sigma, tau, typ)
    contracts = int(budget // (premium * 100.0)) if premium > 0 else 0
    return strike, premium, contracts


# ---------------------------------------------------------------------------
# Run output
# ---------------------------------------------------------------------------


@dataclass
class RunOutput:
    """Result of one :func:`evaluate_ticker` call.

    Attributes:
        market: Spot/session snapshot at the signal bar.
        oscillator: Last-bar oscillator read.
        regime: ADX regime read (+ flip vs previous run).
        slots: Slot occupancy (unchanged by the engine — ``propose`` /
            ``record_decision`` reserve and release slots).
        cooldowns: Cooldown state *after* this run (burst emission sets
            ``burst_last_entry_ts``).
        signal_candidates: Candidates emitted this run (synthetic specs).
        exit_candidates: Exit triggers fired on open positions this run.
        changes: Diff vs the previous run snapshot.
        run_entry: Entry appended to ``state.runs`` (capped at 60).
        events: New events to append to ``state.events`` (capped at 1,000).
    """

    market: dict
    oscillator: dict
    regime: dict
    slots: dict
    cooldowns: dict
    signal_candidates: list[SignalCandidate] = field(default_factory=list)
    exit_candidates: list[dict] = field(default_factory=list)
    changes: dict = field(default_factory=dict)
    run_entry: dict = field(default_factory=dict)
    events: list[dict] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def evaluate_ticker(
    *,
    ticker: str,
    five_minute: pd.DataFrame,
    daily: pd.DataFrame,
    config: TurtleConfig,
    positions: list[Position],
    slots: dict[str, bool],
    cooldowns: dict,
    prev_run: dict | None = None,
    listed_expirations: list[str] | None = None,
    next_trading_day: str | None = None,
    knobs_changed: bool = False,
    now: str | None = None,
) -> RunOutput:
    """Daily read for one ticker: signals + exit management + changes diff.

    Vectorized features on the stored window (<= ~1,560 bars) plus
    open-position management — milliseconds per ticker (D7). Mutates
    ``positions[i].exit_candidate`` in place (first trigger sticks until
    a human decides); no other input is modified, and no I/O happens.

    Args:
        ticker: Ticker symbol (candidate/position id prefix).
        five_minute: 5m bars (UTC index, OHLCV columns).
        daily: Daily bars (UTC date index, OHLCV columns).
        config: Tuned knobs (D8).
        positions: All positions for the ticker; only ``proposed`` /
            ``open`` ones are managed against new bars.
        slots: Current slot occupancy (burst/breakout/underlying_breakout/
            put_breakout/hedge).
        cooldowns: Current cooldown state (``burst_last_entry_ts``).
        prev_run: Previous ``runs[]`` entry (None on first run) — basis
            for the ``changes`` diff.
        listed_expirations: Listed expiration dates for D6 resolution
            (None → candidates carry target DTE only; agent resolves).
        next_trading_day: RH-discovered next trading day (D12 hint for
            the 2 DTE rule; None → today+1 skipping weekends).
        knobs_changed: Whether the caller applied new knobs this run
            (surfaced in ``changes``).
        now: ISO timestamp for this run (None → current UTC time).

    Returns:
        :class:`RunOutput` — apply fields to the ticker state and persist
        via the store.

    Raises:
        ValueError: If 5m bars are insufficient for the feature warmup.
    """
    now = now or datetime.now(UTC).isoformat(timespec="seconds")

    need = max(config.osc_span, EMA_SPAN, SMA_SPAN, BOUND_WINDOW, VOL_WINDOW) + 1
    if len(five_minute) < need:
        raise ValueError(
            f"insufficient 5m bars: need >= {need} for feature warmup, "
            f"have {len(five_minute)} — ingest more history first"
        )

    close = five_minute["close"].astype(float)
    index = five_minute.index
    last_ts = index[-1]
    as_of_date = last_ts.tz_convert(ET).date()

    # --- Features + regime + sigma -----------------------------------------
    feats = compute_oscillator_features(
        close, ema_span=config.osc_span, bound_mult=config.bound_mult
    )
    adx_5m = _daily_adx_mapped(daily, index)
    sigma_px = _rolling_sigma(close)
    market = _market_snapshot(five_minute)
    spot = market["spot"]

    f = feats.iloc[-1]
    adx_last = float(adx_5m.iloc[-1]) if not np.isnan(adx_5m.iloc[-1]) else None
    regime_class = (
        "RANGE" if adx_last is not None and adx_last < config.adx_range_max
        else "TREND" if adx_last is not None
        else "UNKNOWN"
    )
    prev_class = (prev_run or {}).get("regime")
    flipped = bool(
        prev_class is not None
        and prev_class not in (None, "UNKNOWN")
        and regime_class != "UNKNOWN"
        and prev_class != regime_class
    )

    sigma_last = float(sigma_px[-1]) if not np.isnan(sigma_px[-1]) else None
    sig_ok = sigma_last is not None and sigma_last > 0
    adx_ok = adx_last is not None and adx_last < config.adx_range_max

    yo_over_bound = (
        round(float(f["yo"]) / float(f["bound"]), 2)
        if not pd.isna(f["bound"]) and f["bound"] > 0
        else None
    )
    v_sigma = (
        round(float(f["v"]) / float(f["sig_v"]), 2)
        if f["sig_v"] == f["sig_v"] and f["sig_v"] > 0
        else None
    )
    oscillator = {
        "y": round(float(f["y"]), 6),
        "yo": round(float(f["yo"]), 6),
        "sigma_yo": round(float(f["sigma_yo"]), 6),
        "bound": round(float(f["bound"]), 6),
        "yo_over_bound": yo_over_bound,
        "v": round(float(f["v"]), 6),
        "sig_v": round(float(f["sig_v"]), 6),
        "v_sigma": v_sigma,
        "burst": bool(f["burst"]),
        "bursts_last_78": int(feats["burst"].iloc[-78:].sum()),
        "bursts_last_12": int(feats["burst"].iloc[-12:].sum()),
        "consec_outside": int(f["consec_outside"]),
        "outside": bool(f["outside"]),
    }
    regime = {
        "adx": round(adx_last, 2) if adx_last is not None else None,
        "adx_date": str(daily.index[-1].date()) if not daily.empty else None,
        "class": regime_class,
        "prev_class": prev_class,
        "flipped": flipped,
    }

    events: list[dict] = []
    if flipped:
        events.append(
            {
                "ts": now,
                "bar_ts": market["as_of_bar"],
                "type": "regime_flip",
                "detail": {"prev_class": prev_class, "class": regime_class, "adx": regime["adx"]},
            }
        )

    # --- Cooldown gate (bars since last burst entry) -------------------------
    cooldowns = dict(cooldowns)
    burst_last_ts = cooldowns.get("burst_last_entry_ts")
    bars_since_burst: int | None = None
    if burst_last_ts:
        entry_pos = int(index.searchsorted(pd.Timestamp(burst_last_ts)))
        bars_since_burst = (len(index) - 1) - entry_pos
    cooldown_expired = bars_since_burst is None or bars_since_burst >= config.burst_cooldown

    # --- Signal scan on the last bar -----------------------------------------
    candidates: list[SignalCandidate] = []
    consec = int(f["consec_outside"])
    outside = bool(f["outside"])

    def _resolve(sleeve: str, dte: int) -> tuple[str | None, str | None]:
        return resolve_target_expiry(
            sleeve=sleeve,
            dte_target=dte,
            listed_expirations=listed_expirations,
            as_of_date=as_of_date,
            next_trading_day=next_trading_day,
        )

    # Burst: velocity burst within band, ADX gate, slot + cooldown.
    if (
        bool(f["burst"])
        and not outside
        and not slots.get("burst", False)
        and cooldown_expired
        and adx_ok
        and sig_ok
    ):
        direction = 1 if float(f["v"]) > 0 else -1
        typ = "call" if direction > 0 else "put"
        strike, premium, contracts = _synthetic_option(
            spot=spot,
            sigma=float(sigma_last),
            typ=typ,
            target_delta=config.range_delta,
            dte=config.range_dte,
            budget=config.burst_budget,
        )
        if contracts >= 1 and premium > 0:
            expiry, rule = _resolve("burst", config.range_dte)
            candidates.append(
                SignalCandidate(
                    id=_candidate_id(ticker, last_ts, "burst", typ),
                    ticker=ticker,
                    sleeve="burst",
                    instrument="option",
                    type=typ,
                    direction=direction,
                    target_delta=config.range_delta,
                    target_dte=config.range_dte,
                    target_expiry=expiry,
                    expiry_rule=rule,
                    budget=config.burst_budget,
                    synthetic=SyntheticSpec(
                        spot=spot,
                        strike=strike,
                        premium_est=premium,
                        contracts_est=contracts,
                        sigma=float(sigma_last),
                        as_of_bar=market["as_of_bar"],
                    ),
                    signal_bar=market["as_of_bar"],
                    spot=spot,
                    adx=regime["adx"],
                    details={
                        "v_sigma": v_sigma,
                        "yo_over_bound": yo_over_bound,
                        "bursts_last_78": oscillator["bursts_last_78"],
                        "bursts_last_12": oscillator["bursts_last_12"],
                    },
                )
            )
            # Burst emission sets the cooldown (mirrors backtest entry).
            cooldowns["burst_last_entry_ts"] = market["as_of_bar"]
            events.append(
                {
                    "ts": now,
                    "bar_ts": market["as_of_bar"],
                    "type": "cooldown_set",
                    "detail": {
                        "burst_last_entry_ts": market["as_of_bar"],
                        "cooldown_bars": config.burst_cooldown,
                    },
                }
            )

    # Breakout: >= 2 consecutive closes outside the bound, ADX >=
    # breakout_adx_min (trend confirmation — counterpart of the burst
    # sleeve's ADX < adx_range_max range gate; fails closed on NaN).
    adx_bo_ok = adx_last is not None and adx_last >= config.breakout_adx_min
    if (
        consec >= 2
        and adx_bo_ok
        and not slots.get("breakout", False)
        and sig_ok
    ):
        direction = 1 if float(f["yo"]) > 0 else -1
        typ = "call" if direction > 0 else "put"
        strike, premium, contracts = _synthetic_option(
            spot=spot,
            sigma=float(sigma_last),
            typ=typ,
            target_delta=config.breakout_delta,
            dte=config.breakout_dte,
            budget=config.breakout_budget,
        )
        if contracts >= 1 and premium > 0:
            expiry, rule = _resolve("breakout", config.breakout_dte)
            candidates.append(
                SignalCandidate(
                    id=_candidate_id(ticker, last_ts, "breakout", typ),
                    ticker=ticker,
                    sleeve="breakout",
                    instrument="option",
                    type=typ,
                    direction=direction,
                    target_delta=config.breakout_delta,
                    target_dte=config.breakout_dte,
                    target_expiry=expiry,
                    expiry_rule=rule,
                    budget=config.breakout_budget,
                    synthetic=SyntheticSpec(
                        spot=spot,
                        strike=strike,
                        premium_est=premium,
                        contracts_est=contracts,
                        sigma=float(sigma_last),
                        as_of_bar=market["as_of_bar"],
                    ),
                    signal_bar=market["as_of_bar"],
                    spot=spot,
                    adx=regime["adx"],
                    details={
                        "consec_outside": consec,
                        "yo_over_bound": yo_over_bound,
                        "bound": oscillator["bound"],
                    },
                )
            )

    # Underlying breakout: upside oscillator breakout above the 20d high.
    upper_20d = f["upper_20d"]
    if (
        consec >= 2
        and float(f["yo"]) > 0
        and not slots.get("underlying_breakout", False)
        and not pd.isna(upper_20d)
        and spot > float(upper_20d)
        and sig_ok
    ):
        shares = int(config.underlying_breakout_budget // spot)
        if shares >= 1:
            candidates.append(
                SignalCandidate(
                    id=_candidate_id(ticker, last_ts, "underlying_breakout", "stock"),
                    ticker=ticker,
                    sleeve="underlying_breakout",
                    instrument="stock",
                    type="stock",
                    direction=1,
                    target_dte=0,
                    target_expiry=None,
                    expiry_rule=None,
                    budget=config.underlying_breakout_budget,
                    synthetic=SyntheticSpec(
                        spot=spot,
                        strike=None,
                        premium_est=spot,
                        contracts_est=shares,
                        sigma=float(sigma_last) if sigma_last else None,
                        as_of_bar=market["as_of_bar"],
                    ),
                    signal_bar=market["as_of_bar"],
                    spot=spot,
                    adx=regime["adx"],
                    details={
                        "consec_outside": consec,
                        "upper_20d": float(upper_20d),
                        "shares_est": shares,
                    },
                )
            )

    # Put breakout: downside oscillator breakout below the 10d low.
    lower_10d = f["lower_10d"]
    if (
        consec >= 2
        and float(f["yo"]) < 0
        and not slots.get("put_breakout", False)
        and not pd.isna(lower_10d)
        and spot < float(lower_10d)
        and sig_ok
    ):
        strike, premium, contracts = _synthetic_option(
            spot=spot,
            sigma=float(sigma_last),
            typ="put",
            target_delta=config.breakout_delta,
            dte=config.breakout_dte,
            budget=config.put_breakout_budget,
        )
        if contracts >= 1 and premium > 0:
            expiry, rule = _resolve("put_breakout", config.breakout_dte)
            candidates.append(
                SignalCandidate(
                    id=_candidate_id(ticker, last_ts, "put_breakout", "put"),
                    ticker=ticker,
                    sleeve="put_breakout",
                    instrument="option",
                    type="put",
                    direction=-1,
                    target_delta=config.breakout_delta,
                    target_dte=config.breakout_dte,
                    target_expiry=expiry,
                    expiry_rule=rule,
                    budget=config.put_breakout_budget,
                    synthetic=SyntheticSpec(
                        spot=spot,
                        strike=strike,
                        premium_est=premium,
                        contracts_est=contracts,
                        sigma=float(sigma_last),
                        as_of_bar=market["as_of_bar"],
                    ),
                    signal_bar=market["as_of_bar"],
                    spot=spot,
                    adx=regime["adx"],
                    details={
                        "consec_outside": consec,
                        "lower_10d": float(lower_10d),
                        "yo_over_bound": yo_over_bound,
                    },
                )
            )

    # --- Open-position management (synthetic exit triggers) ------------------
    exit_candidates = _manage_positions(
        positions=positions,
        five_minute=five_minute,
        feats=feats,
        sigma_px=sigma_px,
        config=config,
        now=now,
    )
    for ec in exit_candidates:
        events.append(
            {
                "ts": now,
                "bar_ts": ec["bar_ts"],
                "type": "exit_candidate",
                "detail": ec,
            }
        )

    # --- Changes diff vs previous run ----------------------------------------
    prev_ids = {s.get("id") for s in (prev_run or {}).get("signals", [])}
    prev_statuses = (prev_run or {}).get("position_statuses", {})
    cur_statuses = {p.id: p.status for p in positions}
    # First run has no baseline — no slot/status diffs (avoid noise).
    prev_slots = (prev_run or {}).get("slots") or {}
    changes = {
        "regime_flip": flipped,
        "new_signals": [c.id for c in candidates if c.id not in prev_ids],
        "slots_changed": (
            [
                name for name, val in slots.items()
                if prev_slots.get(name) != val
            ]
            if prev_run is not None
            else []
        ),
        "knobs_changed": knobs_changed,
        "positions_status_changed": (
            [
                pid for pid, status in cur_statuses.items()
                if prev_statuses.get(pid) != status
            ]
            if prev_run is not None
            else []
        ),
        "cooldown_expired": bool(
            (prev_run or {}).get("cooldown_active") and cooldown_expired
        ),
    }

    for c in candidates:
        events.append(
            {
                "ts": now,
                "bar_ts": c.signal_bar,
                "type": "signal",
                "detail": {
                    "candidate_id": c.id,
                    "sleeve": c.sleeve,
                    "type": c.type,
                    "direction": c.direction,
                    "target_dte": c.target_dte,
                    "target_expiry": c.target_expiry,
                    "pricing": c.pricing,
                },
            }
        )

    run_entry = {
        "generated_at": now,
        "as_of_bar": market["as_of_bar"],
        "spot": spot,
        "regime": regime_class,
        "yo_over_bound": yo_over_bound,
        "v_sigma": v_sigma,
        "signals": [
            {"id": c.id, "sleeve": c.sleeve, "type": c.type} for c in candidates
        ],
        "changes": changes,
        "slots": dict(slots),
        "cooldowns": cooldowns,
        "cooldown_active": not cooldown_expired,
        "bars_since_burst_entry": bars_since_burst,
        "position_statuses": cur_statuses,
    }

    return RunOutput(
        market=market,
        oscillator=oscillator,
        regime=regime,
        slots=dict(slots),
        cooldowns=cooldowns,
        signal_candidates=candidates,
        exit_candidates=exit_candidates,
        changes=changes,
        run_entry=run_entry,
        events=events,
    )


def _manage_positions(
    *,
    positions: list[Position],
    five_minute: pd.DataFrame,
    feats: pd.DataFrame,
    sigma_px: np.ndarray,
    config: TurtleConfig,
    now: str,
) -> list[dict]:
    """Evaluate synthetic exit triggers on active positions vs new bars.

    Mirrors ``run_osc_backtest`` exits: TP +``opt_tp``; breakout trailing
    SL ``-breakout_trail`` below peak mark; hard SL ``-hard_sl``;
    ``bo_failed``/``cap`` (underlying stock only — breakout options have
    no band-reentry exit and run to expiry or a managed exit); expiry
    date. Marks are synthetic (rolling-RV BS); the agent fetches live
    marks before recommending (D10). The first trigger per position
    sticks (``position.exit_candidate``) until a human decides via
    ``record_decision``.

    Args:
        positions: All positions; only ``proposed``/``open`` are managed.
        five_minute: 5m bars (UTC index).
        feats: Oscillator features aligned with ``five_minute``.
        sigma_px: Rolling-RV sigma array aligned with ``five_minute``.
        config: Knobs (TP/SL/cap).
        now: ISO timestamp for this run.

    Returns:
        Exit-candidate dicts for positions whose first trigger fired.
    """
    if not positions:
        return []

    index = five_minute.index
    closes = five_minute["close"].to_numpy(float)
    outside = feats["outside"].fillna(False).to_numpy(bool)
    n = len(index)
    results: list[dict] = []

    for pos in positions:
        if pos.status not in ("proposed", "open"):
            continue
        entry_pos = int(index.searchsorted(pd.Timestamp(pos.entry_ts)))
        if entry_pos >= n:
            continue  # entry bar trimmed out of the window — nothing to manage
        slice_pos = entry_pos + 1  # manage bars strictly after entry (backtest MOC)
        if slice_pos >= n:
            continue

        trigger: dict | None = None
        if pos.instrument == "stock":
            stock_ref = (
                pos.fill.premium if pos.fill is not None else pos.synthetic.premium_est
            ) or float("nan")
            for j in range(slice_pos, n):
                bars_held = j - entry_pos
                stock_ret = (
                    closes[j] / stock_ref - 1.0
                    if not math.isnan(stock_ref) and stock_ref > 0
                    else 0.0
                )
                if not outside[j]:
                    trigger = _exit_trigger(
                        pos, "bo_failed", index[j], closes[j], closes[j], stock_ref, stock_ret
                    )
                    break
                if bars_held >= config.hedge_cap:
                    trigger = _exit_trigger(
                        pos, "cap", index[j], closes[j], closes[j], stock_ref, stock_ret
                    )
                    break
        else:
            if not pos.target_expiry:
                continue  # unresolved expiry — agent must resolve before propose
            entry_ref = (
                pos.fill.premium if pos.fill is not None else pos.synthetic.premium_est
            )
            if not entry_ref or entry_ref <= 0:
                continue
            peak = entry_ref  # trailing-stop reference (backtest parity)
            expiry_ts = pd.Timestamp(pos.target_expiry, tz="UTC") + timedelta(
                hours=_EXPIRY_HOUR_UTC
            )
            for j in range(slice_pos, n):
                tau = (expiry_ts - index[j]).total_seconds() / (365.25 * 86400.0)
                if tau <= 0:
                    mark = _intrinsic(closes[j], pos.strike, pos.type)
                    trigger = _exit_trigger(pos, "expiry", index[j], closes[j], mark, entry_ref, mark / entry_ref - 1.0)
                    break
                sigma_j = float(sigma_px[j])
                if np.isnan(sigma_j) or sigma_j <= 0 or pos.strike is None:
                    continue  # cannot mark this bar — skip (no trigger)
                mark = bs_price(closes[j], pos.strike, R_FREE, sigma_j, tau, pos.type)
                if not math.isfinite(mark):
                    continue
                peak = max(peak, mark)
                ret = mark / entry_ref - 1.0
                if ret >= config.opt_tp:
                    trigger = _exit_trigger(pos, "tp", index[j], closes[j], mark, entry_ref, ret)
                    break
                if (
                    pos.mode == "breakout"
                    and config.breakout_trail is not None
                    and mark <= peak * (1.0 - config.breakout_trail)
                ):
                    trigger = _exit_trigger(pos, "trail_sl", index[j], closes[j], mark, entry_ref, ret)
                    break
                if mark <= entry_ref * (1.0 - config.hard_sl):
                    trigger = _exit_trigger(pos, "hard_sl", index[j], closes[j], mark, entry_ref, ret)
                    break
                # No band-reentry (bo_failed) exit for breakout options:
                # positions run to expiry or a managed exit (tp/trail/hard_sl).
                # Stock sleeves keep their bo_failed/cap exits (above).

        if trigger is not None and pos.exit_candidate is None:
            pos.exit_candidate = trigger
            results.append(trigger)

    return results


def _exit_trigger(
    pos: Position,
    reason: str,
    bar_ts: pd.Timestamp,
    spot: float,
    mark: float,
    entry_ref: float,
    ret: float,
) -> dict:
    """Build an exit-candidate record (synthetic mark; agent fetches live).

    Args:
        pos: The position being managed.
        reason: Exit trigger (``tp`` / ``hard_sl`` / ``bo_failed`` / ``cap``
            / ``expiry``).
        bar_ts: Bar on which the trigger fired.
        spot: Underlying close at that bar.
        mark: Synthetic mark (option BS price or spot for stock).
        entry_ref: Entry reference premium (fill if present, else synthetic).
        ret: Mark return vs ``entry_ref``.

    Returns:
        Exit-candidate dict (also attached to ``pos.exit_candidate``).
    """
    return {
        "position_id": pos.id,
        "ticker": pos.ticker,
        "reason": reason,
        "bar_ts": _iso_utc(bar_ts),
        "spot": round(float(spot), 4),
        "synthetic_mark": round(float(mark), 4),
        "entry_ref": round(float(entry_ref), 4),
        "ret": round(float(ret), 4),
    }


def _intrinsic(spot: float, strike: float | None, typ: str) -> float:
    """Option intrinsic value at expiry."""
    if strike is None:
        return 0.0
    if typ == "call":
        return max(spot - strike, 0.0)
    return max(strike - spot, 0.0)