"""Options backtester for the turtle mean-reversion hybrid.

Promoted from notebook cell 25 of
``src/strategy/notebooks/turtle_rev_exploration.ipynb``. Walks 5m bars
with MOC (market-on-close) management across four sleeves:

- **Burst** (2 DTE, |Δ|≈0.40, $2k budget): velocity burst within band,
  ADX < 20 gate. Exits: TP +70%, hard SL −50%, expiry.
- **Breakout** (30 DTE, |Δ|≈0.30, $5k budget): ≥2 consecutive closes
  outside the ±3σ bound, ADX ≥ BREAKOUT_ADX_MIN (trend confirmation,
  fails closed on NaN). Exits: TP +70%, trailing SL −BREAKOUT_TRAIL
  below peak, hard SL −50%, expiry. No band-reentry exit — the 30-DTE
  thesis gets time to develop (positions run ≥ ~15 days unless a
  managed exit fires first).
- **Underlying breakout**: upside oscillator breakout confirmed above
  the 20-day daily high → buy underlying shares (~$500–1k notional),
  exit on band re-entry.
- **Put breakout**: downside oscillator breakout confirmed below the
  10-day daily low → buy a put option (single leg, ~$500–1k budget),
  exits: TP +70%, hard SL −50%, band re-entry, expiry.

All pricing is synthetic Black-Scholes at rolling realized vol + VRP
(plan caveats: entry premiums optimistic, $0 commissions/spread). Live
option pricing for human decisions must come from Robinhood chain quotes
via MCP (AGENTS.md).
"""

from __future__ import annotations

import math
import numpy as np
import pandas as pd

from src.backtest.bs import bs_price, bs_delta
from src.strategy.turtle_rev.features import (
    BURST_MULT,
    compute_adx,
    compute_oscillator_features,
)

#: Trading days per year (annualization).
TRADING_DAYS_PER_YEAR = 252

#: 5m bars per trading day (6.5h × 60 / 5 = 78) — used to annualize per-bar
#: realized vol. (390 is minutes/day, NOT bars/day; using it here inflated
#: synthetic sigma by sqrt(5) ≈ 2.24x and skewed every premium/mark.)
BARS_PER_DAY = 78


def solve_delta_strike(
    spot: float,
    target_delta: float,
    tau: float,
    sigma: float,
    typ: str,
    r: float = 0.04,
) -> float:
    """Strike with |delta| == target_delta (bisection), rounded to $1.

    Monotonicity differs by type: call |delta| *decreases* with K, put
    |delta| *increases* with K — the bisection direction must follow.
    (Pre-fix bug: the put branch was inverted, so every put solve ran to
    the spot*1.5 bound, pricing a deep-ITM put whose premium exceeded the
    budget -> contracts=0 -> all downside entries silently skipped.)

    Args:
        spot: Underlying price.
        target_delta: Target |delta| (e.g. 0.40).
        tau: Time to expiry in years.
        sigma: Volatility (decimal, annualized).
        typ: "call" or "put".
        r: Risk-free rate (decimal).

    Returns:
        Strike rounded to $1.
    """
    lo, hi = spot * 0.5, spot * 1.5
    for _ in range(60):
        mid = (lo + hi) / 2.0
        d = abs(bs_delta(spot, mid, r, sigma, tau, typ))
        if typ == "call":
            # |delta| decreases with K: d > target -> K too low -> raise lo
            lo, hi = (mid, hi) if d > target_delta else (lo, mid)
        else:
            # |delta| increases with K: d < target -> K too low -> raise lo
            lo, hi = (mid, hi) if d < target_delta else (lo, mid)
    return round((lo + hi) / 2.0)


def run_osc_backtest(
    close: pd.Series,
    *,
    # --- Option exit parameters -------------------------------------------
    OPT_TP: float = 0.70,
    OPT_TRAIL: float | None = None,
    HARD_SL: float = 0.50,
    # --- DTE / delta / ADX ------------------------------------------------
    RANGE_DTE: int = 2,
    BREAKOUT_DTE: int = 30,
    RANGE_DELTA: float = 0.40,
    BREAKOUT_DELTA: float = 0.30,
    ADX_RANGE_MAX: float = 20.0,
    BREAKOUT_ADX_MIN: float = 30.0,
    BREAKOUT_TRAIL: float = 0.15,
    # --- Budgets ----------------------------------------------------------
    BURST_BUDGET: float = 2_000.0,
    BREAKOUT_BUDGET: float = 5_000.0,
    UNDERLYING_BREAKOUT_BUDGET: float = 750.0,
    PUT_BREAKOUT_BUDGET: float = 750.0,
    # --- Risk controls ----------------------------------------------------
    BURST_COOLDOWN: int = 12,
    HEDGE_CAP: int = 390,
    # --- Model knobs (gamma-tuning pass-through) ---------------------------
    BOUND_MULT: float = 3.0,
    OSC_SPAN: int = 30,
    # --- Model ------------------------------------------------------------
    R: float = 0.04,
    VRP: float = 0.0,
    RV_WINDOW: int = 390,
    use_hedge: bool = True,
    # --- Synthetic path injection (permutation testing) -------------------
    close_ov: pd.Series | None = None,
    adx_ov: pd.Series | None = None,
    detrend_velocity: bool = False,
) -> tuple[pd.DataFrame, pd.Series]:
    """Walk the 5m bars with the oscillator state machine (MOC management).

    Option exits: TP at +OPT_TP on the mark; trailing stop below the peak
    mark (breakout positions: BREAKOUT_TRAIL, default −15%; other sleeves:
    OPT_TRAIL, None -> off); hard SL at −HARD_SL; everything settles at
    expiry intrinsic. Breakout options have NO band-reentry exit — they
    run to expiry or a managed exit (>= ~15 days by construction). Upside
    breakouts add an underlying hedge (use_hedge) that rides until band
    re-entry/cap.

    Args:
        close: 5m close prices, oldest first, DatetimeIndex.
        OPT_TP: Take-profit as fraction of entry premium (e.g. 0.70 = +70%).
        OPT_TRAIL: Trailing stop below peak mark (fraction); None disables.
        HARD_SL: Hard stop below entry premium (fraction, e.g. 0.50).
        RANGE_DTE: Days-to-expiry for burst options (bars mapped 1:1).
        BREAKOUT_DTE: DTE for breakout options.
        RANGE_DELTA: Target |Δ| for burst strikes.
        BREAKOUT_DELTA: Target |Δ| for breakout strikes.
        ADX_RANGE_MAX: Burst options only when ADX < this value.
        BREAKOUT_ADX_MIN: Breakout options only when ADX >= this value
            (trend confirmation; fails closed on NaN ADX).
        BREAKOUT_TRAIL: Trailing stop below peak mark for breakout
            positions (fraction; spec −15%). Other sleeves keep the
            global OPT_TRAIL (None = off).
        BURST_BUDGET: Dollar budget per burst entry.
        BREAKOUT_BUDGET: Dollar budget per breakout entry.
        UNDERLYING_BREAKOUT_BUDGET: Dollar notional for underlying
            breakout entries (default ~$750, in the $500–1k range).
        PUT_BREAKOUT_BUDGET: Dollar budget for put breakout entries
            (default ~$750, in the $500–1k range).
        BURST_COOLDOWN: Minimum bars between burst entries.
        HEDGE_CAP: Max bars an underlying breakout position can ride.
        BOUND_MULT: Expected-amplitude bound multiplier — the expected
            oscillation amplitude is +/- BOUND_MULT * sigma_yo. The skill
            flow tunes this from net-gamma reads (gamma-tuning knob).
        OSC_SPAN: Oscillator EMA span in 5m bars — sets the reversion
            speed of the displacement y (smaller = faster reversion).
            The skill flow tunes this from net-gamma reads.
        R: Continuously compounded risk-free rate (decimal).
        VRP: Volatility risk premium added to RV (decimal).
        RV_WINDOW: Rolling window for realized vol (bars).
        use_hedge: Whether to buy the underlying (shares) on upside
            breakouts — gates the underlying_breakout sleeve.
        close_ov: Override close series (synthetic path for permutation).
        adx_ov: Override ADX series (synthetic path for permutation).
        detrend_velocity: If True, burst velocity uses yo.diff() instead of
            y.diff() (oscillator-consistent but weaker edge — see plan §6b).

    Returns:
        (trades_df, equity_series) — trade ledger and per-bar equity curve.

    Raises:
        ValueError: If close has insufficient history.
    """
    close_ser = close if close_ov is None else close_ov
    adx_ser = adx_ov

    ANN = math.sqrt(BARS_PER_DAY * TRADING_DAYS_PER_YEAR)

    # --- Features (backward-looking; signal at bar t acts at t's close) --
    # BOUND_MULT / OSC_SPAN are the gamma-tuning pass-through knobs: the
    # skill flow maps net-gamma reads to slightly tuned values and hands
    # them to the CLI (see __main__.py).
    feats = compute_oscillator_features(
        close_ser, ema_span=OSC_SPAN, bound_mult=BOUND_MULT
    )
    y_loc = feats["y"]
    yo_bt = feats["yo"]
    sig_yo_bt = feats["sigma_yo"]
    outside_bt = feats["outside"]
    consec_bt = feats["consec_outside"]
    upper_20d_bt = feats["upper_20d"]
    lower_10d_bt = feats["lower_10d"]

    # Burst velocity: raw y-velocity, or fully detrended (yo velocity).
    v_loc = feats["v"] if not detrend_velocity else yo_bt.diff()
    sig_v_bt = v_loc.rolling(78, min_periods=39).std()

    # Realized vol for synthetic pricing.
    log_ret = np.log(close_ser).diff()
    rv = (
        log_ret.rolling(RV_WINDOW, min_periods=RV_WINDOW // 2).std() * ANN
    )
    sigma_px = (rv + VRP).to_numpy(float)

    # ADX — if not overridden, compute daily and map to 5m timeline.
    if adx_ser is None:
        # Need daily OHLC for ADX; only close is available here. Fall back
        # to a proxy ADX computed from close-only ranges (not a true ADX,
        # but keeps the backtest self-contained when daily OHLC isn't passed).
        # Callers that need real ADX should pass adx_ov computed from daily
        # OHLC via compute_adx() and merged/ffilled onto the 5m index.
        adx_ser = _proxy_adx(close_ser)

    ts_naive = close_ser.index
    if ts_naive.tz is not None:
        ts_naive = ts_naive.tz_localize(None)

    closes = close_ser.to_numpy(float)
    adx_arr = adx_ser.to_numpy(float)
    consec_arr = consec_bt.to_numpy(int)
    outside_arr = outside_bt.fillna(False).to_numpy(bool)
    yo_arr = yo_bt.to_numpy(float)
    v_arr = v_loc.to_numpy(float)
    sigv_arr = sig_v_bt.to_numpy(float)
    upper_20d_arr = upper_20d_bt.to_numpy(float)
    lower_10d_arr = lower_10d_bt.to_numpy(float)
    n = len(close_ser)

    def solve_strike(
        spot: float,
        target_delta: float,
        tau: float,
        sigma: float,
        typ: str,
    ) -> float:
        """Strike with |delta| == target (bisection), rounded to $1."""
        return solve_delta_strike(spot, target_delta, tau, sigma, typ, R)

    def opt_mark(pos: dict, i: int, price: float, sigma_i: float) -> float | None:
        """Black-Scholes mark for an open position at bar i."""
        tau = (pos["expiry_ts"] - ts_naive[i]).total_seconds() / (
            365.25 * 86400.0
        )
        if tau <= 0:
            return None
        return bs_price(price, pos["strike"], R, sigma_i, tau, pos["type"])

    def intrinsic(pos: dict, price: float) -> float:
        """Intrinsic value at expiry."""
        if pos["type"] == "call":
            return max(price - pos["strike"], 0.0)
        return max(pos["strike"] - price, 0.0)

    # --- State machine ----------------------------------------------------
    cash = 100_000.0
    open_pos: list[dict] = []
    trades: list[dict] = []
    equity = np.zeros(n)
    last_burst_entry = -10**9
    burst_slot = bo_slot = hedge_slot = underlying_slot = put_slot = False

    def close_position(
        pos: dict, i: int, value: float, reason: str
    ) -> None:
        nonlocal cash
        if pos["instrument"] == "option":
            cash += value * 100.0 * pos["contracts"]
            pnl = (value - pos["entry_premium"]) * 100.0 * pos["contracts"]
        else:
            cash += value * pos["shares"]
            pnl = (value - pos["entry_premium"]) * pos["shares"]
        trades.append(
            {
                **{
                    k: pos[k]
                    for k in (
                        "mode",
                        "instrument",
                        "type",
                        "strike",
                        "contracts",
                        "shares",
                        "entry_premium",
                        "sigma_entry",
                        "dte",
                        "adx_entry",
                        "dir",
                        "entry_ts",
                        "entry_i",
                        "peak_mark",
                    )
                },
                "exit_ts": ts_naive[i],
                "exit_value": value,
                "pnl": pnl,
                "bars_held": i - pos["entry_i"],
                "exit_reason": reason,
            }
        )

    for i in range(n):
        price = closes[i]
        sigma_i = sigma_px[i] if not np.isnan(sigma_px[i]) else np.nan

        # ---- Manage open positions (MOC) ----
        for pos in list(open_pos):
            if pos["instrument"] == "stock":
                # underlying_breakout or hedge: ride until re-entry/cap
                reason = None
                if not outside_arr[i]:
                    reason = "bo_failed"
                elif i - pos["entry_i"] >= HEDGE_CAP:
                    reason = "cap"
                if reason:
                    close_position(pos, i, price, reason)
                    open_pos.remove(pos)
                    if pos["mode"] == "underlying_breakout":
                        underlying_slot = False
                    else:
                        hedge_slot = False
                continue

            m = opt_mark(pos, i, price, sigma_i)
            reason = None
            if m is None:
                m, reason = intrinsic(pos, price), "expiry"
            else:
                pos["peak_mark"] = max(pos["peak_mark"], m)
                # Breakout positions trail at BREAKOUT_TRAIL (spec: −15%
                # from peak); other sleeves keep the global OPT_TRAIL.
                trail_frac = (
                    BREAKOUT_TRAIL if pos["mode"] == "breakout" else OPT_TRAIL
                )
                ret = m / pos["entry_premium"] - 1.0
                if ret >= OPT_TP:
                    reason = "tp"
                elif (
                    trail_frac is not None
                    and m <= pos["peak_mark"] * (1.0 - trail_frac)
                ):
                    reason = "trail_sl"
                elif HARD_SL is not None and m <= pos["entry_premium"] * (
                    1.0 - HARD_SL
                ):
                    reason = "hard_sl"
                # No band-reentry (bo_failed) exit for breakout options:
                # the 30-DTE thesis is given time to develop — positions
                # run to expiry or a managed exit (tp/trail/hard_sl).
                # Stock sleeves keep their bo_failed/cap exits above.
            if reason:
                close_position(pos, i, m, reason)
                open_pos.remove(pos)
                if pos["mode"] == "burst":
                    burst_slot = False
                elif pos["mode"] == "underlying_breakout":
                    underlying_slot = False
                elif pos["mode"] == "put_breakout":
                    put_slot = False
                else:
                    bo_slot = False

        # ---- Signals at close ----
        adx_ok = (not np.isnan(adx_arr[i])) and adx_arr[i] < ADX_RANGE_MAX
        sig_ok = (not np.isnan(sigma_i)) and sigma_i > 0

        # Burst signal: options only, ADX < 20, within band.
        burst = (
            not np.isnan(sigv_arr[i])
            and abs(v_arr[i]) > BURST_MULT * sigv_arr[i]
        )
        within_band = not outside_arr[i]
        if (
            burst
            and within_band
            and not burst_slot
            and (i - last_burst_entry) >= BURST_COOLDOWN
            and adx_ok
            and sig_ok
        ):
            direction = 1 if v_arr[i] > 0 else -1
            typ = "call" if direction > 0 else "put"
            tau = RANGE_DTE / 365.25
            K = solve_strike(price, RANGE_DELTA, tau, sigma_i, typ)
            prem = bs_price(price, K, R, sigma_i, tau, typ)
            contracts = int(BURST_BUDGET // (prem * 100.0))
            if contracts >= 1 and prem > 0:
                open_pos.append(
                    {
                        "mode": "burst",
                        "instrument": "option",
                        "type": typ,
                        "strike": K,
                        "contracts": contracts,
                        "shares": 0,
                        "entry_premium": prem,
                        "sigma_entry": sigma_i,
                        "dte": RANGE_DTE,
                        "adx_entry": adx_arr[i],
                        "dir": direction,
                        "entry_ts": ts_naive[i],
                        "entry_i": i,
                        "peak_mark": prem,
                        "expiry_ts": ts_naive[i]
                        + pd.Timedelta(days=RANGE_DTE),
                    }
                )
                cash -= prem * 100.0 * contracts
                burst_slot = True
                last_burst_entry = i

        # Breakout signal: 30 DTE options, ADX >= BREAKOUT_ADX_MIN (trend
        # confirmation — the counterpart of the burst sleeve's ADX < 20
        # range gate; fails closed on NaN ADX).
        adx_bo_ok = (
            not np.isnan(adx_arr[i]) and adx_arr[i] >= BREAKOUT_ADX_MIN
        )
        if (
            consec_arr[i] >= 2
            and adx_bo_ok
            and not bo_slot
            and sig_ok
        ):
            direction = 1 if yo_arr[i] > 0 else -1
            typ = "call" if direction > 0 else "put"
            tau = BREAKOUT_DTE / 365.25
            K = solve_strike(price, BREAKOUT_DELTA, tau, sigma_i, typ)
            prem = bs_price(price, K, R, sigma_i, tau, typ)
            contracts = int(BREAKOUT_BUDGET // (prem * 100.0))
            if contracts >= 1 and prem > 0:
                open_pos.append(
                    {
                        "mode": "breakout",
                        "instrument": "option",
                        "type": typ,
                        "strike": K,
                        "contracts": contracts,
                        "shares": 0,
                        "entry_premium": prem,
                        "sigma_entry": sigma_i,
                        "dte": BREAKOUT_DTE,
                        "adx_entry": adx_arr[i],
                        "dir": direction,
                        "entry_ts": ts_naive[i],
                        "entry_i": i,
                        "peak_mark": prem,
                        "expiry_ts": ts_naive[i]
                        + pd.Timedelta(days=BREAKOUT_DTE),
                    }
                )
                cash -= prem * 100.0 * contracts
                bo_slot = True

        # Underlying breakout: upside oscillator breakout confirmed above
        # the 20-day daily high → buy underlying shares (use_hedge gates
        # this sleeve — the production successor of the notebook hedge).
        if (
            use_hedge
            and consec_arr[i] >= 2
            and yo_arr[i] > 0
            and not underlying_slot
            and not np.isnan(upper_20d_arr[i])
            and price > upper_20d_arr[i]
            and sig_ok
        ):
            shares = int(UNDERLYING_BREAKOUT_BUDGET // price)
            if shares >= 1:
                open_pos.append(
                    {
                        "mode": "underlying_breakout",
                        "instrument": "stock",
                        "type": "call",
                        "strike": float("nan"),
                        "contracts": 0,
                        "shares": shares,
                        "entry_premium": price,
                        "sigma_entry": sigma_i,
                        "dte": 0,
                        "adx_entry": adx_arr[i],
                        "dir": 1,
                        "entry_ts": ts_naive[i],
                        "entry_i": i,
                        "peak_mark": price,
                        "expiry_ts": ts_naive[i],
                    }
                )
                cash -= price * shares
                underlying_slot = True

        # Put breakout: downside oscillator breakout confirmed below the
        # 10-day daily low → buy a put option (single leg).
        if (
            consec_arr[i] >= 2
            and yo_arr[i] < 0
            and not put_slot
            and not np.isnan(lower_10d_arr[i])
            and price < lower_10d_arr[i]
            and sig_ok
        ):
            typ = "put"
            tau = BREAKOUT_DTE / 365.25
            K = solve_strike(price, BREAKOUT_DELTA, tau, sigma_i, typ)
            prem = bs_price(price, K, R, sigma_i, tau, typ)
            contracts = int(PUT_BREAKOUT_BUDGET // (prem * 100.0))
            if contracts >= 1 and prem > 0:
                open_pos.append(
                    {
                        "mode": "put_breakout",
                        "instrument": "option",
                        "type": typ,
                        "strike": K,
                        "contracts": contracts,
                        "shares": 0,
                        "entry_premium": prem,
                        "sigma_entry": sigma_i,
                        "dte": BREAKOUT_DTE,
                        "adx_entry": adx_arr[i],
                        "dir": -1,
                        "entry_ts": ts_naive[i],
                        "entry_i": i,
                        "peak_mark": prem,
                        "expiry_ts": ts_naive[i]
                        + pd.Timedelta(days=BREAKOUT_DTE),
                    }
                )
                cash -= prem * 100.0 * contracts
                put_slot = True

        # ---- Mark-to-market equity ----
        mv = 0.0
        for pos in open_pos:
            if pos["instrument"] == "stock":
                mv += price * pos["shares"]
            else:
                m = opt_mark(pos, i, price, sigma_i)
                mv += (m if m is not None else 0.0) * 100.0 * pos["contracts"]
        equity[i] = cash + mv

    # Force-close anything still open at the last bar.
    last = n - 1
    for pos in open_pos:
        if pos["instrument"] == "stock":
            close_position(pos, last, closes[last], "eod")
        else:
            m = opt_mark(
                pos, last, closes[last],
                sigma_px[last] if not np.isnan(sigma_px[last]) else pos["sigma_entry"],
            )
            close_position(
                pos,
                last,
                m if m is not None else intrinsic(pos, closes[last]),
                "eod",
            )

    trades_df = pd.DataFrame(trades)
    equity_series = pd.Series(equity, index=close_ser.index, name="equity")
    return trades_df, equity_series


# --- Internal helpers -----------------------------------------------------


def _proxy_adx(close: pd.Series) -> pd.Series:
    """Close-only proxy ADX when daily OHLC isn't available.

    Not a true Wilder ADX — computes a trend-strength measure from
    close-based returns over the ADX period. Used only when the caller
    doesn't pass adx_ov; for production runs, pass real daily ADX.

    Args:
        close: Close price series.

    Returns:
        Proxy ADX series aligned with ``close``.
    """
    rets = close.pct_change().abs().fillna(0.0)
    # Strength = mean absolute return over the ADX window, scaled to 0-100.
    window = 14
    strength = rets.rolling(window, min_periods=window).mean() * 1000.0
    # Normalize roughly to ADX-like range.
    return strength.clip(0, 100)
