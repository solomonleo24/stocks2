"""Options backtester for the turtle breakout hybrid.

Promoted from notebook cell 25 of
``src/strategy/notebooks/turtle_rev_exploration.ipynb``. Walks 5m bars
with MOC (market-on-close) management across three sleeves (the burst /
range mean-reversion sleeve was removed 2026-06-26 — it did not survive
realistic pricing):

- **Breakout** (30 DTE, |Δ|≈0.30, $5k budget): ≥2 consecutive closes
  outside the ±2.5σ bound, ADX ≥ BREAKOUT_ADX_MIN OR |v| > 1.0 * sigma_v
  (displacement; fails closed on NaN ADX and NaN sigma_v). Exits: TP
  +70%, trailing SL −BREAKOUT_TRAIL below peak, hard SL −50%, expiry.
  No band-reentry exit — the 30-DTE thesis gets time to develop
  (positions run ≥ ~15 days unless a managed exit fires first).
- **Underlying breakout**: upside oscillator breakout confirmed above
  the 20-day daily high (same gate: ADX ≥ BREAKOUT_ADX_MIN OR |v| >
  1.0 * sigma_v) → buy underlying shares (~$500–1k notional), exit on
  band re-entry.
- **Put breakout**: downside oscillator breakout confirmed below the
  10-day daily low (same gate) → buy a put option (single leg,
  ~$500–1k budget), exits: TP +70%, hard SL −50%, band re-entry, expiry.

All pricing is synthetic Black-Scholes. By default the engine keeps the
legacy optimistic assumptions (flat RV, VRP = 0, $0 spread, calendar-day
tau). The realism knobs below upgrade it toward live trading conditions
(the CLI's ``--realistic-pricing`` preset wires them together):

- **VRP markup**: pricing vol = RV x ``VRP_MULT`` + ``VRP`` (an IV proxy;
  m_VRP is typically 1.10–1.25 for liquid names).
- **Short-DTE skew**: OTM puts inside ``SKEW_TAU_MAX`` get a vol bump
  (``SKEW_SLOPE`` per unit log-moneyness, capped at ``SKEW_MAX_ADD``) so
  they aren't underpriced relative to calls.
- **Bid-ask spread**: half-spread charged on entry (buy at ask) and on
  exit (sell at bid); ``SPREAD_SHORT`` for DTE <= ``SPREAD_SHORT_DTE``
  (0DTE/2DTE run ~8–10% relative), ``SPREAD_LONG`` otherwise (~2–4%).
- **Trading-minute theta clock**: options with DTE <= ``TRADING_CLOCK_MAX_DTE``
  measure tau in remaining trading minutes / (252 x 390) instead of
  calendar days, so short-dated decay behaves vertically.

Live option pricing for human decisions must come from Robinhood chain
quotes via MCP (AGENTS.md) — synthetic marks are never trade-ready.
"""

from __future__ import annotations

import math
import numpy as np
import pandas as pd

from src.sandbox.pricing.black_scholes import bs_price, bs_delta
from src.strategy.turtle_rev.features import compute_oscillator_features

#: Trading days per year (annualization).
TRADING_DAYS_PER_YEAR = 252

#: 5m bars per trading day (6.5h × 60 / 5 = 78) — used to annualize per-bar
#: realized vol. (390 is minutes/day, NOT bars/day; using it here inflated
#: synthetic sigma by sqrt(5) ≈ 2.24x and skewed every premium/mark.)
BARS_PER_DAY = 78

#: Minutes each 5m bar covers (regular trading hours).
MINUTES_PER_BAR = 5

#: Trading minutes per year (252 sessions × 390 min) — denominator of the
#: intraday trading-minute theta clock for 0DTE/short-DTE options.
TRADING_MINUTES_PER_YEAR = TRADING_DAYS_PER_YEAR * 390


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


def put_skew_sigma(
    sigma: float,
    spot: float,
    strike: float,
    tau: float,
    skew_slope: float,
    skew_max_add: float = 0.10,
    skew_tau_max: float = 0.02,
) -> float:
    """Short-dated OTM put vol markup (skew proxy for flat-vol BS).

    Flat-vol Black-Scholes underprices short-dated OTM puts relative to
    calls. Inside the ``skew_tau_max`` window (~7 calendar days by
    default — covers 0DTE/2DTE quotes), OTM puts (K < S) get
    ``min(skew_max_add, skew_slope * ln(S/K))`` extra vol points. ATM/ITM
    puts, calls, and longer-dated quotes pass through unchanged.

    Args:
        sigma: Base vol (decimal, annualized).
        spot: Underlying price.
        strike: Put strike.
        tau: Time to expiry in years.
        skew_slope: Vol points added per unit of log-moneyness.
        skew_max_add: Cap on the vol add (decimal).
        skew_tau_max: Window (years) in which the skew applies.

    Returns:
        Adjusted vol (decimal, annualized).
    """
    if skew_slope <= 0.0 or tau <= 0.0 or tau > skew_tau_max:
        return sigma
    if strike >= spot:
        return sigma  # ATM/ITM put — no skew markup
    return sigma + min(skew_max_add, skew_slope * math.log(spot / strike))


def trading_tau(
    remaining_bars: int,
    minutes_per_bar: int = MINUTES_PER_BAR,
    minutes_per_year: int = TRADING_MINUTES_PER_YEAR,
) -> float:
    """Time to expiry in years on the intraday trading-minute clock.

    ``tau = remaining trading minutes / (252 x 390)`` instead of calendar
    days, so 0DTE/short-DTE theta decay behaves vertically — afternoon
    decay is real decay, not a calendar-day sliver.

    Args:
        remaining_bars: 5m bars left until expiry (clamped at 0).
        minutes_per_bar: Minutes each bar covers (default 5).
        minutes_per_year: Trading minutes per year (default 252*390).

    Returns:
        tau in years (>= 0).
    """
    return max(remaining_bars, 0) * minutes_per_bar / minutes_per_year


def spread_frac(
    dte: int,
    spread_long: float,
    spread_short: float,
    spread_short_dte: int = 7,
) -> float:
    """Relative bid-ask spread for an option quote at ``dte``.

    Short-dated quotes carry the fatter spread: 0DTE/2DTE single-stock
    options run ~8–10% relative median spread, 30-DTE quotes ~2–4%.
    The backtester charges half of this on entry (buy at ask) and half
    on exit (sell at bid).

    Args:
        dte: Days to expiry of the quote.
        spread_long: Relative spread for DTE > ``spread_short_dte``.
        spread_short: Relative spread for DTE <= ``spread_short_dte``.
        spread_short_dte: DTE threshold separating the two regimes.

    Returns:
        Relative spread as a decimal (e.g. 0.09 = 9%).
    """
    return spread_short if dte <= spread_short_dte else spread_long


def run_osc_backtest(
    close: pd.Series,
    *,
    # --- Option exit parameters -------------------------------------------
    OPT_TP: float = 0.70,
    OPT_TRAIL: float | None = None,
    HARD_SL: float = 0.50,
    # --- DTE / delta / ADX ------------------------------------------------
    BREAKOUT_DTE: int = 30,
    BREAKOUT_DELTA: float = 0.40,
    BREAKOUT_ADX_MIN: float = 25.0,
    BREAKOUT_TRAIL: float = 0.15,
    # --- Budgets ----------------------------------------------------------
    BREAKOUT_BUDGET: float = 5_000.0,
    UNDERLYING_BREAKOUT_BUDGET: float = 750.0,
    PUT_BREAKOUT_BUDGET: float = 750.0,
    # --- Risk controls ----------------------------------------------------
    HEDGE_CAP: int = 390,
    # --- Model knobs (gamma-tuning pass-through) ---------------------------
    BOUND_MULT: float = 2.5,
    OSC_SPAN: int = 30,
    # --- Model ------------------------------------------------------------
    R: float = 0.04,
    VRP: float = 0.0,
    VRP_MULT: float = 1.0,
    # --- Live-style pricing realism (defaults preserve legacy behavior) ----
    SKEW_SLOPE: float = 0.0,
    SKEW_MAX_ADD: float = 0.10,
    SKEW_TAU_MAX: float = 0.02,
    SPREAD_LONG: float = 0.0,
    SPREAD_SHORT: float = 0.0,
    SPREAD_SHORT_DTE: int = 7,
    TRADING_CLOCK_MAX_DTE: int = 0,
    RV_WINDOW: int = 390,
    use_hedge: bool = True,
    # --- Synthetic path injection (permutation testing) -------------------
    close_ov: pd.Series | None = None,
    adx_ov: pd.Series | None = None,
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
        BREAKOUT_DTE: DTE for breakout options.
        BREAKOUT_DELTA: Target |Δ| for breakout strikes.
        BREAKOUT_ADX_MIN: All three breakout sleeves only when ADX >=
            this value OR |v| > 1.0 * sigma_v (displacement; fails
            closed on NaN ADX and NaN sigma_v).
        BREAKOUT_TRAIL: Trailing stop below peak mark for breakout
            positions (fraction; spec −15%). Other sleeves keep the
            global OPT_TRAIL (None = off).
        BREAKOUT_BUDGET: Dollar budget per breakout entry.
        UNDERLYING_BREAKOUT_BUDGET: Dollar notional for underlying
            breakout entries (default ~$750, in the $500–1k range).
        PUT_BREAKOUT_BUDGET: Dollar budget for put breakout entries
            (default ~$750, in the $500–1k range).
        HEDGE_CAP: Max bars an underlying breakout position can ride.
        BOUND_MULT: Expected-amplitude bound multiplier — the expected
            oscillation amplitude is +/- BOUND_MULT * sigma_yo. The skill
            flow tunes this from net-gamma reads (gamma-tuning knob).
        OSC_SPAN: Oscillator EMA span in 5m bars — sets the reversion
            speed of the displacement y (smaller = faster reversion).
            The skill flow tunes this from net-gamma reads.
        R: Continuously compounded risk-free rate (decimal).
        VRP: Additive volatility risk premium (decimal, c_VRP; legacy knob).
        VRP_MULT: Multiplicative VRP markup (decimal, m_VRP): pricing vol
            = RV * VRP_MULT + VRP. Typical m_VRP is 1.10–1.25 for liquid
            names (IV proxy over rolling RV).
        SKEW_SLOPE: Short-DTE OTM put skew — vol points added per unit of
            log-moneyness inside the ``SKEW_TAU_MAX`` window (0 = off).
        SKEW_MAX_ADD: Cap on the skew vol add (decimal).
        SKEW_TAU_MAX: Skew window in years (default 0.02 ≈ 7 calendar days,
            covers 0DTE/2DTE quotes).
        SPREAD_LONG: Relative bid-ask spread for DTE > ``SPREAD_SHORT_DTE``
            (0 = $0 spread, legacy). Live-style: ~0.02–0.04 for 30-DTE.
        SPREAD_SHORT: Relative bid-ask spread for DTE <= ``SPREAD_SHORT_DTE``
            (0 = legacy). Live-style: ~0.08–0.10 for 0DTE/2DTE.
        SPREAD_SHORT_DTE: DTE threshold separating short/long spreads.
        TRADING_CLOCK_MAX_DTE: Options with DTE <= this use the trading-minute
            theta clock (tau = remaining trading minutes / (252*390)) instead
            of calendar days (0 = off, legacy calendar tau).
        RV_WINDOW: Rolling window for realized vol (bars).
        use_hedge: Whether to buy the underlying (shares) on upside
            breakouts — gates the underlying_breakout sleeve.
        close_ov: Override close series (synthetic path for permutation).
        adx_ov: Override ADX series (synthetic path for permutation).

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
    yo_bt = feats["yo"]
    sig_yo_bt = feats["sigma_yo"]
    outside_bt = feats["outside"]
    consec_bt = feats["consec_outside"]
    upper_20d_bt = feats["upper_20d"]
    lower_10d_bt = feats["lower_10d"]
    v_bt = feats["v"]
    vwap_bt = feats["vwap"]

    # Realized vol for synthetic pricing.
    log_ret = np.log(close_ser).diff()
    rv = (
        log_ret.rolling(RV_WINDOW, min_periods=RV_WINDOW // 2).std() * ANN
    )
    # IV proxy: rolling RV marked up by the VRP (multiplicative m_VRP plus
    # additive c_VRP). Defaults (1.0 / 0.0) reproduce the legacy flat-RV path.
    sigma_px = (rv * VRP_MULT + VRP).to_numpy(float)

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
    ts_np = ts_naive.to_numpy()  # datetime64 — searchsorted for expiry bars
    dates_np = ts_naive.normalize().to_numpy()  # session boundaries (0 DTE)

    closes = close_ser.to_numpy(float)
    adx_arr = adx_ser.to_numpy(float)
    # Prior-session ADX — the mapped series is constant within a session,
    # so group by session date, shift one day, reindex per bar. First
    # session → NaN → the rising gate fails closed.
    _sess = adx_ser.index.normalize()
    _adx_day = adx_ser.groupby(_sess).last()
    adx_prev_arr = _adx_day.shift(1).reindex(_sess).to_numpy(float)
    # Rising gate: today's ADX strictly greater than yesterday's
    # (NaN comparisons evaluate False → fail closed).
    adx_rising_arr = adx_arr > adx_prev_arr
    outside_bo_arr = outside_bt.fillna(False).to_numpy(bool)
    consec_bo_arr = consec_bt.to_numpy(int)
    yo_arr = yo_bt.to_numpy(float)
    upper_20d_arr = upper_20d_bt.to_numpy(float)
    lower_10d_arr = lower_10d_bt.to_numpy(float)
    v_arr = v_bt.to_numpy(float)
    vwap_arr = vwap_bt.to_numpy(float)
    # Velocity magnitude gate: |v| > 0.7 * sigma_v (displacement).
    # sigma_v is the rolling std of v over 78 bars (~1 day of 5m bars).
    sig_v_bt = feats["sig_v"]
    v_threshold_arr = 0.7 * sig_v_bt.to_numpy(float)
    v_strong_arr = np.abs(v_arr) > v_threshold_arr
    n = len(close_ser)

    def pos_tau(pos: dict, i: int) -> float:
        """Time to expiry (years) — trading-minute clock or calendar days.

        Positions entered with ``TRADING_CLOCK_MAX_DTE`` carry ``expiry_i``
        (the first bar at/after expiry) and decay on remaining trading
        minutes; everything else uses the legacy calendar-day clock.
        """
        if pos.get("expiry_i") is not None:
            return trading_tau(pos["expiry_i"] - i)
        return (pos["expiry_ts"] - ts_naive[i]).total_seconds() / (
            365.25 * 86400.0
        )

    def opt_mark(pos: dict, i: int, price: float, sigma_i: float) -> float | None:
        """Black-Scholes mark for an open position at bar i.

        Puts mark with the same short-DTE skew-adjusted vol used at entry,
        so marks stay consistent with entry pricing.
        """
        tau = pos_tau(pos, i)
        if tau <= 0:
            return None
        sigma_mark = sigma_i
        if pos["type"] == "put" and SKEW_SLOPE > 0.0:
            sigma_mark = put_skew_sigma(
                sigma_i, price, pos["strike"], tau,
                SKEW_SLOPE, SKEW_MAX_ADD, SKEW_TAU_MAX,
            )
        return bs_price(price, pos["strike"], R, sigma_mark, tau, pos["type"])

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
    # Slots removed — multiple long positions can now be open at once.
    # Each sleeve can have multiple concurrent positions.

    def close_position(
        pos: dict, i: int, value: float, reason: str,
        exit_mark: float | None = None,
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
                        "entry_premium_mid",
                        "spread_frac",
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
                "exit_mark": exit_mark if exit_mark is not None else value,
                "pnl": pnl,
                "bars_held": i - pos["entry_i"],
                "exit_reason": reason,
            }
        )

    def open_option(
        mode: str,
        i: int,
        price: float,
        sigma_i: float,
        typ: str,
        dte: int,
        budget: float,
        direction: int,
        adx_i: float,
        target_delta: float,
    ) -> bool:
        """Enter a synthetic option position at bar i's close.

        Prices at the IV proxy (RV * VRP_MULT + VRP, plus the short-DTE OTM
        put skew), solves the strike at ``target_delta`` on the same vol
        (puts re-solve at the skewed vol), charges the half-spread on entry
        (buy at ask), and sizes against the ask-inclusive premium. Returns
        True when the entry fills (contracts >= 1).
        """
        nonlocal cash
        # 0 DTE always decays on the intraday clock (calendar tau would be 0).
        use_clock = (
            TRADING_CLOCK_MAX_DTE > 0 and dte <= TRADING_CLOCK_MAX_DTE
        ) or dte == 0
        if dte == 0:
            # Intraday expiry: settles at the last bar of the entry session
            # (the next bar marks expiry -> intrinsic).
            nxt = int(
                np.searchsorted(
                    dates_np, dates_np[i] + np.timedelta64(1, "D")
                )
            )
            exp_i = nxt
            expiry_ts = (
                ts_naive[min(exp_i, n - 1)]
                + pd.Timedelta(minutes=MINUTES_PER_BAR)
            )
        else:
            expiry_ts = ts_naive[i] + pd.Timedelta(days=dte)
            exp_i = (
                int(np.searchsorted(ts_np, np.datetime64(expiry_ts)))
                if use_clock
                else None
            )
        tau = trading_tau(exp_i - i) if use_clock else dte / 365.25
        if tau <= 0:
            return False

        # Strike at target |delta|; OTM puts re-solve at the skew-adjusted
        # vol so strike and premium share one IV proxy.
        K = solve_delta_strike(price, target_delta, tau, sigma_i, typ, R)
        sig_eff = sigma_i
        if typ == "put" and SKEW_SLOPE > 0.0:
            sig_eff = put_skew_sigma(
                sigma_i, price, K, tau, SKEW_SLOPE, SKEW_MAX_ADD, SKEW_TAU_MAX
            )
            K = solve_delta_strike(price, target_delta, tau, sig_eff, typ, R)
        prem_mid = bs_price(price, K, R, sig_eff, tau, typ)
        if not (prem_mid > 0):
            return False

        # Live-style spread: buy at the ask (half-spread over the mid).
        hs = spread_frac(dte, SPREAD_LONG, SPREAD_SHORT, SPREAD_SHORT_DTE) / 2.0
        prem_ask = prem_mid * (1.0 + hs)
        contracts = int(budget // (prem_ask * 100.0))
        if contracts < 1:
            return False

        open_pos.append(
            {
                "mode": mode,
                "instrument": "option",
                "type": typ,
                "strike": K,
                "contracts": contracts,
                "shares": 0,
                "entry_premium": prem_ask,
                "entry_premium_mid": prem_mid,
                "spread_frac": 2.0 * hs,
                "sigma_entry": sig_eff,
                "dte": dte,
                "adx_entry": adx_i,
                "dir": direction,
                "entry_ts": ts_naive[i],
                "entry_i": i,
                "peak_mark": prem_ask,
                "expiry_ts": expiry_ts,
                "expiry_i": exp_i,
            }
        )
        cash -= prem_ask * 100.0 * contracts
        return True

    for i in range(n):
        price = closes[i]
        sigma_i = sigma_px[i] if not np.isnan(sigma_px[i]) else np.nan

        # ---- Manage open positions (MOC) ----
        for pos in list(open_pos):
            if pos["instrument"] == "stock":
                # underlying_breakout or hedge: ride until re-entry/cap
                # (band-reentry exit uses the breakout sleeve's band).
                reason = None
                if not outside_bo_arr[i]:
                    reason = "bo_failed"
                elif i - pos["entry_i"] >= HEDGE_CAP:
                    reason = "cap"
                if reason:
                    close_position(pos, i, price, reason)
                    open_pos.remove(pos)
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
                # Managed exits settle at the bid (half-spread haircut);
                # expiry settles at intrinsic — no spread charged.
                if reason == "expiry":
                    value, exit_mark = m, m
                else:
                    exit_mark = m
                    value = m * (1.0 - pos["spread_frac"] / 2.0)
                close_position(pos, i, value, reason, exit_mark=exit_mark)
                open_pos.remove(pos)

        # ---- Signals at close ----
        sig_ok = (not np.isnan(sigma_i)) and sigma_i > 0

        # Breakout trend gate (ALL THREE sleeves): ADX >=
        # BREAKOUT_ADX_MIN AND |v| > 1.0 * sigma_v (displacement);
        # fails closed on NaN ADX and NaN sigma_v (both must be valid).
        adx_gate_ok = (
            not np.isnan(adx_arr[i])
            and not np.isnan(v_threshold_arr[i])
            and adx_arr[i] >= BREAKOUT_ADX_MIN
            and v_strong_arr[i]
        )
        # VWAP direction gate (strict): close > VWAP for calls, close < VWAP for puts.
        vwap_gate_ok = (
            not np.isnan(vwap_arr[i])
            and (
                (yo_arr[i] > 0 and price > vwap_arr[i])  # call: above VWAP
                or (yo_arr[i] < 0 and price < vwap_arr[i])  # put: below VWAP
            )
        )
        if (
            consec_bo_arr[i] >= 2
            and adx_gate_ok
            and vwap_gate_ok
            and sig_ok
        ):
            direction = 1 if yo_arr[i] > 0 else -1
            typ = "call" if direction > 0 else "put"
            open_option(
                "breakout", i, price, sigma_i, typ, BREAKOUT_DTE,
                BREAKOUT_BUDGET, direction, adx_arr[i], BREAKOUT_DELTA,
            )

        # Underlying breakout: upside oscillator breakout confirmed above
        # the 20-day daily high → buy underlying shares (use_hedge gates
        # this sleeve — the production successor of the notebook hedge).
        if (
            use_hedge
            and consec_bo_arr[i] >= 2
            and yo_arr[i] > 0
            and adx_gate_ok
            and vwap_gate_ok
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
                        "entry_premium_mid": price,
                        "spread_frac": 0.0,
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
            consec_bo_arr[i] >= 2
            and yo_arr[i] < 0
            and adx_gate_ok
            and vwap_gate_ok
            and not np.isnan(lower_10d_arr[i])
            and price < lower_10d_arr[i]
            and sig_ok
        ):
            open_option(
                "put_breakout", i, price, sigma_i, "put", BREAKOUT_DTE,
                PUT_BREAKOUT_BUDGET, -1, adx_arr[i], BREAKOUT_DELTA,
            )

        # ---- Mark-to-market equity ----
        mv = 0.0
        for pos in open_pos:
            if pos["instrument"] == "stock":
                mv += price * pos["shares"]
            else:
                m = opt_mark(pos, i, price, sigma_i)
                if m is None:
                    mv += 0.0
                else:
                    # Mark-to-market at the bid — liquidation value.
                    mv += m * (1.0 - pos["spread_frac"] / 2.0) * 100.0 * pos["contracts"]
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
            if m is not None:
                # EOD close sells at the bid (half-spread haircut).
                close_position(
                    pos, last, m * (1.0 - pos["spread_frac"] / 2.0), "eod",
                    exit_mark=m,
                )
            else:
                close_position(
                    pos, last, intrinsic(pos, closes[last]), "eod",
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
