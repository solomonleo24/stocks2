"""CLI for the turtle mean-reversion hybrid backtester.

Usage::

    python -m src.strategy.turtle_rev --ticker SPY
    python -m src.strategy.turtle_rev --ticker SPY --days 59 --json
    python -m src.strategy.turtle_rev --ticker SPY --bound-mult 2.5 --osc-span 24 --json
    python -m src.strategy.turtle_rev --ticker SPY --realistic-pricing --json

Fetches 5m bars from Yahoo Finance (trailing ~60 days max), builds the
oscillator features, runs ``run_osc_backtest`` with the v4 validated
config, and prints a performance summary plus the trade ledger.

Gamma alignment (skill flow): net-gamma reads (or a gamma equivalent) are
mapped to slightly tuned oscillator knobs and passed through here —
``--bound-mult`` (expected amplitude: bound = +/- c * sigma_yo) and
``--osc-span`` (reversion speed: oscillator EMA span; smaller = faster
reversion). Both are echoed in the ``--json`` summary so the calling
skill can audit exactly which tuned config produced a result.

Live-style pricing: ``--realistic-pricing`` upgrades the synthetic marks
toward live trading conditions — VRP markup (RV x 1.15), bid-ask spread
(3% 30-DTE / 9% 0-7 DTE, half-spread on entry and exit), short-DTE OTM
put skew (+0.5 vol per unit log-moneyness, <= ~7d), and the trading-minute
theta clock for <= 2 DTE options. Individual flags (``--vrp-mult``,
``--vrp-add``, ``--skew-slope``, ``--spread-long``, ``--spread-short``,
``--spread-short-dte``, ``--trading-clock-dte``) override the preset.
Defaults reproduce the legacy optimistic path (flat RV, VRP=0, $0 spread,
calendar tau).

Advisory / backtest only — never places orders (AGENTS.md).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import yfinance as yf

from src.strategy.turtle_rev.backtest import run_osc_backtest
from src.strategy.turtle_rev.features import compute_adx

# Promoted to a shared util (used by the daily state machine too); the
# CLI keeps the private alias for backward compatibility.
from src.strategy.turtle_rev.features import map_adx_to_index as _map_adx_to_index


def _fetch_daily_adx(ticker: str, close_index: pd.DatetimeIndex) -> pd.Series | None:
    """Fetch daily OHLC and compute Wilder ADX(14), mapped onto the 5m index.

    The breakout sleeve is gated on real daily ADX (>= 30 = trend). The
    backtest's close-only proxy ADX does not track the true indicator, so
    without this the gate is effectively unreliable. Returns None if the
    daily fetch fails (caller falls back to the proxy with a warning).

    Args:
        ticker: Ticker symbol.
        close_index: 5m close index to align the mapped ADX to.

    Returns:
        ADX series aligned to ``close_index``, or None on fetch failure.
    """
    end = pd.Timestamp.now(tz="America/New_York")   # include latest session
    start = end - pd.Timedelta(days=400)   # warm-up margin for Wilder(14)
    d = yf.download(
        ticker,
        start=start,
        end=end,
        interval="1d",
        auto_adjust=True,
        progress=False,
        prepost=False,
    )
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = d.columns.get_level_values(0)
    d = d.dropna(subset=["High", "Low", "Close"])
    if d.empty:
        return None
    adx = compute_adx(d["High"], d["Low"], d["Close"], period=14)
    return _map_adx_to_index(adx, close_index)


def _fetch_5m(ticker: str, days: int) -> pd.Series:
    """Fetch 5m close prices for ``ticker`` over the trailing ``days``.

    Yahoo caps 5m history at the trailing 60 days.

    Args:
        ticker: Ticker symbol.
        days: Number of calendar days to request.

    Returns:
        Close price series, DatetimeIndex.
    """
    # end = now (NOT normalize()): include the most recent (completed)
    # trading session — the daily-test use case needs the latest bars.
    end = pd.Timestamp.now(tz="America/New_York")
    start = end - pd.Timedelta(days=days)

    raw = yf.download(
        ticker,
        start=start,
        end=end,
        interval="5m",
        auto_adjust=True,
        progress=False,
        prepost=False,
    )
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    raw = raw.dropna(subset=["Close"])
    if raw.empty:
        raise RuntimeError(
            f"no {ticker} 5m bars returned for the requested range — Yahoo "
            f"caps 5m history at the trailing ~60 days; use --days 59 or less"
        )
    close = raw["Close"].sort_index()
    print(
        f"{ticker} 5m: {len(close)} bars  {close.index[0]} -> {close.index[-1]}",
        file=sys.stderr,   # keep stdout pure for --json consumers
    )
    return close


def _summarize(trades_df: pd.DataFrame, equity: pd.Series, capital: float) -> None:
    """Print a performance summary mirroring notebook cell 26."""
    if trades_df.empty:
        print("no trades")
        return

    peak = equity.cummax()
    dd = (equity - peak) / peak
    tot = trades_df["pnl"].sum()
    wins = trades_df[trades_df["pnl"] > 0]
    losses = trades_df[trades_df["pnl"] <= 0]

    print(f"total P&L: ${tot:,.0f}  ({tot / capital * 100:.2f}% of capital)")
    print(
        f"final equity: ${equity.iloc[-1]:,.0f}   "
        f"max drawdown: {dd.min() * 100:.2f}%"
    )
    if len(wins) and len(losses):
        print(
            f"win rate: {len(wins) / len(trades_df) * 100:.1f}%  "
            f"avg win ${wins['pnl'].mean():,.0f}  "
            f"avg loss ${losses['pnl'].mean():,.0f}"
        )
    print("\nby mode x instrument:")
    print(
        trades_df.groupby(["mode", "instrument"])["pnl"]
        .agg(["count", "sum", "mean"])
        .round(0)
        .to_string()
    )
    print("\nby exit reason:")
    print(
        trades_df.groupby("exit_reason")["pnl"]
        .agg(["count", "sum"])
        .round(0)
        .to_string()
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Turtle mean-reversion hybrid backtester (5m options)."
    )
    parser.add_argument("--ticker", default="SPY", help="Ticker symbol")
    parser.add_argument(
        "--days", type=int, default=59,
        help="Trailing calendar days of 5m data (Yahoo caps 5m history at "
             "the trailing ~60 days; 59 is the safe max)",
    )
    parser.add_argument(
        "--opt-tp", type=float, default=0.70, help="Take-profit fraction"
    )
    parser.add_argument(
        "--hard-sl", type=float, default=0.50, help="Hard stop-loss fraction"
    )
    parser.add_argument(
        "--breakout-dte", type=int, default=30, help="Breakout option DTE"
    )
    parser.add_argument(
        "--breakout-adx-min", type=float, default=35.0,
        help="Breakout ADX gate (all three breakout sleeves: entries "
             "only when ADX >= this AND rising vs the prior session; "
             "trend confirmation, fails closed on NaN; default 35)",
    )
    parser.add_argument(
        "--breakout-trail", type=float, default=0.15,
        help="Breakout trailing stop below peak mark (fraction; "
             "spec −15%%; default 0.15)",
    )
    parser.add_argument(
        "--breakout-budget", type=float, default=5_000.0,
        help="Breakout entry budget ($)",
    )
    parser.add_argument(
        "--underlying-breakout-budget", type=float, default=750.0,
        help="Dollar notional for underlying breakout entries (default $750)",
    )
    parser.add_argument(
        "--put-breakout-budget", type=float, default=750.0,
        help="Dollar budget for put breakout entries (default $750)",
    )
    parser.add_argument(
        "--no-hedge", action="store_true",
        help="Disable the underlying breakout buy (underlying_breakout sleeve)",
    )
    parser.add_argument(
        "--bound-mult", type=float, default=3.0,
        help="Expected-amplitude bound multiplier (bound = +/- c * sigma_yo). "
             "Gamma-tuning knob; skill flow passes net-gamma-derived values "
             "(default 3.0)",
    )
    parser.add_argument(
        "--osc-span", type=int, default=30,
        help="Oscillator EMA span in 5m bars — reversion speed (smaller = "
             "faster reversion). Gamma-tuning knob (default 30)",
    )
    # --- Live-style pricing realism (None = not set; resolved against the
    # --realistic-pricing preset or the legacy defaults below) ------------
    parser.add_argument(
        "--realistic-pricing", action="store_true",
        help="Preset: VRP markup x1.15, spread 3%% (30-DTE) / 9%% (<=7-DTE), "
             "short-DTE OTM put skew (slope 0.5), trading-minute theta clock "
             "for <=2 DTE. Individual flags override the preset.",
    )
    parser.add_argument(
        "--vrp-mult", type=float, default=None,
        help="Multiplicative VRP markup m_VRP (pricing vol = RV * m_VRP + "
             "c_VRP; typical 1.10-1.25; default 1.0)",
    )
    parser.add_argument(
        "--vrp-add", type=float, default=None,
        help="Additive VRP c_VRP in vol points (decimal; default 0.0)",
    )
    parser.add_argument(
        "--skew-slope", type=float, default=None,
        help="Short-DTE OTM put skew: vol points per unit log-moneyness "
             "inside the ~7-day window (default 0.0 = off)",
    )
    parser.add_argument(
        "--spread-long", type=float, default=None,
        help="Relative bid-ask spread for DTE > --spread-short-dte "
             "(default 0.0; live-style ~0.02-0.04)",
    )
    parser.add_argument(
        "--spread-short", type=float, default=None,
        help="Relative bid-ask spread for DTE <= --spread-short-dte "
             "(default 0.0; live-style ~0.08-0.10 for 0DTE/2DTE)",
    )
    parser.add_argument(
        "--spread-short-dte", type=int, default=None,
        help="DTE threshold separating short/long spreads (default 7)",
    )
    parser.add_argument(
        "--trading-clock-dte", type=int, default=None,
        help="Options with DTE <= this use the trading-minute theta clock "
             "(tau = remaining trading min / 252*390; default 0 = off)",
    )
    parser.add_argument(
        "--json", action="store_true", help="Emit JSON summary"
    )
    args = parser.parse_args(argv)

    # Resolve pricing realism knobs: explicit flag > --realistic-pricing
    # preset > legacy default (flat RV, VRP=0, $0 spread, calendar tau).
    PRESET = {
        "vrp_mult": 1.15, "vrp_add": 0.0, "skew_slope": 0.5,
        "spread_long": 0.03, "spread_short": 0.09, "spread_short_dte": 7,
        "trading_clock_dte": 2,
    }
    LEGACY = {
        "vrp_mult": 1.0, "vrp_add": 0.0, "skew_slope": 0.0,
        "spread_long": 0.0, "spread_short": 0.0, "spread_short_dte": 7,
        "trading_clock_dte": 0,
    }
    base = PRESET if args.realistic_pricing else LEGACY

    def _pick(key: str, explicit) -> float | int:
        return base[key] if explicit is None else explicit

    vrp_mult = _pick("vrp_mult", args.vrp_mult)
    vrp_add = _pick("vrp_add", args.vrp_add)
    skew_slope = _pick("skew_slope", args.skew_slope)
    spread_long = _pick("spread_long", args.spread_long)
    spread_short = _pick("spread_short", args.spread_short)
    spread_short_dte = _pick("spread_short_dte", args.spread_short_dte)
    trading_clock_dte = _pick("trading_clock_dte", args.trading_clock_dte)

    close = _fetch_5m(args.ticker, args.days)

    # Real daily Wilder ADX(14) for the breakout trend gate; the backtest's
    # close-only proxy does not track the true indicator.
    adx_5m = _fetch_daily_adx(args.ticker, close.index)
    adx_source = "daily_wilder14" if adx_5m is not None else "proxy_close_only"
    if adx_5m is None:
        print(
            "warning: daily ADX fetch failed — falling back to close-only "
            "proxy ADX (breakout trend gate unreliable)",
            file=sys.stderr,
        )

    trades_df, equity = run_osc_backtest(
        close,
        adx_ov=adx_5m,
        OPT_TP=args.opt_tp,
        HARD_SL=args.hard_sl,
        BREAKOUT_DTE=args.breakout_dte,
        BREAKOUT_ADX_MIN=args.breakout_adx_min,
        BREAKOUT_TRAIL=args.breakout_trail,
        BREAKOUT_BUDGET=args.breakout_budget,
        UNDERLYING_BREAKOUT_BUDGET=args.underlying_breakout_budget,
        PUT_BREAKOUT_BUDGET=args.put_breakout_budget,
        use_hedge=not args.no_hedge,
        BOUND_MULT=args.bound_mult,
        OSC_SPAN=args.osc_span,
        VRP=vrp_add,
        VRP_MULT=vrp_mult,
        SKEW_SLOPE=skew_slope,
        SPREAD_LONG=spread_long,
        SPREAD_SHORT=spread_short,
        SPREAD_SHORT_DTE=int(spread_short_dte),
        TRADING_CLOCK_MAX_DTE=int(trading_clock_dte),
    )

    if args.json:
        summary = {
            "ticker": args.ticker,
            "n_trades": int(len(trades_df)),
            "total_pnl": float(trades_df["pnl"].sum()) if len(trades_df) else 0.0,
            "final_equity": float(equity.iloc[-1]),
            "win_rate": float(
                (trades_df["pnl"] > 0).mean()
            ) if len(trades_df) else 0.0,
            # gamma-tuning knobs actually used — echo for the skill flow's audit
            "bound_mult": args.bound_mult,
            "osc_span": args.osc_span,
            "breakout_adx_min": args.breakout_adx_min,
            "breakout_trail": args.breakout_trail,
            "adx_source": adx_source,
            # pricing-realism knobs actually used — audit trail
            "realistic_pricing": args.realistic_pricing,
            "vrp_mult": vrp_mult,
            "vrp_add": vrp_add,
            "skew_slope": skew_slope,
            "spread_long": spread_long,
            "spread_short": spread_short,
            "spread_short_dte": int(spread_short_dte),
            "trading_clock_max_dte": int(trading_clock_dte),
        }
        print(json.dumps(summary, indent=2))
    else:
        _summarize(trades_df, equity, capital=100_000.0)

        out = Path("data/turtle_rev") / f"{args.ticker.lower()}_osc_bt_trades.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        trades_df.round(2).to_csv(out, index=False)
        print(f"\ntrade ledger -> {out}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
