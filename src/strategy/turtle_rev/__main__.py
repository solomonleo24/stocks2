"""CLI for the turtle mean-reversion hybrid backtester.

Usage::

    python -m src.strategy.turtle_rev --ticker SPY
    python -m src.strategy.turtle_rev --ticker SPY --days 59 --detrend-velocity
    python -m src.strategy.turtle_rev --ticker SPY --json
    python -m src.strategy.turtle_rev --ticker SPY --bound-mult 2.5 --osc-span 24 --json

Fetches 5m bars from Yahoo Finance (trailing ~60 days max), builds the
oscillator features, runs ``run_osc_backtest`` with the v4 validated
config, and prints a performance summary plus the trade ledger.

Gamma alignment (skill flow): net-gamma reads (or a gamma equivalent) are
mapped to slightly tuned oscillator knobs and passed through here —
``--bound-mult`` (expected amplitude: bound = +/- c * sigma_yo) and
``--osc-span`` (reversion speed: oscillator EMA span; smaller = faster
reversion). Both are echoed in the ``--json`` summary so the calling
skill can audit exactly which tuned config produced a result.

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

    The burst sleeve is gated on real daily ADX (< 20 = range regime). The
    backtest's close-only proxy ADX sits almost always below that gate, so
    without this the regime filter is effectively disabled. Returns None if
    the daily fetch fails (caller falls back to the proxy with a warning).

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
        "--range-dte", type=int, default=2, help="Burst option DTE"
    )
    parser.add_argument(
        "--breakout-dte", type=int, default=30, help="Breakout option DTE"
    )
    parser.add_argument(
        "--adx-max", type=float, default=20.0,
        help="Burst ADX gate (burst only when ADX < this)",
    )
    parser.add_argument(
        "--breakout-adx-min", type=float, default=30.0,
        help="Breakout ADX gate (breakout only when ADX >= this; "
             "trend confirmation, fails closed on NaN; default 30)",
    )
    parser.add_argument(
        "--breakout-trail", type=float, default=0.15,
        help="Breakout trailing stop below peak mark (fraction; "
             "spec −15%%; default 0.15)",
    )
    parser.add_argument(
        "--burst-budget", type=float, default=2_000.0,
        help="Burst entry budget ($)",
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
    parser.add_argument(
        "--detrend-velocity", action="store_true",
        help="Use yo.diff() for burst velocity (weaker edge, see plan §6b)",
    )
    parser.add_argument(
        "--json", action="store_true", help="Emit JSON summary"
    )
    args = parser.parse_args(argv)

    close = _fetch_5m(args.ticker, args.days)

    # Real daily Wilder ADX(14) for the burst regime gate; the backtest's
    # close-only proxy sits ~always under the gate, disabling the filter.
    adx_5m = _fetch_daily_adx(args.ticker, close.index)
    adx_source = "daily_wilder14" if adx_5m is not None else "proxy_close_only"
    if adx_5m is None:
        print(
            "warning: daily ADX fetch failed — falling back to close-only "
            "proxy ADX (burst regime gate effectively disabled)",
            file=sys.stderr,
        )

    trades_df, equity = run_osc_backtest(
        close,
        adx_ov=adx_5m,
        OPT_TP=args.opt_tp,
        HARD_SL=args.hard_sl,
        RANGE_DTE=args.range_dte,
        BREAKOUT_DTE=args.breakout_dte,
        ADX_RANGE_MAX=args.adx_max,
        BREAKOUT_ADX_MIN=args.breakout_adx_min,
        BREAKOUT_TRAIL=args.breakout_trail,
        BURST_BUDGET=args.burst_budget,
        BREAKOUT_BUDGET=args.breakout_budget,
        UNDERLYING_BREAKOUT_BUDGET=args.underlying_breakout_budget,
        PUT_BREAKOUT_BUDGET=args.put_breakout_budget,
        use_hedge=not args.no_hedge,
        detrend_velocity=args.detrend_velocity,
        BOUND_MULT=args.bound_mult,
        OSC_SPAN=args.osc_span,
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
