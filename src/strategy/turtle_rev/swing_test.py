"""CLI for the swing trading backtester (1h bars, ATR sizing).

Usage::

    python -m src.strategy.turtle_rev.swing_test --ticker SPY
    python -m src.strategy.turtle_rev.swing_test --ticker AAPL --days 365 --exit-mode atr_trail
    python -m src.strategy.turtle_rev.swing_test --ticker QQQ --donchian-low-window 15

Fetches hourly bars from Yahoo Finance, runs the oscillator breakout
system with classic turtle position sizing (ATR-based) and trailing stops.

Advisory only — never places orders (AGENTS.md).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from src.strategy.turtle_rev.backtest_swing import (
    SwingConfig,
    fetch_hourly_data,
    fetch_daily_adx,
    run_swing_backtest,
    print_summary,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Swing trading backtester — 1h bars, ATR sizing, trailing stops."
    )
    parser.add_argument(
        "--ticker",
        default="SPY",
        help="Ticker symbol (default: SPY)",
    )
    parser.add_argument(
        "--interval",
        choices=["30m", "1h"],
        default="30m",
        help="Bar interval: '30m' (default, ~60 days history) or '1h' (~730 days history)",
    )
    parser.add_argument(
        "--days",
        type=int,
        default=60,
        help="Trailing calendar days of data (default: 60 for 30m; Yahoo caps at ~60 for 30m, ~730 for 1h)",
    )
    parser.add_argument(
        "--equity",
        type=float,
        default=100_000.0,
        help="Starting equity for position sizing (default: $100,000)",
    )
    parser.add_argument(
        "--risk-pct",
        type=float,
        default=0.01,
        help="Fraction of equity risked per unit (default: 0.01 = 1%%)",
    )
    parser.add_argument(
        "--atr-window",
        type=int,
        default=20,
        help="ATR lookback period for N (default: 20)",
    )
    parser.add_argument(
        "--exit-mode",
        choices=["donchian_low", "atr_trail"],
        default="donchian_low",
        help="Exit strategy: 'donchian_low' (10-day Donchian low breakdown) or "
             "'atr_trail' (ATR trailing stop) (default: donchian_low)",
    )
    parser.add_argument(
        "--donchian-low-window",
        type=int,
        default=10,
        help="Donchian low lookback window in bars (default: 10; only used with exit_mode=donchian_low)",
    )
    parser.add_argument(
        "--atr-trail-mult",
        type=float,
        default=2.0,
        help="ATR multiplier for trailing stop (default: 2.0; only used with exit_mode=atr_trail)",
    )
    parser.add_argument(
        "--osc-span",
        type=int,
        default=30,
        help="Oscillator EMA span in 1h bars (default: 30)",
    )
    parser.add_argument(
        "--bound-mult",
        type=float,
        default=3.0,
        help="Expected-amplitude bound multiplier (default: 3.0)",
    )
    parser.add_argument(
        "--breakout-n",
        type=int,
        default=2,
        help="Consecutive closes outside bound for breakout (default: 2)",
    )
    parser.add_argument(
        "--velocity-threshold",
        type=float,
        default=0.0,
        help="Minimum velocity (|v|) multiple of sigma_v for entry (default: 0.0 = off; "
             "e.g. 1.0 requires |v| > 1.0 * sigma_v)",
    )
    parser.add_argument(
        "--no-adx-gate",
        action="store_true",
        help="Disable ADX gate (entries fire on oscillator breakout alone)",
    )
    parser.add_argument(
        "--adx-threshold",
        type=float,
        default=35.0,
        help="ADX threshold for trend confirmation (default: 35.0)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit JSON summary instead of human-readable output",
    )

    args = parser.parse_args(argv)

    # Build configuration
    config = SwingConfig(
        interval=args.interval,
        days=args.days,
        equity=args.equity,
        risk_pct=args.risk_pct,
        atr_window=args.atr_window,
        atr_trail_mult=args.atr_trail_mult,
        exit_mode=args.exit_mode,
        donchian_low_window=args.donchian_low_window,
        osc_span=args.osc_span,
        bound_mult=args.bound_mult,
        breakout_n=args.breakout_n,
        velocity_threshold=args.velocity_threshold,
        use_adx_gate=not args.no_adx_gate,
        adx_threshold=args.adx_threshold,
    )

    # Fetch data
    try:
        data = fetch_hourly_data(args.ticker, config.days, config.interval)
    except Exception as e:
        print(f"Error fetching data: {e}", file=sys.stderr)
        return 1

    # Fetch daily ADX for trend gate
    adx_series = None
    if config.use_adx_gate:
        try:
            adx_series = fetch_daily_adx(args.ticker, data.index)
            if adx_series is None:
                print("Warning: daily ADX fetch failed — ADX gate disabled", file=sys.stderr)
                config.use_adx_gate = False
        except Exception as e:
            print(f"Warning: ADX fetch failed ({e}) — ADX gate disabled", file=sys.stderr)
            config.use_adx_gate = False

    # Run backtest
    trades_df, equity_series = run_swing_backtest(data, config, adx_series=adx_series)

    # Output results
    if args.json:
        summary = {
            "ticker": args.ticker,
            "config": {
                "days": config.days,
                "equity": config.equity,
                "risk_pct": config.risk_pct,
                "atr_window": config.atr_window,
                "exit_mode": config.exit_mode,
                "donchian_low_window": config.donchian_low_window,
                "atr_trail_mult": config.atr_trail_mult,
                "osc_span": config.osc_span,
                "bound_mult": config.bound_mult,
                "breakout_n": config.breakout_n,
                "velocity_threshold": config.velocity_threshold,
                "use_adx_gate": config.use_adx_gate,
                "adx_threshold": config.adx_threshold,
            },
            "n_trades": int(len(trades_df)),
            "total_pnl": float(trades_df["pnl"].sum()) if len(trades_df) else 0.0,
            "total_return_pct": float(
                trades_df["pnl"].sum() / config.equity * 100.0
            ) if len(trades_df) else 0.0,
            "final_equity": float(equity_series.iloc[-1]),
            "win_rate": float((trades_df["pnl"] > 0).mean()) if len(trades_df) else 0.0,
            "max_drawdown": float(
                ((equity_series - equity_series.cummax()) / equity_series.cummax()).min()
            ) * 100.0,
            "exit_reasons": trades_df.groupby("exit_reason")["pnl"].agg(["count", "sum"]).to_dict() if len(trades_df) else {},
        }
        print(json.dumps(summary, indent=2))
    else:
        print_summary(trades_df, equity_series, config)

        # Save trade ledger
        if len(trades_df) > 0:
            out = Path("data/turtle_rev") / f"{args.ticker.lower()}_swing_trades.csv"
            out.parent.mkdir(parents=True, exist_ok=True)
            trades_df.round(2).to_csv(out, index=False)
            print(f"\nTrade ledger -> {out}")

    return 0


if __name__ == "__main__":
    sys.exit(main())