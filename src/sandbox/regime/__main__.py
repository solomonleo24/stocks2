"""Regime filter CLI — classify one ticker's current regime and route it.

Examples:
    python -m src.sandbox.regime --ticker SPY
    python -m src.sandbox.regime --ticker AAPL --json
    python -m src.sandbox.regime --ticker TSLA --trend-min-pct 0.08

Loads bars through the sandbox parquet cache (downloading on a miss),
computes features, classifies with the ordered rule table, routes to the
registered engine, and prints a SignalEnvelope as JSON (or a human read).
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date as date_type, timedelta
from pathlib import Path

import pandas as pd

from src.sandbox.data import cache as cache_mod
from src.sandbox.regime.classifier import RegimeClassifier
from src.sandbox.regime.config import RegimeConfig
from src.sandbox.regime.features import FeatureCalculator
from src.sandbox.regime.router import build_default_router


def _load_bars(symbol: str, end: date_type, lookback_days: int) -> pd.DataFrame:
    """Load trailing daily bars for ``symbol`` via the sandbox cache."""
    start = end - timedelta(days=int(lookback_days * 1.6))  # calendar→trading slack
    return cache_mod.load_or_download(cache_mod.DEFAULT_CACHE_DIR, symbol.upper(), start, end)


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m src.sandbox.regime",
        description=(
            "Daily-close regime filter: price data → regime → engine → signal. "
            "Single-ticker v1; see .agents/plans/regime_filter_plan.md."
        ),
    )
    p.add_argument("--ticker", required=True, help="Symbol to classify (e.g. SPY).")
    p.add_argument("--end", default=None, help="As-of date YYYY-MM-DD (default today).")
    p.add_argument(
        "--trend-min-pct", type=float, default=None, help="Override drift-up trend threshold (fraction)."
    )
    p.add_argument(
        "--pullback-drop-pct", type=float, default=None, help="Override pullback drop threshold (negative fraction)."
    )
    p.add_argument("--bear-drawdown-pct", type=float, default=None, help="Override bear drawdown threshold.")
    p.add_argument("--json", action="store_true", dest="as_json", help="Emit machine-readable JSON envelope.")
    return p


def _config_from_args(args: argparse.Namespace) -> RegimeConfig:
    overrides: dict[str, float | int] = {}
    for flag in ("trend_min_pct", "pullback_drop_pct", "bear_drawdown_pct"):
        value = getattr(args, flag, None)
        if value is not None:
            overrides[flag] = value
    return RegimeConfig(**overrides) if overrides else RegimeConfig()


def run(ticker: str, config: RegimeConfig, end: date_type | None = None, as_json: bool = False) -> int:
    """Execute the full pipeline; returns a process exit code."""
    today = end or date_type.today()

    try:
        bars = _load_bars(ticker, today, lookback_days=config.sma_period + 40)
    except FileNotFoundError:
        print(f"error: no cached data for {ticker.upper()} and download failed", file=sys.stderr)
        return 2

    calculator = FeatureCalculator(config)
    try:
        features = calculator.compute(bars)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 3

    read = RegimeClassifier(config).classify(ticker=ticker.upper(), features=features)
    envelopes = build_default_router().route(read)

    payload = [env.model_dump(mode="json") for env in envelopes]
    record = {"regime": read.regime.value, "features": features.model_dump(mode="json"), "signals": payload}
    if as_json:
        print(json.dumps(record, indent=2))
    else:
        f = features
        print(
            f"{read.ticker}: regime={read.regime.value.upper()} "
            f"(close={f.close:.2f} vs SMA{config.sma_period}={f.sma_200:.2f}, "
            f"trend3m={f.trend_3m:+.1%}, off_high_1m={f.off_high_1m:+.1%}, dd={f.drawdown:+.1%})\n"
            + "\n".join(f"  [{e.engine}] {e.action}: {e.rationale}" for e in envelopes)
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = _parser().parse_args(argv)
    end = date_type.fromisoformat(args.end) if args.end else None
    try:
        config = _config_from_args(args)
    except Exception as exc:  # pydantic ValidationError
        print(f"error: invalid threshold override — {exc}", file=sys.stderr)
        return 2
    return run(ticker=args.ticker, config=config, end=end, as_json=args.as_json)


if __name__ == "__main__":
    raise SystemExit(main())