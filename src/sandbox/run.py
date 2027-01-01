"""Sandbox CLI: run one strategy, or sweep a parameter grid.

Examples:
    python -m src.sandbox.run --symbol SPY --start 2024-01-02 --end 2025-01-02 --strategy buyhold
    python -m src.sandbox.run --symbol SPY --start 2024-01-02 --end 2025-01-02 --strategy pcs --params '{"short_delta": 0.25}'
    python -m src.sandbox.run --symbol SPY --start 2022-01-03 --end 2025-01-02 --strategy pcs --sweep '{"short_delta": [0.2, 0.3]}'
"""

from __future__ import annotations

import argparse
import json
from datetime import date as date_type
from pathlib import Path
from typing import Any

from src.sandbox.analysis.metrics import compute_metrics
from src.sandbox.analysis.report import write_report
from src.sandbox.analysis.sweep import run_sweep
from src.sandbox.engine.broker import BrokerConfig
from src.sandbox.engine.harness import SandboxConfig, run_sandbox
from src.sandbox.pricing.vol import RealizedVolModel, VixModel
from src.sandbox.strategies.base import Strategy
from src.sandbox.strategies.band_call_hedge import BandCallHedge
from src.sandbox.strategies.dual_conviction import DualConvictionStrategy
from src.sandbox.strategies.ev_signal import EvSignalStrategy
from src.sandbox.strategies.buy_hold import BuyHoldStrategy
from src.sandbox.strategies.drift_rev import DriftRevEngine
from src.sandbox.strategies.ml_signal import MlSignalStrategy
from src.sandbox.strategies.pcs import PutCreditSpreadStrategy
from src.sandbox.strategies.pmcc import PmccStrategy

STRATEGIES: dict[str, type[Strategy]] = {
    "buyhold": BuyHoldStrategy,
    "pcs": PutCreditSpreadStrategy,
    "pmcc": PmccStrategy,
    "drift": DriftRevEngine,
    "band_call_hedge": BandCallHedge,
    "ml_signal": MlSignalStrategy,
    "ev_signal": EvSignalStrategy,
    "dual_conviction": DualConvictionStrategy,
}

# Strategies whose regime regression needs 5y of pre-start bars.
_WARMUP_STRATEGIES = {"drift": 5, "band_call_hedge": 5}


def _parse_date(value: str) -> date_type:
    """Parse a YYYY-MM-DD argument."""
    return date_type.fromisoformat(value)


def _vol_model(symbol: str, premium: float | None) -> Any:
    """Build the vol model, overriding the premium when given."""
    default = VixModel() if symbol.upper() in ("SPY", "QQQ") else RealizedVolModel()
    if premium is not None:
        default.premium = premium
    return default


def _config(args: argparse.Namespace, start: date_type, end: date_type) -> SandboxConfig:
    """Assemble a SandboxConfig from CLI args and a date range."""
    return SandboxConfig(
        symbol=args.symbol,
        start=start,
        end=end,
        initial_cash=args.cash,
        broker=BrokerConfig(
            option_commission_per_contract=args.commission,
            slippage=args.slippage,
        ),
        vol_model=_vol_model(args.symbol, args.vol_premium),
        spread_multiplier=args.spread_multiplier,
        warmup_years=args.warmup_years,
        chain_monthly_horizon_days=900 if args.strategy in _WARMUP_STRATEGIES else 400,
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entry point.

    Args:
        argv: Argument list (default sys.argv).

    Returns:
        Process exit code.
    """
    parser = argparse.ArgumentParser(prog="src.sandbox.run", description="Options backtesting sandbox")
    parser.add_argument("--symbol", required=True)
    parser.add_argument("--start", required=True, type=_parse_date)
    parser.add_argument("--end", required=True, type=_parse_date)
    parser.add_argument("--strategy", required=True, choices=sorted(STRATEGIES))
    parser.add_argument("--params", default="{}", help="JSON params dict")
    parser.add_argument("--cash", type=float, default=100_000.0)
    parser.add_argument("--commission", type=float, default=0.65)
    parser.add_argument("--slippage", type=float, default=0.0)
    parser.add_argument("--vol-premium", type=float, default=None)
    parser.add_argument("--spread-multiplier", type=float, default=1.0)
    parser.add_argument(
        "--warmup-years",
        type=int,
        default=None,
        help="Years of pre-start bars (defaults to 5 for drift, else 1)",
    )
    parser.add_argument("--sweep", default=None, help="JSON param grid; runs tune/hold-out sweep")
    parser.add_argument("--permutations", type=int, default=0, help="Run baseline + N shuffled-return permutation walks (seeded)")
    parser.add_argument("--seed", type=int, default=42, help="Permutation RNG seed")
    parser.add_argument("--out-dir", default="data/sandbox_reports")
    args = parser.parse_args(argv)
    if args.warmup_years is None:
        args.warmup_years = _WARMUP_STRATEGIES.get(args.strategy, 1)

    params: dict[str, Any] = json.loads(args.params)
    strategy_cls = STRATEGIES[args.strategy]
    out_dir = Path(args.out_dir)

    if args.sweep:
        grid: dict[str, list[Any]] = json.loads(args.sweep)
        result = run_sweep(
            strategy_factory=lambda p: strategy_cls(p),
            config_factory=lambda s, e: _config(args, s, e),
            param_grid=grid,
            start=args.start,
            end=args.end,
        )
        (out_dir).mkdir(parents=True, exist_ok=True)
        (out_dir / f"{args.symbol}_{args.strategy}_sweep.json").write_text(
            json.dumps(result.to_dict(), indent=2, default=str)
        )
        print(json.dumps({"best_params": result.best_params, "best_metric": result.best_metric}, indent=2))
        print(f"wrote {out_dir / (args.symbol + '_' + args.strategy + '_sweep.json')}")
        return 0

    if args.permutations > 0:
        from src.sandbox.analysis.permutation import run_permutation_test

        perm = run_permutation_test(
            strategy_factory=lambda p: strategy_cls({**params, **p}),
            config_factory=lambda s, e: _config(args, s, e),
            start=args.start,
            end=args.end,
            n=args.permutations,
            seed=args.seed,
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        perm_path = out_dir / f"{args.symbol}_{args.strategy}_permutation.json"
        perm_path.write_text(json.dumps(perm.to_dict(), indent=2, default=str))
        print(json.dumps({"baseline": perm.baseline.to_dict(), "p_value": perm.p_value, "n": perm.n, "rank_by": perm.rank_by}, indent=2))
        print(f"wrote {perm_path}")
        return 0

    config = _config(args, args.start, args.end)
    result = run_sandbox(config, strategy_cls(params))
    from src.sandbox.data.market import MarketData

    market = MarketData.load(args.symbol, args.start, args.end)
    metrics = compute_metrics(result, market, config.initial_cash)
    md_path, json_path = write_report(result, metrics, out_dir, f"{args.symbol}_{args.strategy}")
    print(json.dumps(metrics.to_dict(), indent=2))
    print(f"wrote {md_path} and {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())