"""CLI: python -m src.sandbox.promote --tickers SPY,QQQ --strategy drift [--execute]

Reads passers from screened_universe when --tickers is omitted, builds
one PromotionManifest per ticker, and runs the orchestrator.
Dry-run (review only) unless --execute. Without --client-module the
CLI reports manifests and exits; wire the MCP adapter via
--client-module src.sandbox.promotion.broker_adapter:create_broker_client.
"""

from __future__ import annotations

import argparse
import importlib
import logging
from datetime import date as date_type, timedelta

from src.sandbox.promotion.manifest import PromotionManifest, RiskLimits
from src.sandbox.promotion.orchestrator import PromotionOrchestrator
from src.sandbox.promotion.store import PromotionStore

# Production default params per strategy — changes here alter the
# promoted manifest hash, so they are deliberate, validated changes.
DEFAULT_PARAMS: dict[str, dict] = {
    # 2026-12-30: IV/RV entry gate on the PCS sleeve. Tuned in-sample
    # SPY 2022-2024, hold-out 2025-2026 improved Sharpe 0.730 -> 0.750
    # and cut max DD; see data/sandbox_reports/gate_* + perm note below.
    "drift": {"pcs_iv_rv_min": 1.25, "pcs_rv_window": 30},
}

STRATEGIES = {
    "drift": ("src.sandbox.strategies.drift_rev", "DriftRevEngine"),
    "pcs": ("src.sandbox.strategies.pcs", "PutCreditSpreadStrategy"),
    "pmcc": ("src.sandbox.strategies.pmcc", "PmccStrategy"),
    "buy_hold": ("src.sandbox.strategies.buy_hold", "BuyHoldStrategy"),
}


def _load_strategy(name: str):
    mod, cls = STRATEGIES[name]
    return getattr(importlib.import_module(mod), cls)


def _passers_from_screen(db: str) -> list[str]:
    from src.screening.storage import ScreenedUniverseStorage
    rows = ScreenedUniverseStorage(sqlite_path=db).get_latest()
    return sorted({r["ticker"] for r in rows if r.get("ticker")})


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Promote sandbox-validated strategies to live RH flow.")
    ap.add_argument("--tickers", help="Comma-separated tickers (default: latest screened_universe passers)")
    ap.add_argument("--strategy", default="drift", choices=sorted(STRATEGIES))
    ap.add_argument("--execute", action="store_true", help="Place orders (default: review-only dry run)")
    ap.add_argument("--account", default="")
    ap.add_argument("--db", default="data/stocks.db")
    ap.add_argument("--store", default="data/promotion.db")
    ap.add_argument("--client-module", default="", help="dotted.path:factory returning a BrokerClient")
    ap.add_argument("--allow-multi-leg", action="store_true", help="Only once account is option_level_3")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO)

    tickers = [t.strip().upper() for t in args.tickers.split(",") if t.strip()] if args.tickers else _passers_from_screen(args.db)
    if not tickers:
        print("No tickers: pass --tickers or run the screener first.")
        return 1
    cls = _load_strategy(args.strategy)
    end = date_type.today()
    manifests = [
        PromotionManifest(strategy_cls=cls, params=dict(DEFAULT_PARAMS.get(args.strategy, {})), symbol=t,
                          validated_window=(end - timedelta(days=365 * 6), end),
                          risk=RiskLimits(allow_multi_leg=args.allow_multi_leg, dry_run=not args.execute))
        for t in tickers
    ]
    if not args.client_module:
        print(f"{len(manifests)} manifest(s) built for {args.strategy} (dry-run={not args.execute}); "
              "no BrokerClient — pass --client-module to execute against RH.")
        for m in manifests:
            print(f"  {m.symbol} hash={m.hash} window={m.validated_window}")
        return 0
    mod_name, _, factory = args.client_module.partition(":")
    client = getattr(importlib.import_module(mod_name), factory)()
    try:
        store = PromotionStore(args.store)
        orch = PromotionOrchestrator(client, store, account_number=args.account, execute=args.execute)
        for symbol, results in orch.promote_all(manifests).items():
            for r in results:
                print(f"{symbol} {r.state} ref_id={r.ref_id} approval={r.approval_id} order={r.order_id} {r.detail}")
    finally:
        close = getattr(client, "close", None)
        if callable(close):
            close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
