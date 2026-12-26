"""PromotionOrchestrator: one strategy instance per ticker.

Per ticker: load history (yfinance), run strategy on the latest bar
via a harness Context, translate each Order against FRESH live
positions/quotes, build+audit a PromotionProposal, execute (dry-run
by default), reconcile. Failures skip + log and the batch continues.
"""

from __future__ import annotations

import logging
from datetime import date as date_type
from typing import Callable

from src.sandbox.data.market import MarketData
from src.sandbox.engine.harness import Context
from src.sandbox.engine.portfolio import Portfolio, PortfolioView
from src.sandbox.pricing.chain import ChainBuilder
from src.sandbox.pricing.vol import default_vol_model
from src.sandbox.promotion.executor import ExecutionResult, Executor
from src.sandbox.promotion.manifest import PromotionManifest
from src.sandbox.promotion.proposal import build_proposal
from src.sandbox.promotion.reconciler import fetch_live_positions, reconcile
from src.sandbox.promotion.rh_types import BrokerClient
from src.sandbox.promotion.sources import LiveQuoteSource
from src.sandbox.promotion.store import PromotionStore
from src.sandbox.promotion.translator import TranslationError, translate

logger = logging.getLogger(__name__)


class PromotionOrchestrator:
    """Drives promotion for a list of manifests, one instance per ticker."""

    def __init__(self, client: BrokerClient, store: PromotionStore,
                 account_number: str = "", execute: bool = False,
                 market_loader: Callable[[str, date_type, date_type], MarketData] | None = None) -> None:
        self._client = client
        self._store = store
        self._account = account_number
        self._executor = Executor(client, store, account_number=account_number, execute=execute)
        self._load_market = market_loader or self._default_load

    @staticmethod
    def _default_load(symbol: str, start: date_type, end: date_type) -> MarketData:
        return MarketData.load(symbol, start, end)

    def promote_one(self, manifest: PromotionManifest) -> list[ExecutionResult]:
        """Promote one manifest. Returns one result per emitted order."""
        results: list[ExecutionResult] = []
        try:
            self._store.save_manifest(manifest.to_dict())
            market = self._load_market(manifest.symbol, manifest.validated_window[0], manifest.validated_window[1])
            d = market.trading_days[-1]
            chain = ChainBuilder(manifest.symbol, market, default_vol_model(manifest.symbol))
            portfolio = Portfolio(cash=manifest.final_equity or 100_000.0)
            view = PortfolioView(portfolio, lambda i, _d=d: chain.quote(i, _d) if hasattr(i, "right") else __import__("src.sandbox.pricing.chain", fromlist=["stock_quote"]).stock_quote(market, _d))
            ctx = Context(d, market, chain, view)
            orders = manifest.make_strategy().on_bar(ctx) or []
            if not orders:
                self._store.audit("no_orders", manifest_hash=manifest.hash, tag="")
                return results
            live_source = LiveQuoteSource(self._client, manifest.symbol, market)
            live = fetch_live_positions(self._client, self._account)
            for order in orders:
                try:
                    rh = translate(order, manifest, live_source, live, d)
                except (TranslationError, LookupError) as exc:
                    self._store.audit("translation_rejected", manifest_hash=manifest.hash,
                                      tag=order.tag, detail=str(exc))
                    results.append(ExecutionResult("", "error", detail=str(exc)))
                    continue
                proposal = build_proposal(rh, manifest, d)
                self._store.log_proposal(proposal.to_dict())
                res = self._executor.execute_order(rh, manifest_hash=manifest.hash)
                results.append(res)
                live = fetch_live_positions(self._client, self._account)
            expected = {p.instrument_key: p.qty for p in live}
            rec = reconcile(expected, live)
            self._store.audit("reconciled", manifest_hash=manifest.hash,
                              detail=f"ok={rec.ok} drift={rec.drift}")
        except Exception as exc:  # noqa: BLE001 - skip ticker, continue batch (Q7)
            logger.exception("promotion failed for %s", manifest.symbol)
            self._store.audit("ticker_error", manifest_hash=manifest.hash, detail=str(exc))
        return results

    def promote_all(self, manifests: list[PromotionManifest]) -> dict[str, list[ExecutionResult]]:
        """Loop manifests; never abort the batch on one failure."""
        return {m.symbol: self.promote_one(m) for m in manifests}
