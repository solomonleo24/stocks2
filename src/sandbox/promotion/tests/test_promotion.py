"""Promotion: translator, live source (fixture), executor dry-run/guard/poll, store."""

from __future__ import annotations

import json
from datetime import date as date_type

import pytest

from src.sandbox.core.types import Leg, Option, Order, Quote, Right, Stock
from src.sandbox.promotion.executor import Executor, GuardError
from src.sandbox.promotion.manifest import PromotionManifest, RiskLimits
from src.sandbox.promotion.proposal import build_proposal
from src.sandbox.promotion.rh_types import LivePosition, RHOrder
from src.sandbox.promotion.sources import LiveQuoteSource
from src.sandbox.promotion.store import PromotionStore
from src.sandbox.promotion.translator import TranslationError, translate
from src.sandbox.strategies.buy_hold import BuyHoldStrategy

D = date_type(2026, 12, 25)
CALL = Option("SPY", date_type(2027, 1, 15), 600.0, Right.CALL)
PUT = Option("SPY", date_type(2027, 1, 15), 580.0, Right.PUT)


class FakeClient:
    """Recorded-chain fixture client (no network)."""

    def __init__(self, approval_state="APPROVAL_STATE_APPROVED", approval_on=True):
        self.calls = []
        self.approval_state = approval_state
        self.approval_on = approval_on

    def get_accounts(self):
        return {"accounts": [{"account_number": "ACC1", "agentic_allowed": True, "option_level": "option_level_2"}]}

    def get_trade_approval_setting(self, account_number):
        return {"human_must_approve_trades": self.approval_on}

    def get_option_instruments(self, **kw):
        return {"instruments": [{"id": "uuid-call" if kw["type"] == "call" else "uuid-put",
                                 "strike_price": "600.0000" if kw["type"] == "call" else "580.0000",
                                 "expiration_date": "2027-01-15", "type": kw["type"]}]}

    def get_option_quotes(self, instrument_ids):
        return {"results": [{"quote": {"instrument_id": instrument_ids[0], "bid_price": "1.00",
                                       "ask_price": "1.10", "mark_price": "1.05",
                                       "implied_volatility": "0.2", "delta": "0.3", "theta": "-0.01"}}]}

    def get_equity_quotes(self, symbols):
        return {"results": [{"quote": {"symbol": symbols[0], "bid_price": "599.0",
                                       "ask_price": "601.0", "last_trade_price": "600.0"}}]}

    def get_option_positions(self, account_number, **kw):
        return {"positions": []}

    def get_equity_positions(self, account_number):
        return {"positions": []}

    def review_option_order(self, **kw):
        self.calls.append(("review_option", kw)); return {"data": {"ok": True}}

    def review_equity_order(self, **kw):
        self.calls.append(("review_equity", kw)); return {"data": {"ok": True}}

    def place_option_order(self, **kw):
        self.calls.append(("place_option", kw))
        return {"data": {"approval_id": "appr-1", "order": {}}}

    def place_equity_order(self, **kw):
        self.calls.append(("place_equity", kw))
        return {"data": {"order": {"id": "ord-1", "state": "queued"}}}

    def get_trade_approvals(self, **kw):
        return {"approvals": [{"approval_id": kw["approval_ids"][0], "state": self.approval_state,
                               "order": {"id": "ord-9"}}]}

    def get_option_orders(self, **kw): return {"orders": []}
    def get_equity_orders(self, **kw): return {"orders": []}


@pytest.fixture
def store(tmp_path):
    return PromotionStore(tmp_path / "promo.db")


@pytest.fixture
def manifest():
    return PromotionManifest(strategy_cls=BuyHoldStrategy, params={}, symbol="SPY",
                             validated_window=(date_type(2020, 1, 1), D))


def test_live_quote_source_resolves_uuid_and_quotes(manifest):
    src = LiveQuoteSource(FakeClient(), "SPY")
    assert src.resolve(CALL) == "uuid-call"
    q = src.quote(CALL, D)
    assert q.mid == 1.05 and q.delta == 0.3
    assert src.quote(Stock("SPY"), D).mid == 600.0


def test_translate_single_leg_open_buy(manifest):
    src = LiveQuoteSource(FakeClient(), "SPY")
    rh = translate(Order((Leg(CALL, 2),), "t1"), manifest, src, [], D)
    assert rh.legs[0].side == "buy" and rh.legs[0].position_effect == "open"
    assert rh.price == "1.1000" and rh.quantity == "2"  # ask edge
    assert rh.ref_id == f"sandbox-{manifest.hash}-t1-{D.isoformat()}"


def test_translate_close_from_live_position(manifest):
    src = LiveQuoteSource(FakeClient(), "SPY")
    held = [LivePosition(instrument_key="uuid-call", option_id="uuid-call", symbol="SPY", qty=2)]
    rh = translate(Order((Leg(CALL, -1),), "t2"), manifest, src, held, D)
    assert rh.legs[0].side == "sell" and rh.legs[0].position_effect == "close"
    with pytest.raises(TranslationError):  # closing more than held
        translate(Order((Leg(CALL, -3),), "t3"), manifest, src, held, D)


def test_translate_rejects_multileg_without_l3(manifest):
    src = LiveQuoteSource(FakeClient(), "SPY")
    with pytest.raises(TranslationError, match="option_level_3"):
        translate(Order((Leg(PUT, -1), Leg(Option("SPY", PUT.expiry, 570.0, Right.PUT), 1)), "pcs"),
                  manifest, src, [], D)


def test_translate_equity(manifest):
    src = LiveQuoteSource(FakeClient(), "SPY")
    rh = translate(Order((Leg(Stock("SPY"), 10),), "buy"), manifest, src, [], D)
    assert rh.is_equity and rh.side == "buy" and rh.price == "601.0000"


def test_proposal_shape(manifest):
    rh = RHOrder(legs=(), symbol="SPY", side="buy", quantity="5", price="601.0000", ref_id="r1", tag="t")
    d = build_proposal(rh, manifest, D).to_dict()
    assert d["structure"] == "equity" and d["manifest_hash"] == manifest.hash


def test_executor_dry_run_reviews_only(store, manifest):
    client = FakeClient()
    ex = Executor(client, store, execute=False, sleep=lambda s: None)
    rh = RHOrder(symbol="SPY", side="buy", quantity="1", price="601.0000", ref_id="r1", tag="t")
    res = ex.execute_order(rh, manifest_hash=manifest.hash)
    assert res.state == "reviewed"
    assert [c[0] for c in client.calls] == ["review_equity"]


def test_executor_guard_fail_closed_when_approval_off(store, manifest):
    client = FakeClient(approval_on=False)
    ex = Executor(client, store, execute=True, sleep=lambda s: None)
    with pytest.raises(GuardError):
        ex.preflight()
    rh = RHOrder(symbol="SPY", side="buy", quantity="1", price="601.0000", ref_id="r1", tag="t")
    assert ex.execute_order(rh).state == "error"
    assert not any(c[0].startswith("place") for c in client.calls)


def test_executor_place_poll_terminal_and_ledger_three_ids(store, manifest):
    client = FakeClient()
    ex = Executor(client, store, execute=True, sleep=lambda s: None)
    rh = RHOrder(legs=(), symbol="", side="", quantity="1", price="1.1000", ref_id="r1", tag="t")
    from src.sandbox.promotion.rh_types import RHLeg
    rh = RHOrder(legs=(RHLeg("uuid-call", "buy", "open"),), quantity="1", price="1.1000", ref_id="r1", tag="t")
    res = ex.execute_order(rh, manifest_hash=manifest.hash)
    assert res.state == "terminal" and res.approval_id == "appr-1" and res.order_id == "ord-9"
    row = store.ledger_row("r1")
    assert row["approval_id"] == "appr-1" and row["order_id"] == "ord-9" and row["ref_id"] == "r1"


def test_store_roundtrip(store, manifest):
    store.save_manifest(manifest.to_dict())
    store.log_proposal({"manifest_hash": manifest.hash, "tag": "t", "created": str(D), "x": 1})
    store.record_ledger("r1", manifest_hash=manifest.hash, tag="t", state="placed")
    assert store.ledger_row("r1")["state"] == "placed"
