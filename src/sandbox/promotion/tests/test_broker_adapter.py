"""McpBrokerClient: sync bridge over an async MCP client (fake, no network)."""

from __future__ import annotations

import asyncio

import pytest

from src.sandbox.promotion.broker_adapter import McpBrokerClient, _clean, _unwrap


class FakeAsyncClient:
    """Async context-manager fake recording call_tool invocations."""

    def __init__(self):
        self.calls = []
        self.entered = 0
        self.exited = 0

    async def __aenter__(self):
        self.entered += 1
        return self

    async def __aexit__(self, *exc):
        self.exited += 1

    async def call_tool(self, name, arguments):
        self.calls.append((name, arguments))
        if name == "get_accounts":
            return {"data": {"accounts": [{"account_number": "ACC1", "agentic_allowed": True}]}}
        if name == "place_option_order":
            return {"data": {"approval_id": "appr-1"}}
        return {"data": {"echo": arguments}}


@pytest.fixture
def client():
    fake = FakeAsyncClient()
    c = McpBrokerClient(client_factory=lambda: fake)
    c.start()
    yield c, fake
    c.close()


def test_start_opens_single_session_and_close_tears_down(client):
    c, fake = client
    assert fake.entered == 1
    c.close()
    assert fake.exited == 1


def test_call_unwraps_data_and_strips_none(client):
    c, fake = client
    assert c.get_accounts() == {"accounts": [{"account_number": "ACC1", "agentic_allowed": True}]}
    out = c.review_option_order(legs=[], price="1.10", account_number=None)
    assert out == {"echo": {"legs": [], "price": "1.10"}}
    assert fake.calls[-1] == ("review_option_order", {"legs": [], "price": "1.10"})


def test_place_option_order_passthrough(client):
    c, fake = client
    out = c.place_option_order(legs=[{"option_id": "uuid-1", "side": "buy",
                                      "position_effect": "open"}], quantity="1",
                               price="1.10", ref_id="r1")
    assert out == {"approval_id": "appr-1"}
    assert fake.calls[-1][0] == "place_option_order"
    assert fake.calls[-1][1]["ref_id"] == "r1"


def test_positions_and_approvals_forward_account(client):
    c, fake = client
    c.get_option_positions("ACC1", nonzero=True)
    assert fake.calls[-1] == ("get_option_positions", {"account_number": "ACC1", "nonzero": True})
    c.get_trade_approvals(approval_ids=["a1"])
    assert fake.calls[-1] == ("get_trade_approvals", {"approval_ids": ["a1"]})


def test_context_manager_lifecycle():
    fake = FakeAsyncClient()
    with McpBrokerClient(client_factory=lambda: fake) as c:
        assert c.get_equity_quotes(["SPY"]) == {"echo": {"symbols": ["SPY"]}}
    assert fake.entered == 1 and fake.exited == 1


def test_lazy_start_on_first_call():
    fake = FakeAsyncClient()
    c = McpBrokerClient(client_factory=lambda: fake)
    try:
        assert c.get_accounts()["accounts"][0]["account_number"] == "ACC1"
        assert fake.entered == 1
    finally:
        c.close()


def test_clean_and_unwrap_helpers():
    assert _clean({"a": 1, "b": None}) == {"a": 1}
    assert _unwrap({"data": {"x": 1}}) == {"x": 1}
    assert _unwrap({"x": 1}) == {"x": 1}
    assert _unwrap("nope") == {}
