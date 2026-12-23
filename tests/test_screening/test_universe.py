"""Tests for universe fetching from the Nasdaq screener API.

Uses a stubbed HTTP layer and stubbed browser transport — no live network
calls in tests. The fixture matches the confirmed live payload shape
(tableonly=false, rows nested under ``data.table.rows``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator

import httpx
import pytest

from src.screening import universe as uni
from src.screening.models import UniverseEntry

FIXTURE = Path(__file__).parent / "fixtures" / "nasdaq_screener_page.json"


@pytest.fixture(autouse=True)
def _isolate_universe_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Redirect the universe cache to a temp file so tests never touch data/."""
    monkeypatch.setattr(uni, "_DEFAULT_CACHE_PATH", tmp_path / "universe_cache.json")


class FakeResponse:
    """Minimal stand-in for httpx.Response."""

    def __init__(self, payload: dict) -> None:
        self._payload = payload

    def raise_for_status(self) -> None:
        pass

    def json(self) -> dict:
        return self._payload


class FakeClient:
    """Stub httpx.Client that serves fixture pages and records params."""

    def __init__(self, pages: list[dict]) -> None:
        self._pages = pages
        self.calls: list[dict] = []

    def __enter__(self) -> "FakeClient":
        return self

    def __exit__(self, *args: object) -> None:
        pass

    def get(self, url: str, params: dict[str, Any]) -> FakeResponse:
        self.calls.append(params)
        page_index = len(self.calls) - 1
        return FakeResponse(self._pages[page_index])


class FailingClient:
    """Stub httpx.Client that always raises."""

    def __init__(self, *a: object, **k: object) -> None:
        pass

    def __enter__(self) -> "FailingClient":
        return self

    def __exit__(self, *args: object) -> None:
        pass

    def get(self, url: str, params: dict) -> FakeResponse:
        raise httpx.ReadTimeout("timed out")


def _load_payload() -> dict:
    return json.loads(FIXTURE.read_text())


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(uni.time, "sleep", lambda s: None)


# --- parsing ---------------------------------------------------------------


def test_parse_market_cap_suffixes() -> None:
    assert uni.parse_market_cap("3.09T") == pytest.approx(3.09e12)
    assert uni.parse_market_cap("345.6B") == pytest.approx(345.6e9)
    assert uni.parse_market_cap("12.3M") == pytest.approx(12.3e6)
    assert uni.parse_market_cap("500K") == pytest.approx(500e3)
    # Comma-grouped full numbers (confirmed live format).
    assert uni.parse_market_cap("4,777,164,188,860") == pytest.approx(4.77716418886e12)
    assert uni.parse_market_cap("$2,100,000,000") == pytest.approx(2.1e9)
    assert uni.parse_market_cap(1_500_000_000) == pytest.approx(1.5e9)
    assert uni.parse_market_cap("garbage") is None
    assert uni.parse_market_cap(None) is None
    assert uni.parse_market_cap("") is None


def test_parse_payload_table_shape() -> None:
    rows, total = uni.parse_payload(_load_payload())
    assert total == 3
    assert [r["symbol"] for r in rows] == ["MSFT", "NVDA", ""]


def test_parse_payload_alt_shape() -> None:
    payload = {"data": {"rows": [{"symbol": "X"}], "totalrecords": 1}}
    rows, total = uni.parse_payload(payload)
    assert rows == [{"symbol": "X"}]
    assert total == 1


# --- httpx transport -------------------------------------------------------


def test_iter_pages_httpx_parses_fixture(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeClient([_load_payload()])
    monkeypatch.setattr(uni.httpx, "Client", lambda *a, **k: fake)

    pages = list(uni._iter_pages_httpx({"sector": "technology"}, 30.0))
    assert len(pages) == 1
    assert [r["symbol"] for r in pages[0]] == ["MSFT", "NVDA", ""]
    # Params passed through to the API.
    assert fake.calls[0]["sector"] == "technology"
    assert fake.calls[0]["tableonly"] == "false"
    assert fake.calls[0]["limit"] == str(uni._PAGE_SIZE)


def test_iter_pages_httpx_retries_then_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(uni.time, "sleep", lambda s: sleeps.append(s))
    monkeypatch.setattr(uni.httpx, "Client", FailingClient)

    with pytest.raises(httpx.ReadTimeout):
        list(uni._iter_pages_httpx({}, 30.0))
    # 3 attempts → 2 backoff sleeps (plus none for page delay since first page fails).
    assert [s for s in sleeps if s > 0] == [2.0, 4.0]


def test_iter_pages_httpx_paginates(monkeypatch: pytest.MonkeyPatch) -> None:
    def page(symbols: list[str]) -> dict:
        return {
            "data": {
                "totalrecords": 3,
                "table": {
                    "rows": [
                        {"symbol": s, "name": s, "marketCap": "10,000,000,000"}
                        for s in symbols
                    ]
                },
            }
        }

    fake = FakeClient([page(["AAA", "BBB"]), page(["CCC"])])
    monkeypatch.setattr(uni.httpx, "Client", lambda *a, **k: fake)

    pages = list(uni._iter_pages_httpx({}, 30.0))
    assert [r["symbol"] for r in pages[0] + pages[1]] == ["AAA", "BBB", "CCC"]
    assert len(fake.calls) == 2
    assert fake.calls[1]["offset"] == "2"  # offset advances by rows returned


# --- browser transport (stubbed) -------------------------------------------


def _stub_browser(monkeypatch: pytest.MonkeyPatch, pages: list[dict]) -> list[dict]:
    """Replace _iter_pages_browser with a stub serving fixture pages."""
    calls: list[dict] = []

    def fake_iter(params: dict, timeout_ms: float) -> Iterator[list[dict]]:
        calls.append(params)
        for p in pages:
            rows, _ = uni.parse_payload(p)
            yield rows

    monkeypatch.setattr(uni, "_iter_pages_browser", fake_iter)
    return calls


# --- fetch_universe integration --------------------------------------------


def test_fetch_universe_auto_uses_httpx(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeClient([_load_payload()])
    monkeypatch.setattr(uni.httpx, "Client", lambda *a, **k: fake)

    entries = uni.fetch_universe(sector="technology", marketcap="mega")

    assert [e.ticker for e in entries] == ["MSFT", "NVDA"]  # broken row skipped
    msft = entries[0]
    assert isinstance(msft, UniverseEntry)
    assert msft.name == "Microsoft Corporation"
    assert msft.market_cap == pytest.approx(3.09e12)
    assert msft.last_price == pytest.approx(415.20)
    assert msft.sector == "technology"


def test_fetch_universe_auto_falls_back_to_browser(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(uni.httpx, "Client", FailingClient)
    calls = _stub_browser(monkeypatch, [_load_payload()])

    entries = uni.fetch_universe(sector="technology")

    assert [e.ticker for e in entries] == ["MSFT", "NVDA"]
    assert calls == [{"sector": "technology"}]


def test_fetch_universe_browser_only(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _stub_browser(monkeypatch, [_load_payload()])

    entries = uni.fetch_universe(marketcap="mega", use_browser=True)

    assert [e.ticker for e in entries] == ["MSFT", "NVDA"]
    assert calls == [{"marketcap": "mega"}]


def test_fetch_universe_volume_absent_not_filtered(monkeypatch: pytest.MonkeyPatch) -> None:
    # Live rows carry no volume field — min_volume must not drop everything.
    monkeypatch.setattr(uni.httpx, "Client", lambda *a, **k: FakeClient([_load_payload()]))

    entries = uni.fetch_universe(min_volume=1_000_000)
    assert [e.ticker for e in entries] == ["MSFT", "NVDA"]


def test_fetch_universe_empty_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        uni.httpx, "Client",
        lambda *a, **k: FakeClient([{"data": {"totalrecords": 0, "table": {"rows": []}}}]),
    )

    with pytest.raises(ValueError, match="no rows"):
        uni.fetch_universe(sector="nonexistent")


def test_fetch_universe_cache_hit_skips_network(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(uni.httpx, "Client", FailingClient)
    browser_calls = _stub_browser(monkeypatch, [_load_payload()])

    first = uni.fetch_universe(sector="technology", marketcap="mega")
    # Second call with the same params must not touch the network.
    second = uni.fetch_universe(sector="technology", marketcap="mega")

    assert [e.ticker for e in second] == [e.ticker for e in first]
    assert second[0].name == first[0].name
    assert second[0].market_cap == first[0].market_cap
    assert len(browser_calls) == 1  # only the first (cold) call hit the network


def test_fetch_universe_use_cache_false_bypasses(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(uni.httpx, "Client", lambda *a, **k: FakeClient([_load_payload()]))
    calls = {"n": 0}
    real_collect = uni._collect_entries

    def counting_collect(*a, **k):
        calls["n"] += 1
        return real_collect(*a, **k)

    monkeypatch.setattr(uni, "_collect_entries", counting_collect)
    uni.fetch_universe(marketcap="mega")
    uni.fetch_universe(marketcap="mega", use_cache=False)
    assert calls["n"] == 2  # cache bypassed — second call hit the network path

def test_is_common_equity_patterns() -> None:
    from src.screening.models import UniverseEntry
    from src.screening.universe import is_common_equity

    def entry(name: str) -> UniverseEntry:
        return UniverseEntry(ticker="X", name=name)

    # Dropped: non-common-equity security types.
    for name in (
        "Agility Robotics, Inc. Warrants",
        "Wearable Devices Ltd. Warrant",
        "i-80 Gold Corp. Warrants, each warrant exercisable for one Common Share",
        "Chimera Investment Corporation 9.000% Senior Notes due 2029",
        "Adamas Trust, Inc. 7.875% Series E Fixed-to-Floating Rate Cumulative Redeemable Preferred Stock",
        "UMB Financial Corporation Depositary Shares Each Representing a 1/400th Interest in a Share of 7.750% Perpetual Preferred Stock, Series B",
        "Some Co. Units",
        "Some Co. When-Issued",
        "Some Co. Rights",
        "XYZ Corp 6.50% Debentures",
    ):
        assert not is_common_equity(entry(name)), name

    # Kept: common stock and common-equity ADRs.
    for name in (
        "Adamas Trust, Inc. Common Stock",
        "RLX Technology Inc. American Depositary Shares, each representing the right to receive one (1) Class A ordinary share",
        "Jinko Holdings Limited American Depositary Shares (each representing 4 Ordinary Shares)",
        "DRDGOLD Limited American Depositary Shares",
        "",  # empty name (--tickers overrides) passes
    ):
        assert is_common_equity(entry(name)), name


def test_filter_common_equity_drops_and_keeps() -> None:
    from src.screening.models import UniverseEntry
    from src.screening.universe import filter_common_equity

    entries = [
        UniverseEntry(ticker="ADAM", name="Adamas Trust, Inc. Common Stock"),
        UniverseEntry(ticker="ADAMM", name="Adamas Trust Preferred Stock"),
        UniverseEntry(ticker="NAMSW", name="NewAmsterdam Pharma Company N.V. Warrant"),
        UniverseEntry(ticker="RLX", name="RLX Technology Inc. American Depositary Shares"),
    ]
    kept = filter_common_equity(entries)
    assert [e.ticker for e in kept] == ["ADAM", "RLX"]
