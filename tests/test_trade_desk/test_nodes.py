"""Node and workflow integration tests — external I/O is stubbed.

Covers: intake as-of filtering, strategy snapshot emission (no
lookahead), quant with a stubbed base-rate provider, and a full
end-to-end graph run with a stubbed LLM and fundamentals.
"""

from datetime import date, timedelta

import pytest

from src.agents.trade_desk import nodes
from src.agents.trade_desk.state import (
    Candidate,
    FundamentalAssessment,
    TradeDeskState,
)
from src.agents.trade_desk.workflow import build_workflow
from src.signals.base import Action, BaseRateProvider, BaseRateStats


# ====================================================================
# Synthetic data helpers
# ====================================================================

def _rows(n: int = 1300, start_price: float = 100.0, dip_from: int | None = None,
          dip_to: float = 0.6, start: date = date(2020, 1, 1)) -> list[dict]:
    """Synthetic OHLCV rows: uptrend, optional late dip."""
    rows = []
    d = start
    price = start_price
    for i in range(n):
        price *= 1.0005
        if dip_from is not None and i >= n - dip_from:
            price *= dip_to ** (1.0 / dip_from)
        rows.append({
            "date": d.isoformat(),
            "open": price, "high": price * 1.01, "low": price * 0.99,
            "close": price, "volume": 1_000_000,
        })
        d += timedelta(days=1)
    return rows


@pytest.fixture
def stub_rows(monkeypatch):
    """Stub get_technical_or_fetch with a synthetic uptrend + dip."""
    synthetic = _rows(dip_from=60, dip_to=0.6)

    def fake_fetch(ticker, db_path=None):
        return list(synthetic)

    monkeypatch.setattr(nodes, "get_technical_or_fetch", fake_fetch)
    return synthetic


@pytest.fixture
def ok_provider():
    """Stub base-rate provider returning ok stats."""
    class OkProvider(BaseRateProvider):
        def query(self, features):
            return BaseRateStats(
                status="ok", n=150, p_target=0.6, horizon_days=180,
                median_mfe_pct=15.0, median_mae_pct=-10.0,
            )

    nodes.set_base_rate_provider(OkProvider())
    yield
    nodes.set_base_rate_provider(None)


# ====================================================================
# intake_node
# ====================================================================

class TestIntakeNode:
    def test_builds_windows(self, stub_rows):
        state: TradeDeskState = {"tickers": ["TEST"], "db_path": ":memory:"}
        out = nodes.intake_node(state)
        assert "TEST" in out["windows"]
        win = out["windows"]["TEST"]
        assert len(win.closes) == len(stub_rows)
        assert win.latest_close == pytest.approx(stub_rows[-1]["close"])

    def test_as_of_filters_rows(self, stub_rows):
        cutoff = stub_rows[-30]["date"]
        state: TradeDeskState = {
            "tickers": ["TEST"], "as_of": cutoff, "db_path": ":memory:",
        }
        out = nodes.intake_node(state)
        win = out["windows"]["TEST"]
        assert win.latest_date == cutoff
        assert all(d <= cutoff for d in win.dates)

    def test_fetch_failure_records_error(self, monkeypatch):
        def fake_fetch(ticker, db_path=None):
            return []

        monkeypatch.setattr(nodes, "get_technical_or_fetch", fake_fetch)
        state: TradeDeskState = {"tickers": ["NOPE"], "db_path": ":memory:"}
        out = nodes.intake_node(state)
        assert out["windows"] == {}
        assert any(t == "NOPE" for t, _ in out["errors"])


# ====================================================================
# strategy_node
# ====================================================================

class TestStrategyNode:
    def test_emits_snapshot(self, stub_rows):
        state: TradeDeskState = {
            "tickers": ["TEST"], "db_path": ":memory:", "sensors": ["log_regression_bands"],
        }
        windows = nodes.intake_node(state)["windows"]
        out = nodes.strategy_node({**state, "windows": windows})
        snaps = out["snapshots"]["TEST"]
        assert len(snaps) == 1
        assert snaps[0].sensor_id == "log_regression_bands"
        # A 40% dip below a 5y uptrend should trigger BUY (EMA reclaim on,
        # but the dip has run 60 bars — price is above the 10-bar EMA only
        # if it stabilized; assert snapshot exists and z is deeply negative).
        assert snaps[0].z_score < -1.5

    def test_no_lookahead_snapshot_date_is_as_of(self, stub_rows):
        cutoff = stub_rows[-30]["date"]
        state: TradeDeskState = {
            "tickers": ["TEST"], "as_of": cutoff, "db_path": ":memory:",
        }
        windows = nodes.intake_node(state)["windows"]
        out = nodes.strategy_node({**state, "windows": windows})
        snaps = out["snapshots"]["TEST"]
        assert snaps[0].as_of_date == cutoff
        assert snaps[0].price == pytest.approx(stub_rows[-30]["close"])

    def test_unknown_sensor_records_error(self, stub_rows):
        state: TradeDeskState = {
            "tickers": ["TEST"], "db_path": ":memory:", "sensors": ["bogus"],
        }
        windows = nodes.intake_node(state)["windows"]
        out = nodes.strategy_node({**state, "windows": windows})
        assert out["snapshots"]["TEST"] == []
        assert any("sensor" in msg for _, msg in out["errors"])


# ====================================================================
# quant_node
# ====================================================================

class TestQuantNode:
    def _state(self, stub_rows, ok_provider):
        state: TradeDeskState = {"tickers": ["TEST"], "db_path": ":memory:"}
        windows = nodes.intake_node(state)["windows"]
        snaps_out = nodes.strategy_node({**state, "windows": windows})
        return {
            **state,
            "windows": windows,
            "snapshots": snaps_out["snapshots"],
            "fundamentals": {
                "TEST": FundamentalAssessment(ticker="TEST", decline_cause="FLOW"),
            },
        }

    def test_quant_case_with_ok_base_rates(self, stub_rows, ok_provider):
        out = nodes.quant_node(self._state(stub_rows, ok_provider))
        qc = out["quant_cases"]["TEST"]
        assert qc.p_success == 0.6
        assert qc.ev is not None
        assert not qc.distress_blocked

    def test_quant_case_distress_blocked(self, stub_rows, ok_provider):
        state = self._state(stub_rows, ok_provider)
        state["fundamentals"]["TEST"] = FundamentalAssessment(
            ticker="TEST", decline_cause="DISTRESS"
        )
        out = nodes.quant_node(state)
        qc = out["quant_cases"]["TEST"]
        assert qc.distress_blocked
        assert qc.ev is None
        assert qc.size_hint_pct == 0.0


# ====================================================================
# Full workflow (stubbed LLM + fundamentals)
# ====================================================================

@pytest.fixture
def stub_everything(monkeypatch, stub_rows, ok_provider):
    """Stub all external calls so the full graph runs offline.

    Returns a dict of canned LLM responses keyed by prompt fragment.
    """
    # Fundamentals: no EDGAR, no yfinance, no finnhub.
    monkeypatch.setattr(
        "src.fundamentals.cache.get_cached_or_fresh", lambda t: None
    )

    class _NoEP:
        ttm_eps = None
        eps_5y_avg = None
        eps_5y_cagr = None
        peak_indicator = "UNKNOWN"

    monkeypatch.setattr(
        "src.fundamentals.valuation.EarningsPower.from_ticker",
        classmethod(lambda cls, ticker, price: _NoEP()),
    )
    monkeypatch.setattr(nodes, "get_company_news", lambda *a, **k: None)

    # LLM: classify FLOW, reason supportive, verdict BUY.
    calls = []

    def fake_llm(base_url, model_name, prompt, system_prompt=None,
                 max_retries=2, temperature=0.1, fallback=None):
        calls.append(prompt)
        if "Classify the cause" in prompt:
            return {"cause": "FLOW", "evidence": ["margins intact"]}
        if "Weigh this trade desk setup" in prompt:
            return {"narrative": "Deep dislocation with intact fundamentals.",
                    "flags": [], "entry_supported": True}
        if "trading verdict" in prompt:
            return {"action": "BUY", "conviction": 0.7, "target_price": 110.0,
                    "stop_loss": 70.0, "size_hint_pct": 5.0,
                    "rationale": "z deeply negative, FLOW cause, EV positive.",
                    "cited_inputs": ["z=-2.8", "EV=11.0"]}
        return None

    monkeypatch.setattr(nodes, "llm_json_with_retry", fake_llm)
    return calls


class TestFullWorkflow:
    def test_end_to_end_buy_path(self, stub_everything, tmp_path):
        db = str(tmp_path / "test.db")
        state: TradeDeskState = {
            "run_date": "2024-06-01",
            "as_of": None,
            "tickers": ["TEST"],
            "candidates": {"TEST": Candidate(ticker="TEST", source="cli")},
            "windows": {}, "snapshots": {}, "fundamentals": {},
            "quant_cases": {}, "reasoning": {}, "verdicts": {},
            "base_url_a": "http://stub-a/v1", "model_name_a": "stub",
            "base_url_b": "http://stub-b/v1", "model_name_b": "stub",
            "db_path": db, "sensors": ["log_regression_bands"],
            "replay": False, "errors": [],
        }
        result = build_workflow().invoke(state)

        verdict = result["verdicts"]["TEST"]
        assert verdict.action == "BUY"
        assert not verdict.parse_failed
        assert result["fundamentals"]["TEST"].decline_cause == "FLOW"
        assert result["quant_cases"]["TEST"].p_success == 0.6

        # Journal row written.
        import sqlite3

        with sqlite3.connect(db) as conn:
            rows = conn.execute(
                "SELECT ticker, action FROM trade_decisions"
            ).fetchall()
        assert rows == [("TEST", "BUY")]

    def test_end_to_end_distress_forces_hold(self, stub_everything, tmp_path, monkeypatch):
        # LLM says BUY but fundamentals say DISTRESS → deterministic HOLD.
        def fake_llm(base_url, model_name, prompt, system_prompt=None,
                     max_retries=2, temperature=0.1, fallback=None):
            if "Classify the cause" in prompt:
                return {"cause": "DISTRESS", "evidence": ["margins collapsing"]}
            if "Weigh this trade desk setup" in prompt:
                return {"narrative": "Structural decline.", "flags": ["veto"],
                        "entry_supported": False}
            if "trading verdict" in prompt:
                return {"action": "BUY", "conviction": 0.9,
                        "cited_inputs": ["a", "b"]}
            return None

        monkeypatch.setattr(nodes, "llm_json_with_retry", fake_llm)

        db = str(tmp_path / "test2.db")
        state: TradeDeskState = {
            "run_date": "2024-06-01", "as_of": None, "tickers": ["TEST"],
            "candidates": {}, "windows": {}, "snapshots": {},
            "fundamentals": {}, "quant_cases": {}, "reasoning": {},
            "verdicts": {},
            "base_url_a": "http://stub/v1", "model_name_a": "stub",
            "base_url_b": "http://stub/v1", "model_name_b": "stub",
            "db_path": db, "sensors": ["log_regression_bands"],
            "replay": False, "errors": [],
        }
        result = build_workflow().invoke(state)
        assert result["quant_cases"]["TEST"].distress_blocked
        assert result["verdicts"]["TEST"].action == "HOLD"