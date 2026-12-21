"""Tests for the portfolio agent: allocator, verdict guards, orchestrator."""

from datetime import date, timedelta

import pytest

from src.agents.portfolio import orchestrator as orch
from src.agents.portfolio.allocator import SizeEnvelope, allocate
from src.agents.portfolio.state import TickerAction, TickerAssessment
from src.backtest.paper_portfolio import DayBar, PaperPortfolio, Position
from src.screening.models import ScreenResult


# ====================================================================
# Fixtures / helpers
# ====================================================================

@pytest.fixture
def portfolio(tmp_path):
    return PaperPortfolio(db_path=str(tmp_path / "pp.db"), starting_cash=100_000.0)


def _screen(ticker, drop=15.0):
    return ScreenResult(
        ticker=ticker, passed=True,
        metrics={"drop_pct": drop, "last_close": 90.0, "recent_high": 105.0,
                 "avg_volume": 2_000_000, "days": 250},
        rank_key=drop, reason=f"dropped {drop}%",
    )


def _assessment(ticker, cause="FLOW"):
    return TickerAssessment(ticker=ticker, decline_cause=cause)


# ====================================================================
# Allocator
# ====================================================================

class TestAllocate:
    def test_envelopes_for_candidates(self, portfolio):
        env = allocate([_screen("AAPL")], {"AAPL": "FLOW"}, {}, portfolio,
                       equity=100_000.0)
        assert env["AAPL"].max_pct == pytest.approx(2.0)
        assert not env["AAPL"].blocked

    def test_risk_off_blocks_entries(self, portfolio):
        portfolio.risk_off_until = 10
        portfolio.day_index = 1
        env = allocate([_screen("AAPL")], {"AAPL": "FLOW"}, {}, portfolio,
                       equity=100_000.0)
        assert env == {}

    def test_risk_off_gives_positions_envelopes(self, portfolio):
        portfolio.risk_off_until = 10
        portfolio.day_index = 1
        portfolio.positions["MSFT"] = Position("MSFT", 10, 100.0, "d")
        env = allocate([], {}, portfolio.positions, portfolio, equity=100_000.0)
        assert env["MSFT"].is_position
        assert env["MSFT"].blocked

    def test_distress_blocked(self, portfolio):
        env = allocate([_screen("BAD")], {"BAD": "DISTRESS"}, {}, portfolio,
                       equity=100_000.0)
        assert env["BAD"].blocked
        assert "DISTRESS" in env["BAD"].block_reason

    def test_free_slots_limit(self, portfolio):
        portfolio.max_positions = 1
        env = allocate([_screen("A"), _screen("B")], {"A": "FLOW", "B": "FLOW"},
                       {}, portfolio, equity=100_000.0)
        assert list(env) == ["A"]

    def test_existing_positions_skipped(self, portfolio):
        portfolio.positions["AAPL"] = Position("AAPL", 5, 100.0, "d")
        env = allocate([_screen("AAPL")], {"AAPL": "FLOW"}, portfolio.positions,
                       portfolio, equity=100_000.0)
        assert env["AAPL"].is_position

    def test_cash_cap_shrinks_envelope(self, tmp_path):
        p = PaperPortfolio(db_path=str(tmp_path / "pp.db"), starting_cash=1_500.0)
        env = allocate([_screen("AAPL")], {"AAPL": "FLOW"}, {}, p, equity=1_500.0)
        # $1,500 / $1,500 equity = 100% → clamped by 2% cap.
        assert env["AAPL"].max_pct == pytest.approx(2.0)

        p2 = PaperPortfolio(db_path=str(tmp_path / "pp2.db"), starting_cash=500.0)
        env2 = allocate([_screen("AAPL")], {"AAPL": "FLOW"}, {}, p2, equity=500.0)
        # $500 / $500 → 100% → 2% cap. Need cash < 2% of equity to bite:
        p3 = PaperPortfolio(db_path=str(tmp_path / "pp3.db"), starting_cash=100_000.0)
        p3.cash = 1_000.0  # 1% of 100k equity
        env3 = allocate([_screen("AAPL")], {"AAPL": "FLOW"}, {}, p3, equity=100_000.0)
        assert env3["AAPL"].max_pct == pytest.approx(1.0)


# ====================================================================
# Verdict guards
# ====================================================================

class TestApplyGuards:
    def _envelopes(self):
        return {
            "AAPL": SizeEnvelope("AAPL", 2.0, 100_000.0),
            "BAD": SizeEnvelope("BAD", 0.0, 0.0, blocked=True,
                                block_reason="DISTRESS"),
            "HELD": SizeEnvelope("HELD", 2.0, 50_000.0, is_position=True),
        }

    def _assessments(self):
        return {
            "AAPL": _assessment("AAPL", "FLOW"),
            "BAD": _assessment("BAD", "DISTRESS"),
            "HELD": _assessment("HELD", "FLOW"),
        }

    def test_none_response_all_hold(self):
        verdict = orch.apply_guards(None, self._envelopes(), self._assessments(), {})
        assert verdict.parse_failed
        assert all(a.action == "HOLD" for a in verdict.actions.values())
        assert all(a.blocked for a in verdict.actions.values())

    def test_size_clamped_to_envelope(self):
        response = {"actions": [
            {"ticker": "AAPL", "action": "BUY", "size_pct": 50.0, "conviction": 0.9},
        ]}
        verdict = orch.apply_guards(response, self._envelopes(),
                                    self._assessments(), {})
        assert verdict.actions["AAPL"].size_pct == pytest.approx(2.0)
        assert verdict.actions["AAPL"].blocked  # clamping flags the override

    def test_distress_buy_forced_hold(self):
        response = {"actions": [
            {"ticker": "BAD", "action": "BUY", "size_pct": 2.0},
        ]}
        verdict = orch.apply_guards(response, self._envelopes(),
                                    self._assessments(), {})
        assert verdict.actions["BAD"].action == "HOLD"
        assert verdict.actions["BAD"].size_pct == 0.0

    def test_buy_on_held_ticker_normalized_to_add(self):
        """Pyramiding: BUY on a held ticker becomes ADD (flagged blocked
        so the journal records the normalization)."""
        positions = {"HELD": Position("HELD", 10, 100.0, "d")}
        response = {"actions": [
            {"ticker": "HELD", "action": "BUY", "size_pct": 2.0},
        ]}
        verdict = orch.apply_guards(response, self._envelopes(),
                                    self._assessments(), positions,
                                    equity=100_000.0)
        assert verdict.actions["HELD"].action == "ADD"
        assert verdict.actions["HELD"].blocked

    def test_add_clamped_to_headroom(self):
        """ADD size is capped at the headroom under the per-position max."""
        # 1% of $100k equity deployed ($1k cost) → headroom = 2% − 1% = 1%.
        positions = {"HELD": Position("HELD", 10, 100.0, "d")}
        response = {"actions": [
            {"ticker": "HELD", "action": "ADD", "size_pct": 2.0},
        ]}
        verdict = orch.apply_guards(response, self._envelopes(),
                                    self._assessments(), positions,
                                    equity=100_000.0)
        assert verdict.actions["HELD"].action == "ADD"
        assert verdict.actions["HELD"].size_pct == pytest.approx(1.0)
        assert verdict.actions["HELD"].blocked

    def test_add_at_cap_forced_zero(self):
        """ADD with zero headroom is sized to 0 (fill layer would reject)."""
        # 2% deployed = at cap → headroom 0.
        positions = {"HELD": Position("HELD", 20, 100.0, "d")}
        response = {"actions": [
            {"ticker": "HELD", "action": "ADD", "size_pct": 1.0},
        ]}
        verdict = orch.apply_guards(response, self._envelopes(),
                                    self._assessments(), positions,
                                    equity=100_000.0)
        assert verdict.actions["HELD"].size_pct == pytest.approx(0.0)

    def test_add_without_position_forced_hold(self):
        response = {"actions": [
            {"ticker": "AAPL", "action": "ADD", "size_pct": 1.0},
        ]}
        verdict = orch.apply_guards(response, self._envelopes(),
                                    self._assessments(), {})
        assert verdict.actions["AAPL"].action == "HOLD"

    def test_exit_without_position_forced_hold(self):
        response = {"actions": [
            {"ticker": "AAPL", "action": "EXIT", "size_pct": 0.0},
        ]}
        verdict = orch.apply_guards(response, self._envelopes(),
                                    self._assessments(), {})
        assert verdict.actions["AAPL"].action == "HOLD"

    def test_invalid_action_forced_hold(self):
        response = {"actions": [
            {"ticker": "AAPL", "action": "YOLO", "size_pct": 2.0},
        ]}
        verdict = orch.apply_guards(response, self._envelopes(),
                                    self._assessments(), {})
        assert verdict.actions["AAPL"].action == "HOLD"
        assert verdict.actions["AAPL"].blocked

    def test_omitted_ticker_defaults_hold(self):
        response = {"actions": []}
        verdict = orch.apply_guards(response, self._envelopes(),
                                    self._assessments(), {})
        assert set(verdict.actions) == {"AAPL", "BAD", "HELD"}
        assert all(a.action == "HOLD" for a in verdict.actions.values())

    def test_conviction_clamped(self):
        response = {"actions": [
            {"ticker": "AAPL", "action": "BUY", "size_pct": 1.0, "conviction": 5.0},
        ]}
        verdict = orch.apply_guards(response, self._envelopes(),
                                    self._assessments(), {})
        assert verdict.actions["AAPL"].conviction == pytest.approx(1.0)


class TestVerdictToOrders:
    def test_buy_add_exit_mapping(self):
        envelopes = {
            "NEW": SizeEnvelope("NEW", 2.0, 100_000.0),
            "HELD": SizeEnvelope("HELD", 2.0, 50_000.0, is_position=True),
            "BLOCKED": SizeEnvelope("BLOCKED", 0.0, 0.0, blocked=True),
        }
        from src.agents.portfolio.state import PortfolioVerdict

        verdict = PortfolioVerdict(actions={
            "NEW": TickerAction("NEW", "BUY", size_pct=1.5),
            "HELD": TickerAction("HELD", "ADD", size_pct=0.5),
            "BLOCKED": TickerAction("BLOCKED", "BUY", size_pct=1.0, blocked=True),
        })
        orders = orch.verdict_to_orders(verdict, envelopes, "2026-01-05")
        sides = {(o.ticker, o.side) for o in orders}
        assert ("NEW", "BUY") in sides
        assert ("HELD", "ADD") in sides  # pyramiding maps to ADD side
        assert ("BLOCKED", "BUY") not in sides

    def test_exit_maps_to_sell(self):
        from src.agents.portfolio.state import PortfolioVerdict

        envelopes = {"HELD": SizeEnvelope("HELD", 2.0, 0.0, is_position=True)}
        verdict = PortfolioVerdict(actions={
            "HELD": TickerAction("HELD", "EXIT", rationale="thesis broken"),
        })
        orders = orch.verdict_to_orders(verdict, envelopes, "2026-01-05")
        assert [(o.ticker, o.side) for o in orders] == [("HELD", "SELL")]


# ====================================================================
# Orchestrator integration (stubbed LLM, synthetic OHLCV, temp DB)
# ====================================================================

def _synth_rows(n=140, start_price=100.0, dip_from=None, dip_to=0.6,
                start=date(2025, 6, 2)):
    """Synthetic daily OHLCV rows (weekday-ish calendar)."""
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
            "close": price, "volume": 2_000_000,
            "metadata": {"sector": "Tech"},
        })
        d += timedelta(days=1)
    return rows


@pytest.fixture
def synth_db(tmp_path):
    """SQLite DB with technical_data + fundamentals for two synthetic tickers."""
    import sqlite3

    path = str(tmp_path / "synth.db")
    conn = sqlite3.connect(path)
    conn.executescript("""
        CREATE TABLE technical_data (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ticker TEXT NOT NULL, date DATE NOT NULL,
            open REAL, high REAL, low REAL, close REAL, volume INTEGER,
            metadata_json TEXT, UNIQUE(ticker, date)
        );
        CREATE TABLE fundamentals (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ticker TEXT NOT NULL, company_name TEXT, cik TEXT,
            fiscal_year_end TEXT, filing_date TEXT, period_end_date TEXT,
            revenue REAL, net_income REAL, operating_income REAL,
            free_cash_flow REAL, total_debt REAL, cash_and_equivalents REAL,
            total_assets REAL, stockholders_equity REAL, eps_diluted REAL,
            gross_margin REAL, operating_margin REAL, net_margin REAL,
            roa REAL, roe REAL, roic REAL, current_ratio REAL, quick_ratio REAL,
            debt_to_equity REAL, debt_to_assets REAL, asset_turnover REAL,
            fcf_margin REAL, fcf_conversion REAL, capex_pct_revenue REAL,
            UNIQUE(ticker, fiscal_year_end)
        );
    """)
    rows_a = _synth_rows(dip_from=40)
    rows_b = _synth_rows(start_price=50.0)
    conn.executemany(
        "INSERT INTO technical_data (ticker, date, open, high, low, close,"
        " volume, metadata_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        [("DIP", r["date"], r["open"], r["high"], r["low"], r["close"],
          r["volume"], '{"sector": "Tech"}') for r in rows_a]
        + [("UP", r["date"], r["open"], r["high"], r["low"], r["close"],
            r["volume"], '{"sector": "Health"}') for r in rows_b],
    )
    # A PIT-eligible fundamentals row for DIP.
    conn.execute(
        "INSERT INTO fundamentals (ticker, fiscal_year_end, filing_date,"
        " period_end_date, net_margin, debt_to_equity, fcf_margin)"
        " VALUES ('DIP', '2024', '2025-02-01', '2024-12-31', 0.2, 0.5, 0.15)"
    )
    conn.commit()
    conn.close()
    return path, rows_a, rows_b


class TestOrchestrator:
    def _orchestrator(self, portfolio, db_path, monkeypatch):
        """Build an orchestrator with LLM calls stubbed out."""
        o = orch.PortfolioOrchestrator(
            portfolio=portfolio,
            db_path=db_path,
            base_url_a="http://stub", model_name_a="stub",
            base_url_b="http://stub", model_name_b="stub",
            lazy_backfill=False,
        )
        # Stub the Server-B decline-cause call → FLOW.
        monkeypatch.setattr(orch, "llm_json_with_retry",
                            lambda *a, **k: {"cause": "FLOW", "evidence": []})
        return o

    def test_quiet_day_skips(self, synth_db, tmp_path, monkeypatch):
        db_path, rows_a, rows_b = synth_db
        portfolio = PaperPortfolio(db_path=str(tmp_path / "pp.db"))
        o = self._orchestrator(portfolio, db_path, monkeypatch)

        as_of = rows_a[-10]["date"]
        rows = {"DIP": [r for r in rows_a if r["date"] <= as_of],
                "UP": [r for r in rows_b if r["date"] <= as_of]}
        result = o.run_day(as_of, rows, candidates=[])
        assert result.ran is False
        assert result.verdict is None

    def test_trigger_day_runs_and_journals(self, synth_db, tmp_path, monkeypatch):
        db_path, rows_a, rows_b = synth_db
        portfolio = PaperPortfolio(db_path=str(tmp_path / "pp.db"))
        o = self._orchestrator(portfolio, db_path, monkeypatch)

        # Stub the verdict LLM: BUY DIP at 1%.
        def fake_llm(base_url, model, prompt, **kwargs):
            if "portfolio manager" in (kwargs.get("system_prompt") or ""):
                return {"actions": [
                    {"ticker": "DIP", "action": "BUY", "size_pct": 1.0,
                     "conviction": 0.7, "rationale": "z=-2.6, drop 30%",
                     "cited_inputs": ["z=-2.6", "drop 30%"]},
                ], "portfolio_note": "buy the dip"}
            return {"cause": "FLOW"}

        monkeypatch.setattr(orch, "llm_json_with_retry", fake_llm)

        as_of = rows_a[-10]["date"]
        next_day = rows_a[-9]["date"]
        rows = {"DIP": [r for r in rows_a if r["date"] <= as_of],
                "UP": [r for r in rows_b if r["date"] <= as_of]}
        next_rows = {"DIP": [rows_a[-9]], "UP": [rows_b[-9]]}

        candidates = [_screen("DIP", drop=30.0)]
        result = o.run_day(as_of, rows, candidates, next_day_rows=next_rows)

        assert result.ran is True
        assert result.verdict is not None
        assert result.verdict.actions["DIP"].action == "BUY"
        assert result.fills and result.fills[0].ticker == "DIP"
        assert "DIP" in portfolio.positions
        assert result.report_path is not None

        # Journal row written.
        import sqlite3 as s3
        with s3.connect(db_path) as conn:
            row = conn.execute(
                "SELECT date, ran FROM portfolio_backtest_journal"
            ).fetchone()
        assert row[0] == as_of and row[1] == 1

    def test_risk_off_liquidates_and_blocks(self, synth_db, tmp_path, monkeypatch):
        db_path, rows_a, rows_b = synth_db
        portfolio = PaperPortfolio(db_path=str(tmp_path / "pp.db"))
        # Seed a big losing position to trip the trailing stop.
        portfolio.positions["DIP"] = Position("DIP", 900, 110.0, "2025-06-10")
        portfolio.cash = 5_000.0
        portfolio.peak_equity = 104_000.0
        o = self._orchestrator(portfolio, db_path, monkeypatch)

        monkeypatch.setattr(orch, "llm_json_with_retry",
                            lambda *a, **k: {"cause": "FLOW"})

        as_of = rows_a[-10]["date"]
        next_day_rows = {"DIP": [rows_a[-9]], "UP": [rows_b[-9]]}
        rows = {"DIP": [r for r in rows_a if r["date"] <= as_of],
                "UP": [r for r in rows_b if r["date"] <= as_of]}

        result = o.run_day(as_of, rows, candidates=[_screen("DIP", 30.0)],
                           next_day_rows=next_day_rows)
        assert result.risk_off_triggered is True
        # Liquidation filled; book flat.
        assert portfolio.positions == {}
        assert portfolio.is_risk_off()

    def test_no_llm_all_hold(self, synth_db, tmp_path, monkeypatch):
        db_path, rows_a, rows_b = synth_db
        portfolio = PaperPortfolio(db_path=str(tmp_path / "pp.db"))
        o = orch.PortfolioOrchestrator(
            portfolio=portfolio, db_path=db_path,
            base_url_a="", model_name_a="",
            base_url_b="", model_name_b="",
            lazy_backfill=False,
        )
        as_of = rows_a[-10]["date"]
        rows = {"DIP": [r for r in rows_a if r["date"] <= as_of],
                "UP": [r for r in rows_b if r["date"] <= as_of]}
        result = o.run_day(as_of, rows, candidates=[_screen("DIP")])
        assert result.ran is True
        assert result.verdict.parse_failed
        assert all(a.action == "HOLD" for a in result.verdict.actions.values())


# ====================================================================
# Prompt formatting smoke
# ====================================================================

class TestFormatters:
    def test_candidates_block_includes_numbers(self):
        a = TickerAssessment(ticker="DIP", screen=_screen("DIP", 25.0),
                             decline_cause="FLOW",
                             pit_metrics={"filing_date": "2025-02-01",
                                          "fiscal_year_end": "2024",
                                          "net_margin": 0.2,
                                          "debt_to_equity": 0.5,
                                          "fcf_margin": 0.15})
        block = orch.format_candidates_block({"DIP": a})
        assert "DIP" in block
        assert "25.0%" in block
        assert "0.2" in block

    def test_caps_block_lists_envelopes(self):
        envs = {"A": SizeEnvelope("A", 2.0, 1000.0),
                "B": SizeEnvelope("B", 0.0, 0.0, blocked=True, block_reason="DISTRESS")}
        block = orch.format_caps_block(envs)
        assert "A: max size_pct=2.00" in block
        assert "BLOCKED" in block

class TestPyramidingEndToEnd:
    """ADD flows through the orchestrator: verdict ADD → ADD order → fill."""

    def test_add_order_fills_on_held_position(self, synth_db, tmp_path, monkeypatch):
        db_path, rows_a, rows_b = synth_db
        portfolio = PaperPortfolio(db_path=str(tmp_path / "pp.db"))
        o = orch.PortfolioOrchestrator(
            portfolio=portfolio, db_path=db_path,
            base_url_a="http://stub", model_name_a="stub",
            base_url_b="http://stub", model_name_b="stub",
            lazy_backfill=False,
        )
        monkeypatch.setattr(orch, "llm_json_with_retry",
                            lambda *a, **k: {"cause": "FLOW"})

        # Seed an existing DIP position (entry from earlier in the series).
        entry_price = float(rows_a[-30]["close"])
        shares = int(1_500 / entry_price)  # ~1.5% of equity
        from src.backtest.paper_portfolio import Position
        portfolio.positions["DIP"] = Position(
            "DIP", shares, entry_price, rows_a[-30]["date"],
        )
        portfolio.cash = 100_000.0 - shares * entry_price

        def fake_llm(base_url, model, prompt, **kwargs):
            if "portfolio manager" in (kwargs.get("system_prompt") or ""):
                return {"actions": [
                    {"ticker": "DIP", "action": "ADD", "size_pct": 0.5,
                     "conviction": 0.6, "rationale": "adding",
                     "cited_inputs": ["x"]},
                ], "portfolio_note": "pyramid"}
            return {"cause": "FLOW"}

        monkeypatch.setattr(orch, "llm_json_with_retry", fake_llm)

        as_of = rows_a[-10]["date"]
        rows = {"DIP": [r for r in rows_a if r["date"] <= as_of],
                "UP": [r for r in rows_b if r["date"] <= as_of]}
        next_rows = {"DIP": [rows_a[-9]], "UP": [rows_b[-9]]}

        result = o.run_day(as_of, rows, candidates=[], next_day_rows=next_rows)

        assert result.ran is True
        assert result.verdict.actions["DIP"].action == "ADD"
        add_fills = [f for f in result.fills if f.side == "ADD" and f.ticker == "DIP"]
        assert add_fills, f"expected an ADD fill, got {result.fills}"
        pos = portfolio.positions["DIP"]
        assert pos.shares > shares  # position grew
