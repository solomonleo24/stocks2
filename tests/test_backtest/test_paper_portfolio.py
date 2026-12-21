"""Tests for the PaperPortfolio simulator (fills, marks, stop, caps)."""

import sqlite3

import pytest

from src.backtest.paper_portfolio import (
    DayBar,
    Order,
    PaperPortfolio,
    Position,
)


@pytest.fixture
def portfolio(tmp_path):
    return PaperPortfolio(db_path=str(tmp_path / "pp.db"), starting_cash=100_000.0)


def _bar(ticker, date, open_=100.0, close=101.0):
    return DayBar(ticker=ticker, date=date, open=open_, close=close)


class TestBuyFills:
    def test_fills_at_next_open_with_slippage(self, portfolio):
        portfolio.submit([Order("AAPL", "BUY", size_pct=2.0, issued_on="2026-01-05")])
        fills = portfolio.execute_next_open({"AAPL": _bar("AAPL", "2026-01-06", 100.0)})

        assert len(fills) == 1
        f = fills[0]
        # 2% of 100k equity = $2,000 budget; fill price 100 × 1.0005.
        assert f.price == pytest.approx(100.0 * 1.0005)
        assert f.shares == 19  # floor(2000 / 100.05)
        assert f.date == "2026-01-06"
        assert portfolio.positions["AAPL"].shares == 19
        assert portfolio.cash == pytest.approx(100_000.0 - 19 * 100.05)

    def test_pending_orders_do_not_fill_same_day(self, portfolio):
        portfolio.submit([Order("AAPL", "BUY", size_pct=2.0)])
        # execute is what fills; submitting alone changes nothing.
        assert portfolio.positions == {}

    def test_missing_bar_rejects(self, portfolio):
        portfolio.submit([Order("AAPL", "BUY", size_pct=2.0)])
        fills = portfolio.execute_next_open({})
        assert fills == []
        assert portfolio.positions == {}
        with sqlite3.connect(portfolio.db_path) as conn:
            row = conn.execute(
                "SELECT status FROM portfolio_orders ORDER BY id DESC LIMIT 1"
            ).fetchone()
        assert "rejected" in row[0]

    def test_cash_cap_rejects(self, tmp_path):
        p = PaperPortfolio(db_path=str(tmp_path / "pp.db"), starting_cash=100.0)
        p.submit([Order("AAPL", "BUY", size_pct=2.0)])
        assert p.execute_next_open({"AAPL": _bar("AAPL", "2026-01-06")}) == []

    def test_duplicate_buy_rejected(self, portfolio):
        portfolio.submit([Order("AAPL", "BUY", size_pct=2.0)])
        portfolio.execute_next_open({"AAPL": _bar("AAPL", "2026-01-06")})
        portfolio.submit([Order("AAPL", "BUY", size_pct=2.0)])
        assert portfolio.execute_next_open({"AAPL": _bar("AAPL", "2026-01-07")}) == []


class TestSellFills:
    def test_sell_closes_position_with_slippage(self, portfolio):
        portfolio.positions["AAPL"] = Position(
            "AAPL", 10, 100.0, "2026-01-05",
        )
        portfolio.submit([Order("AAPL", "SELL", issued_on="2026-01-05")])
        fills = portfolio.execute_next_open({"AAPL": _bar("AAPL", "2026-01-06", 110.0)})

        assert len(fills) == 1
        assert fills[0].price == pytest.approx(110.0 * 0.9995)
        assert portfolio.cash == pytest.approx(100_000.0 + 10 * 110.0 * 0.9995)
        assert "AAPL" not in portfolio.positions

    def test_sell_missing_position_rejected(self, portfolio):
        portfolio.submit([Order("MSFT", "SELL")])
        assert portfolio.execute_next_open({"MSFT": _bar("MSFT", "2026-01-06")}) == []


class TestTrailingStop:
    def _set_up(self, portfolio):
        # Peak 120k (built up earlier); position now worth 10k + 90k cash
        # = 100k equity, which breaches the 108k trailing threshold.
        portfolio.positions["AAPL"] = Position("AAPL", 100, 100.0, "2026-01-02")
        portfolio.cash = 90_000.0
        portfolio.peak_equity = 120_000.0
        return {"AAPL": _bar("AAPL", "2026-01-05", 100.0, 100.0)}

    def test_stop_queues_liquidation_and_cooldown(self, portfolio):
        bars = self._set_up(portfolio)
        portfolio.mark_to_market(bars)
        assert portfolio.check_trailing_stop() is True
        assert portfolio.is_risk_off() is True
        assert [o.ticker for o in portfolio.pending_orders] == ["AAPL"]
        assert all(o.side == "SELL" for o in portfolio.pending_orders)

    def test_no_trigger_within_tolerance(self, portfolio):
        portfolio.positions["AAPL"] = Position("AAPL", 100, 950.0, "2026-01-02")
        portfolio.peak_equity = 100_000.0
        portfolio.mark_to_market({"AAPL": _bar("AAPL", "2026-01-05", 950.0, 950.0)})
        assert portfolio.check_trailing_stop() is False

    def test_no_trigger_when_flat(self, portfolio):
        portfolio.peak_equity = 100_000.0
        assert portfolio.check_trailing_stop() is False

    def test_entries_blocked_during_cooldown(self, portfolio):
        bars = self._set_up(portfolio)
        portfolio.mark_to_market(bars)
        portfolio.check_trailing_stop()
        # Liquidate at next open.
        fills = portfolio.execute_next_open(
            {"AAPL": _bar("AAPL", "2026-01-06", 790.0)}
        )
        assert fills
        assert portfolio.positions == {}
        allowed, reason = portfolio.can_enter("MSFT", 2.0)
        assert not allowed
        assert "risk-off" in reason

    def test_cooldown_expires(self, portfolio):
        portfolio.risk_off_until = 5
        portfolio.day_index = 5
        assert portfolio.is_risk_off() is False

    def test_day_index_advances_on_execute(self, portfolio):
        assert portfolio.day_index == 0
        portfolio.execute_next_open({})
        assert portfolio.day_index == 1


class TestCaps:
    def test_size_clamped_to_max_pct(self, portfolio):
        portfolio.submit([Order("AAPL", "BUY", size_pct=50.0)])
        fills = portfolio.execute_next_open({"AAPL": _bar("AAPL", "2026-01-06", 100.0)})
        # Clamped to 2% → $2,000 budget, not $50,000.
        assert fills[0].shares == 19

    def test_position_cap_enforced(self, portfolio):
        portfolio.max_positions = 2
        for i in range(2):
            portfolio.positions[f"T{i}"] = Position(f"T{i}", 1, 100.0, "2026-01-02")
        portfolio.submit([Order("NEW", "BUY", size_pct=2.0)])
        assert portfolio.execute_next_open({"NEW": _bar("NEW", "2026-01-06")}) == []

    def test_can_enter_checks(self, portfolio):
        assert portfolio.can_enter("AAPL", 2.0) == (True, "ok")
        assert not portfolio.can_enter("AAPL", 2.5)[0]  # > 2% cap
        portfolio.positions["AAPL"] = Position("AAPL", 1, 100.0, "d")
        assert not portfolio.can_enter("AAPL", 2.0)[0]  # already held


class TestMarkToMarketAndEquity:
    def test_equity_uses_last_closes(self, portfolio):
        portfolio.positions["AAPL"] = Position("AAPL", 10, 100.0, "d")
        portfolio.mark_to_market({"AAPL": _bar("AAPL", "2026-01-05", 100.0, 105.0)})
        assert portfolio.equity() == pytest.approx(100_000.0 + 10 * 105.0)

    def test_peak_tracks_high_water(self, portfolio):
        portfolio.positions["AAPL"] = Position("AAPL", 10, 100.0, "d")
        portfolio.mark_to_market({"AAPL": _bar("AAPL", "2026-01-05", 100.0, 200.0)})
        assert portfolio.peak_equity == pytest.approx(100_000.0 + 10 * 200.0)
        portfolio.mark_to_market({"AAPL": _bar("AAPL", "2026-01-06", 200.0, 150.0)})
        # Peak does not fall.
        assert portfolio.peak_equity > portfolio.equity()

    def test_equity_row_recorded(self, portfolio):
        portfolio.last_date = "2026-01-05"
        portfolio.mark_to_market({})
        with sqlite3.connect(portfolio.db_path) as conn:
            row = conn.execute(
                "SELECT date, equity FROM portfolio_equity"
            ).fetchone()
        assert row[0] == "2026-01-05"
        assert row[1] == pytest.approx(100_000.0)


class TestPersistence:
    def test_save_load_roundtrip(self, tmp_path):
        db = str(tmp_path / "pp.db")
        p = PaperPortfolio(db_path=db)
        p.positions["AAPL"] = Position("AAPL", 19, 100.05, "2026-01-06", sector="Tech")
        p.cash = 98_099.05
        p.peak_equity = 100_500.0
        p.risk_off_until = 42
        p.day_index = 10
        p.last_date = "2026-01-06"
        p.save()

        p2 = PaperPortfolio.load(db_path=db)
        assert p2.cash == pytest.approx(98_099.05)
        assert p2.positions["AAPL"].shares == 19
        assert p2.positions["AAPL"].sector == "Tech"
        assert p2.peak_equity == pytest.approx(100_500.0)
        assert p2.risk_off_until == 42
        assert p2.day_index == 10
        assert p2.last_date == "2026-01-06"

    def test_load_fresh_when_no_state(self, tmp_path):
        p = PaperPortfolio.load(db_path=str(tmp_path / "fresh.db"))
        assert p.cash == 100_000.0
        assert p.positions == {}

    def test_orders_journaled(self, tmp_path):
        db = str(tmp_path / "pp.db")
        p = PaperPortfolio(db_path=db)
        p.submit([Order("AAPL", "BUY", size_pct=2.0, issued_on="2026-01-05",
                        rationale="test")])
        p.execute_next_open({"AAPL": _bar("AAPL", "2026-01-06", 100.0)})
        with sqlite3.connect(db) as conn:
            rows = conn.execute(
                "SELECT ticker, side, status, shares FROM portfolio_orders"
            ).fetchall()
        assert rows and rows[0][0] == "AAPL" and "filled" in rows[0][2]

class TestAddFills:
    """Pyramiding: ADD layers onto an existing position under the cap."""

    def test_add_layers_and_averages_entry(self, portfolio):
        # Position sized at ~1.0% deployed so headroom under the 2% cap
        # (≈$1,000) is not the binding constraint for a 1% add.
        portfolio.positions["AAPL"] = Position("AAPL", 10, 100.05, "2026-01-06")
        portfolio.cash = 100_000.0 - 10 * 100.05  # ≈ $98,999
        # Equity at fill time = cash + position marked at the fill bar's
        # close ($100.0 — execute_next_open marks before sizing adds).
        equity_at_fill = portfolio.equity({"AAPL": 100.0})
        expected_add = int(equity_at_fill * 0.01 // (100.0 * 1.0005))
        portfolio.submit([Order("AAPL", "ADD", size_pct=1.0, issued_on="2026-01-07")])
        fills = portfolio.execute_next_open({"AAPL": _bar("AAPL", "2026-01-08", 100.0)})

        assert len(fills) == 1
        assert fills[0].side == "ADD"
        pos = portfolio.positions["AAPL"]
        assert expected_add > 0
        assert pos.shares == 10 + expected_add
        # Volume-weighted average entry.
        expected_avg = (10 * 100.05 + expected_add * fills[0].price) / pos.shares
        assert pos.avg_entry == pytest.approx(expected_avg)
        assert pos.last_add_date == "2026-01-08"
        # entry_date is preserved from the original open.
        assert pos.entry_date == "2026-01-06"

    def test_add_capped_at_total_deployment(self, portfolio):
        # Position already at ~1.9% deployed; a 2% add is clamped to headroom.
        portfolio.positions["AAPL"] = Position("AAPL", 19, 100.0, "2026-01-06")
        portfolio.submit([Order("AAPL", "ADD", size_pct=2.0)])
        fills = portfolio.execute_next_open({"AAPL": _bar("AAPL", "2026-01-07", 100.0)})
        pos = portfolio.positions["AAPL"]
        deployed = pos.cost_basis / portfolio.equity() * 100.0
        assert deployed <= portfolio.max_position_pct + 1e-6

    def test_add_at_cap_rejected(self, tmp_path):
        p = PaperPortfolio(db_path=str(tmp_path / "pp.db"))
        p.max_position_pct = 1.0
        # Deploy exactly 1% of 100k equity.
        p.positions["AAPL"] = Position("AAPL", 10, 1000.0, "d")
        p.submit([Order("AAPL", "ADD", size_pct=0.5)])
        assert p.execute_next_open({"AAPL": _bar("AAPL", "2026-01-07", 1000.0)}) == []

    def test_add_missing_position_rejected(self, portfolio):
        portfolio.submit([Order("MSFT", "ADD", size_pct=1.0)])
        assert portfolio.execute_next_open({"MSFT": _bar("MSFT", "2026-01-07")}) == []

    def test_add_blocked_during_risk_off(self, portfolio):
        portfolio.positions["AAPL"] = Position("AAPL", 10, 100.0, "d")
        portfolio.risk_off_until = 10
        portfolio.day_index = 1
        portfolio.submit([Order("AAPL", "ADD", size_pct=1.0)])
        assert portfolio.execute_next_open({"AAPL": _bar("AAPL", "2026-01-07")}) == []

    def test_buy_on_held_still_rejected_at_fill(self, portfolio):
        # BUY (not ADD) on a held ticker remains a fill-layer rejection —
        # pyramiding must be explicit (ADD side).
        portfolio.positions["AAPL"] = Position("AAPL", 10, 100.0, "d")
        portfolio.submit([Order("AAPL", "BUY", size_pct=1.0)])
        assert portfolio.execute_next_open({"AAPL": _bar("AAPL", "2026-01-07")}) == []
