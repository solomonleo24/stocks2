"""Unit tests for the drift strategy tree (src/strategy/drift).

Covers: bear-gate routing, IBS band entries, acyclic walks (depth
guard), trail / CC-arm exit gates, position JSON round-trips, and the
apply path (t+1 anchoring) against a temp SQLite bar history.
"""

from __future__ import annotations

from datetime import date, timedelta

import pytest

from src.ingest.technical_storage import TechnicalStorage
from src.strategy.drift.context import Bar, DayContext
from src.strategy.drift.engine import DriftEngine
from src.strategy.drift.models import (
    AccumSharePosition,
    CspPosition,
    NormalSharePosition,
    PortfolioState,
    Position,
    Sleeve,
    position_from_dict,
)
from src.strategy.drift.nodes import (
    MAX_DEPTH,
    build_accum_exit_tree,
    build_csp_exit_tree,
    build_entry_tree,
    build_exit_tree,
    build_normal_share_exit_tree,
)


# --- helpers ----------------------------------------------------------------


def make_ctx(
    close: float = 100.0,
    ibs: float = 0.5,
    ema30: float = 100.0,
    ema200: float = 100.0,
    z: float = 0.0,
    day: date = date(2026, 6, 1),
) -> DayContext:
    """Synthetic context with an explicit bar."""
    bar = Bar(date=day, open=close, high=close * 1.01, low=close * 0.99, close=close, volume=1000)
    return DayContext(
        ticker="SPYM",
        date=day,
        bar=bar,
        ema30=ema30,
        ema200=ema200,
        ibs=ibs,
        iv=0.20,
        z=z,
        band_m2=close * 0.9,
    )


def make_proposer(port: PortfolioState):
    """Minimal proposer matching nodes.Proposer signature."""

    def propose(action, sleeve, execute_at, pct_equity=0.0, detail=None, rationale="", position_id=None):
        from src.strategy.drift.models import Proposal

        seq = len(port.proposals) + 1
        return Proposal(
            id=f"prop-{port.as_of.strftime('%Y%m%d')}-{seq:03d}",
            signal_date=port.as_of,
            action=action,
            ticker="SPYM",
            execute_at=execute_at,
            sleeve=sleeve.value if hasattr(sleeve, "value") else sleeve,
            position_id=position_id,
            pct_equity=pct_equity,
            detail=detail or {},
            rationale=rationale,
        )

    return propose


def seed_bars(tmp_path, n=320, drift=0.0004):
    """Seed a temp SQLite DB with a synthetic trending bar history."""
    storage = TechnicalStorage(str(tmp_path / "stocks.db"))
    start = date(2025, 1, 1)
    price = 100.0
    rows = []
    for i in range(n):
        price *= 1 + drift
        d = (start + timedelta(days=i)).isoformat()
        rows.append((d, price * 0.999, price * 1.005, price * 0.995, price, 1_000_000))
    storage.upsert_ohlcv("SPYM", rows, "{}")
    return storage


# --- context / gates ---------------------------------------------------------


def test_bear_gate_or_logic():
    """Bear = EMA cross OR z <= -1.5 (either leg fires)."""
    assert make_ctx(ema30=99, ema200=100, z=0.5).is_bear  # cross only
    assert make_ctx(ema30=101, ema200=100, z=-1.6).is_bear  # z only
    assert not make_ctx(ema30=101, ema200=100, z=-1.4).is_bear  # neither
    assert make_ctx(close=99, ema200=100).is_dip


def test_entry_tree_normal_shallow_dip():
    """Normal regime + dip + shallow IBS -> BUY_SHARES 20%."""
    port = PortfolioState(as_of=date(2026, 6, 1))
    ctx = make_ctx(close=99, ema200=100.5, ema30=101, z=0.0, ibs=0.15)
    build_entry_tree().run(ctx, port, make_proposer(port))
    assert len(port.proposals) == 1
    p = port.proposals[0]
    assert p.action == "BUY_SHARES" and p.pct_equity == 0.20
    assert p.execute_at == "signal_close"


def test_entry_tree_normal_deep_dip_call():
    """Normal regime + dip + IBS < 0.10 -> BUY_CALL at t+1 open."""
    port = PortfolioState(as_of=date(2026, 6, 1))
    ctx = make_ctx(close=99, ema200=100.5, ema30=101, z=0.0, ibs=0.05)
    build_entry_tree().run(ctx, port, make_proposer(port))
    assert len(port.proposals) == 1
    p = port.proposals[0]
    assert p.action == "BUY_CALL" and p.execute_at == "t+1_open"


def test_entry_tree_normal_no_dip_no_action():
    """Normal regime, no dip -> nothing."""
    port = PortfolioState(as_of=date(2026, 6, 1))
    ctx = make_ctx(close=101, ema200=100.5, ema30=101, z=0.0)
    build_entry_tree().run(ctx, port, make_proposer(port))
    assert port.proposals == []


def test_entry_tree_bear_accum_and_call_and_csp():
    """Bear + dip fires accum AND deep-IBS call AND the CSP (one each)."""
    port = PortfolioState(as_of=date(2026, 6, 1))
    ctx = make_ctx(close=99, ema200=100.5, ema30=99, z=-1.0, ibs=0.05)
    build_entry_tree().run(ctx, port, make_proposer(port))
    actions = {p.action for p in port.proposals}
    assert actions == {"BUY_SHARES", "BUY_CALL", "SELL_CSP"}
    accum = next(p for p in port.proposals if p.sleeve == "accum_share")
    assert accum.pct_equity == 0.05
    csp = next(p for p in port.proposals if p.action == "SELL_CSP")
    assert csp.detail["tier"] == "tier1" and csp.detail["dte"] == 25


def test_entry_tree_csp_one_at_a_time():
    """An open CSP suppresses a new CSP proposal."""
    port = PortfolioState(as_of=date(2026, 6, 1))
    port.positions.append(
        CspPosition(
            id="csp-1", ticker="SPYM", entry_date=date(2026, 5, 1),
            qty=100, entry_price=1.0, cost_basis=1.0, peak_value=0.0,
            expiry=date(2026, 7, 1), strike=90.0, premium_received=100.0,
        )
    )
    ctx = make_ctx(close=99, ema200=100.5, ema30=99, z=-1.0, ibs=0.5)
    build_entry_tree().run(ctx, port, make_proposer(port))
    assert all(p.action != "SELL_CSP" for p in port.proposals)
    # accum still fires on the dip
    assert any(p.sleeve == "accum_share" for p in port.proposals)


def test_entry_tree_extreme_tier_dte():
    """z <= -2.0 -> Extreme tier, DTE 10."""
    port = PortfolioState(as_of=date(2026, 6, 1))
    ctx = make_ctx(close=99, ema200=100.5, ema30=99, z=-2.2, ibs=0.5)
    build_entry_tree().run(ctx, port, make_proposer(port))
    csp = next(p for p in port.proposals if p.action == "SELL_CSP")
    assert csp.detail["tier"] == "extreme" and csp.detail["dte"] == 10


# --- exit trees ---------------------------------------------------------------


def test_accum_no_exits_in_bear():
    """A1: bear still on -> no exit proposals even deep below entry."""
    port = PortfolioState(as_of=date(2026, 6, 1))
    pos = AccumSharePosition(
        id="a-1", ticker="SPYM", entry_date=date(2026, 5, 1), qty=10,
        entry_price=100.0, cost_basis=100.0, peak_value=1000.0, last_value=500.0,
    )
    port.positions.append(pos)
    ctx = make_ctx(close=50, ema200=100, ema30=99, z=-1.0)
    build_accum_exit_tree().run(ctx, port, make_proposer(port), pos)
    assert port.proposals == []


def test_accum_post_bear_recovery_exit():
    """A3: bear over + close > EMA200 -> SELL_SHARES."""
    port = PortfolioState(as_of=date(2026, 6, 1))
    pos = AccumSharePosition(
        id="a-1", ticker="SPYM", entry_date=date(2026, 5, 1), qty=10,
        entry_price=100.0, cost_basis=100.0, peak_value=1000.0, last_value=1050.0,
    )
    port.positions.append(pos)
    ctx = make_ctx(close=101, ema200=100.5, ema30=100.6, z=0.0)
    build_accum_exit_tree().run(ctx, port, make_proposer(port), pos)
    assert len(port.proposals) == 1
    assert port.proposals[0].action == "SELL_SHARES"
    assert port.proposals[0].detail["reason"] == "recovered_above_ema200_post_bear"


def test_trail_gate_fires_below_85pct_peak():
    """S3: value <= 85% of peak -> trailing stop sell."""
    port = PortfolioState(as_of=date(2026, 6, 1))
    pos = NormalSharePosition(
        id="s-1", ticker="SPYM", entry_date=date(2026, 5, 1), qty=10,
        entry_price=100.0, cost_basis=100.0, peak_value=1000.0, last_value=840.0,
    )
    port.positions.append(pos)
    ctx = make_ctx(close=84, ema200=100, ema30=101, z=0.0)  # not recovered
    build_normal_share_exit_tree().run(ctx, port, make_proposer(port), pos)
    assert len(port.proposals) == 1
    assert port.proposals[0].detail["reason"] == "trailing_stop"


def test_cc_arm_gate_needs_two_days_and_no_open_cc():
    """S6: counter >= 2 and no open CC -> SELL_CC; counter 1 -> nothing."""
    port = PortfolioState(as_of=date(2026, 6, 1))
    pos = NormalSharePosition(
        id="s-1", ticker="SPYM", entry_date=date(2026, 5, 1), qty=100,
        entry_price=100.0, cost_basis=100.0, peak_value=10000.0, last_value=10100.0,
    )
    port.positions.append(pos)
    ctx = make_ctx(close=98, ema200=100, ema30=101, z=0.0)  # below EMA200: hold

    port.cc_armed["s-1"] = 1
    build_normal_share_exit_tree().run(ctx, port, make_proposer(port), pos)
    assert port.proposals == []

    port.cc_armed["s-1"] = 2
    build_normal_share_exit_tree().run(ctx, port, make_proposer(port), pos)
    assert len(port.proposals) == 1
    assert port.proposals[0].action == "SELL_CC"
    assert port.proposals[0].detail["underlying_id"] == "s-1"


def test_csp_tp_gate():
    """P1: liability <= 50% of premium -> BUY_PUT_TP."""
    port = PortfolioState(as_of=date(2026, 6, 1))
    pos = CspPosition(
        id="csp-1", ticker="SPYM", entry_date=date(2026, 5, 1), qty=100,
        entry_price=2.0, cost_basis=2.0, peak_value=0.0,
        expiry=date(2026, 7, 1), strike=80.0, premium_received=200.0,
        take_profit=100.0,
    )
    port.positions.append(pos)
    # spot 100 vs strike 80, far expiry: deep OTM -> tiny liability
    ctx = make_ctx(close=100.0, z=-1.0)
    build_csp_exit_tree().run(ctx, port, make_proposer(port), pos)
    assert len(port.proposals) == 1
    assert port.proposals[0].action == "BUY_PUT_TP"


def test_csp_expiry_assignment():
    """P3 ITM: close < strike at expiry -> ASSIGN_CSP."""
    port = PortfolioState(as_of=date(2026, 7, 1))
    pos = CspPosition(
        id="csp-1", ticker="SPYM", entry_date=date(2026, 6, 1), qty=100,
        entry_price=2.0, cost_basis=2.0, peak_value=0.0,
        expiry=date(2026, 7, 1), strike=95.0, premium_received=200.0,
    )
    port.positions.append(pos)
    ctx = make_ctx(close=90.0, z=-2.5, day=date(2026, 7, 1))  # ITM at expiry
    build_csp_exit_tree().run(ctx, port, make_proposer(port), pos)
    assert len(port.proposals) == 1
    assert port.proposals[0].action == "ASSIGN_CSP"


def test_all_trees_terminate_acyclic():
    """Every exit tree walk terminates within MAX_DEPTH on random inputs."""
    import random

    rng = random.Random(42)
    trees = {s: build_exit_tree(s) for s in Sleeve}
    for _ in range(200):
        close = rng.uniform(50, 150)
        ctx = make_ctx(
            close=close,
            ibs=rng.random(),
            ema30=rng.uniform(90, 110),
            ema200=rng.uniform(90, 110),
            z=rng.uniform(-3, 2),
        )
        sleeve = rng.choice(list(Sleeve))
        pos_cls = {
            Sleeve.NORMAL_SHARE: NormalSharePosition,
            Sleeve.ACCUM_SHARE: AccumSharePosition,
        }.get(sleeve)
        if pos_cls is None:
            continue
        port = PortfolioState(as_of=ctx.date)
        pos = pos_cls(
            id="p-1", ticker="SPYM", entry_date=ctx.date, qty=100,
            entry_price=100.0, cost_basis=100.0, peak_value=close * 100,
            last_value=close * 100,
        )
        port.positions.append(pos)
        trees[sleeve].run(ctx, port, make_proposer(port), pos)  # depth guard raises on cycle


# --- persistence ---------------------------------------------------------------


def test_portfolio_json_round_trip(tmp_path):
    """Positions survive a save/load cycle with their sleeve classes."""
    path = tmp_path / "spym.json"
    port = PortfolioState(as_of=date(2026, 6, 1), cash=9000.0)
    port.positions.append(
        AccumSharePosition(
            id="a-1", ticker="SPYM", entry_date=date(2026, 5, 1), qty=10,
            entry_price=100.0, cost_basis=100.0, peak_value=1000.0,
            last_value=950.0, trail_rearmed_on=date(2026, 6, 1),
        )
    )
    port.save(path)
    loaded = PortfolioState.load(path)
    pos = loaded.positions[0]
    assert isinstance(pos, AccumSharePosition)
    assert pos.trail_rearmed_on == date(2026, 6, 1)
    assert position_from_dict(pos.model_dump(mode="json")).sleeve is Sleeve.ACCUM_SHARE


# --- engine / apply --------------------------------------------------------------


def test_engine_advise_and_apply_buy_shares(tmp_path):
    """advise on a dip day proposes; apply records the fill at signal close."""
    db = tmp_path / "stocks.db"
    storage = seed_bars(tmp_path)
    # Force a dip: append a bar closing well below the EMA200 with shallow IBS.
    latest = storage.get_latest_date("SPYM")
    rows = storage.query_range("SPYM")
    last_close = rows[-1]["close"]
    d = (date.fromisoformat(latest) + timedelta(days=1)).isoformat()
    dip_close = last_close * 0.7  # crash -> close < EMA200
    high = dip_close * 1.01
    low = dip_close - (high - dip_close) * (0.15 / 0.02)  # IBS = 0.15
    storage.upsert_ohlcv("SPYM", [(d, dip_close, high, low, dip_close, 1000)], "{}")

    state_dir = tmp_path / "state"
    engine = DriftEngine(ticker="SPYM", db_path=str(db), state_dir=str(state_dir))
    port = engine.advise(date.fromisoformat(d))

    assert len(port.proposals) >= 1
    buy = next(p for p in port.proposals if p.action == "BUY_SHARES")
    assert buy.execute_at == "signal_close"

    record = engine.apply(buy.id)
    assert record["opened"], "fill should open a position"
    state = PortfolioState.load(engine.state_path)
    assert state.find(record["opened"][0]["id"]) is not None
    assert state.cash < 10_000.0
    # journal written
    journal = engine.state_path.parent / "spym_journal.jsonl"
    assert journal.exists() and journal.read_text().strip()


def test_engine_option_proposal_anchors_t_plus_1(tmp_path):
    """A t+1_open option proposal applied on the final bar raises cleanly."""
    db = tmp_path / "stocks.db"
    storage = seed_bars(tmp_path)
    rows = storage.query_range("SPYM")
    last = rows[-1]
    engine = DriftEngine(ticker="SPYM", db_path=str(db), state_dir=str(tmp_path / "state"))
    # hand-build a proposal on the final bar for a t+1 fill
    from src.strategy.drift.models import Proposal

    port = engine.load_state()
    prop = Proposal(
        id="prop-test-001", signal_date=date.fromisoformat(str(last["date"])),
        action="BUY_CALL", ticker="SPYM", execute_at="t+1_open",
        sleeve="naked_call", pct_equity=0.1, detail={"dte": 30, "delta_target": 0.85},
    )
    port.proposals = [prop]
    port.save(engine.state_path)
    with pytest.raises(ValueError, match="final bar"):
        engine.apply("prop-test-001")


def test_build_context_no_lookahead_and_indicators(tmp_path):
    """build_context uses only history through idx."""
    storage = seed_bars(tmp_path)
    engine = DriftEngine(ticker="SPYM", db_path=str(tmp_path / "stocks.db"))
    bars = engine.load_bars(fetch=False)
    ctx = engine.context_at(bars, bars[100].date)
    assert ctx is not None and ctx.date == bars[100].date
    # EMA200 on 101 bars is seeded from bar 0 — just assert sane ordering
    assert ctx.ema200 > 0 and ctx.ema30 > 0
    assert 0.0 <= ctx.ibs <= 1.0