"""Pydantic data models for the turtle-revol daily state machine.

Shared by the pure engine (:mod:`src.strategy.turtle_rev.daily`), the
in-memory state store (:mod:`src.strategy.turtle_rev.store`) and the MCP
server (:mod:`src.mcp.turtle_server`). These models define the
serialization of ``data/turtle_rev/state/<TICKER>.json`` (schema v1).

Advisory only — never places orders (AGENTS.md).
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

#: Current state-file schema version. Bump on any breaking state change
#: and add a migration in :mod:`src.strategy.turtle_rev.store`.
#: v2 (2026-06-26): burst sleeve removed — v1 files migrate by stripping
#: the ``burst`` slot, the cooldowns block, and the burst config keys.
#: v3 (2026-06-26): the breakout ADX gate applies to ALL THREE breakout
#: sleeves and requires ADX >= 35 AND rising vs the prior session
#: (today > yesterday); v2 files migrate by bumping a stored
#: ``breakout_adx_min`` of 30.0 (the old default) to 35.0.
SCHEMA_VERSION = 3


class TurtleConfig(BaseModel):
    """Tunable knobs for one ticker's state machine (D8).

    Defaults are the v4 validated config (``features.py`` / the dry run).
    Gamma-alignment tuning passes ``bound_mult`` / ``osc_span`` via
    ``run(knobs=..., provenance=...)``; changes raise a ``knobs_changed``
    event. ``window_5m_days`` / ``window_daily_bars`` bound the stored
    bar history (D4).
    """

    # --- Oscillator model knobs (gamma-tuning pass-through) ---------------
    bound_mult: float = 3
    osc_span: int = 30
    # --- Regime / signal gates --------------------------------------------
    # RANGE/TREND classification boundary (regime read + flip events).
    adx_range_max: float = 20.0
    # Breakout trend-confirmation gate (ALL THREE breakout sleeves):
    # entries require ADX >= this AND rising vs the prior session
    # (today > yesterday). Fails closed on NaN.
    breakout_adx_min: float = 35.0
    breakout_dte: int = 30
    breakout_delta: float = 0.30
    # --- Budgets (dollars per entry) ---------------------------------------
    breakout_budget: float = 5_000.0
    underlying_breakout_budget: float = 750.0
    put_breakout_budget: float = 750.0
    # --- Risk controls ------------------------------------------------------
    hedge_cap: int = 390
    opt_tp: float = 0.70
    hard_sl: float = 0.50
    # Breakout trailing stop below peak mark (spec: -15%). Breakout
    # positions have no band-reentry exit — they run to expiry or a
    # managed exit (tp / trail / hard_sl), >= ~15 days by construction.
    breakout_trail: float = 0.15
    # --- Bar windows (D4) ----------------------------------------------------
    window_5m_days: int = 20
    window_daily_bars: int = 250
    # --- Provenance of the last knob change (D8) ----------------------------
    knobs_provenance: dict | None = None


class SyntheticSpec(BaseModel):
    """Synthetic Black-Scholes hint for a signal/position (labeled).

    All numbers are engine-side synthetic marks (rolling-RV BS, VRP=0) —
    optimistic per the strategy plan caveats. Live pricing for any human
    decision must come from Robinhood chain quotes (AGENTS.md / D5).
    """

    spot: float
    strike: float | None = None
    premium_est: float | None = None
    mark: float | None = None  # synthetic mark at proposal time
    contracts_est: int = 0
    sigma: float | None = None
    as_of_bar: str


class LiveQuote(BaseModel):
    """Live Robinhood option quote attached at ``propose`` time (D5).

    ``tradable`` mirrors the RH tradability flag when available; the book
    check (bid/ask > 0) is enforced regardless.
    """

    contract_id: str
    occ: str | None = None
    mark: float
    bid: float
    ask: float
    iv: float | None = None
    delta: float | None = None
    oi: int | None = None
    volume: int | None = None
    tradable: bool | None = None
    as_of: str | None = None
    #: D5 validation warnings (populated by ``propose``, never blocks).
    warnings: list[str] = Field(default_factory=list)


class Fill(BaseModel):
    """Human-approved fill, recorded verbatim from live RH (D10).

    Extra RH wire fields are preserved as-is (audit trail).
    """

    model_config = ConfigDict(extra="allow")

    premium: float
    bid: float | None = None
    ask: float | None = None
    contracts: int | None = None
    as_of: str | None = None


class SignalCandidate(BaseModel):
    """A signal emitted by ``run`` — synthetic spec only, never a quote.

    The agent pulls live RH chain quotes for the spec, then calls
    ``propose`` with the live quote (D5). ``pricing`` is always
    ``"synthetic_bs"`` — candidates are labeled synthetic by construction.
    """

    id: str
    ticker: str
    sleeve: str  # breakout | underlying_breakout | put_breakout
    instrument: str  # option | stock
    type: str  # call | put | stock
    direction: int  # +1 up/call side, -1 down/put side
    pricing: str = "synthetic_bs"
    target_delta: float | None = None
    target_dte: int
    target_expiry: str | None = None
    expiry_rule: str | None = None  # nearest_ge_target | None
    budget: float
    synthetic: SyntheticSpec
    signal_bar: str
    spot: float
    adx: float | None = None
    details: dict = Field(default_factory=dict)


class Position(BaseModel):
    """A tracked position through the propose → open/closed lifecycle.

    Status transitions happen only via ``record_decision`` with
    human-approved fills from live RH quotes (D10). ``synthetic`` is the
    engine hint at signal time; ``live`` is the evaluated Robinhood quote
    at propose time; ``fill`` is the approved execution; ``exit`` records
    the close; ``exit_candidate`` is the latest synthetic exit trigger
    awaiting a human decision.
    """

    id: str
    ticker: str
    mode: str  # breakout | underlying_breakout | put_breakout
    instrument: str  # option | stock
    type: str  # call | put | stock
    direction: int
    strike: float | None = None
    dte_target: int
    target_expiry: str | None = None
    budget: float
    contracts_est: int
    entry_ts: str
    entry_spot: float
    adx_entry: float | None = None
    sigma_entry: float | None = None
    status: str = "proposed"  # proposed | open | rejected | closed
    synthetic: SyntheticSpec
    live: LiveQuote | None = None
    fill: Fill | None = None
    exit: dict | None = None
    exit_candidate: dict | None = None
    created_at: str