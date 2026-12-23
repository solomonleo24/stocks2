"""Data models for the drift strategy: positions, proposals, portfolio state.

One position class per sleeve (user requirement: positions stored day to
day in JSON as their own classes, each carrying its stop-loss /
take-profit). ``PortfolioState`` serializes atomically to
``data/strategy_state/<ticker>.json``; applied fills also append to an
append-only ``<ticker>_journal.jsonl`` for auditability (AGENTS.md).
"""

from __future__ import annotations

import json
import os
import tempfile
from datetime import date as date_type
from enum import Enum
from pathlib import Path
from typing import Literal, Optional, Union

from pydantic import BaseModel, Field, field_serializer

TRAIL_FRACTION = 0.15  # -15% trail from peak (backup stop)


class Sleeve(str, Enum):
    """Position sleeves (one per doc §3 entry node)."""

    NORMAL_SHARE = "normal_share"        # X1: 20% dip shares, normal regime
    ACCUM_SHARE = "accum_share"          # X3: 5%/add bear accumulation
    NAKED_CALL = "naked_call"            # X2/X4: 30-DTE ~0.85Δ calls
    CSP = "csp"                          # X5: cash-secured put program
    CC_OVERLAY = "cc_overlay"            # 0.15Δ 30-DTE covered call
    ASSIGNED_SHARE = "assigned_share"    # P6/P7: CSP assignment shares


class Proposal(BaseModel):
    """An advisory suggestion — the engine proposes, the operator applies.

    Attributes:
        id: Unique id ``prop-YYYYMMDD-NNN``.
        signal_date: Bar date the signal fired on.
        action: What to do (see module docstring of engine for semantics).
        ticker: Underlying.
        execute_at: ``"t+1_open"`` for all options, ``"signal_close"``
            for shares (Decision #6).
        sleeve: Position sleeve the action creates or closes.
        position_id: Target position id for close/settle actions.
        pct_equity: Stake as fraction of equity (entry sizing).
        detail: Node-specific parameters (delta target, DTE, strike, ...).
        rationale: Which node fired and the inputs that triggered it.
        status: ``proposed`` | ``applied`` | ``declined``.
    """

    id: str
    signal_date: date_type
    action: str
    ticker: str
    execute_at: str
    sleeve: str
    position_id: Optional[str] = None
    pct_equity: float = 0.0
    detail: dict = Field(default_factory=dict)
    rationale: str = ""
    status: str = "proposed"


class Position(BaseModel):
    """Base position — shared bookkeeping and the stop/TP contract.

    Stop-loss and take-profit semantics are per-sleeve (doc §6):

    * Share sleeves: ``stop_loss`` is the evaluated trail,
      ``(1 - trail_pct) * peak_value``, recomputed daily; take-profit is
      the recovery exit (close > EMA200), which needs no numeric level.
    * Naked call: no stop, no TP — hold to expiry, settle at intrinsic.
    * CSP: ``take_profit`` = 50% of premium received (buy-back trigger);
      the "stop" is assignment at the strike.
    * CC overlay: settles at intrinsic at expiry; roll decision lives in
      the owning share position's tree.
    """

    sleeve: Sleeve
    id: str
    ticker: str
    entry_date: date_type
    qty: int                       # shares for shares-sleeves; 100*contracts for options
    entry_price: float             # per share (options: premium)
    cost_basis: float              # avg cost per share (shares) / net premium (options)
    peak_value: float              # peak marked value since entry (trail reference)
    last_value: float = 0.0        # latest mark (advisory inspection)
    trail_pct: float = TRAIL_FRACTION
    stop_loss: Optional[float] = None   # evaluated trail level (shares sleeves)
    take_profit: Optional[float] = None # numeric TP where one exists (CSP)
    expiry: Optional[date_type] = None
    strike: Optional[float] = None
    notes: str = ""

    def evaluated_stop(self) -> Optional[float]:
        """The live trail level for share sleeves, else None."""
        if self.sleeve in (Sleeve.NORMAL_SHARE, Sleeve.ACCUM_SHARE, Sleeve.ASSIGNED_SHARE):
            return (1.0 - self.trail_pct) * self.peak_value
        return None


class NormalSharePosition(Position):
    """X1 — normal-regime dip shares (20% of equity).

    Exits: recovery above EMA200 (primary), -15% trail from peak
    (backup), CC overlay runs while held.
    """

    sleeve: Literal[Sleeve.NORMAL_SHARE] = Sleeve.NORMAL_SHARE


class AccumSharePosition(Position):
    """X3 — bear accumulation add (5% of equity per add, no IBS filter).

    No stops, no overlay, no exits while the bear persists. After the
    bear ends the -15% trail re-arms from the post-bear peak
    (``trail_rearmed_on`` records the re-arm date).
    """

    sleeve: Literal[Sleeve.ACCUM_SHARE] = Sleeve.ACCUM_SHARE
    trail_rearmed_on: Optional[date_type] = None


class NakedCallPosition(Position):
    """X2/X4 — naked 30-DTE ~0.85Δ call. No stop, no overlay.

    Holds to expiry; settles at intrinsic (0 if OTM).
    """

    sleeve: Literal[Sleeve.NAKED_CALL] = Sleeve.NAKED_CALL
    delta_target: float = 0.85
    dte: int = 30


class CspPosition(Position):
    """X5 — cash-secured put, sold at t+1 open.

    TP: buy back when liability <= 50% of premium received. OTM expiry
    keeps the premium; ITM expiry assigns shares at the strike.
    """

    sleeve: Literal[Sleeve.CSP] = Sleeve.CSP
    premium_received: float = 0.0   # total premium (per-share * 100 * contracts)
    dte: int = 25
    tier: str = "tier1"             # tier1 (DTE 25) | extreme (DTE 10, z <= -2.0)


class CcOverlayPosition(Position):
    """Covered call overlay — 0.15Δ, 30-DTE, sold/rolled at t+1 open.

    Linked to its underlying share position via ``underlying_id``.
    """

    sleeve: Literal[Sleeve.CC_OVERLAY] = Sleeve.CC_OVERLAY
    premium_received: float = 0.0
    underlying_id: str = ""
    dte: int = 30


class AssignedSharePosition(Position):
    """P6/P7 — shares bought at the CSP strike on assignment.

    Held with a CC overlay until ``z >= 0`` (back on the regression
    line), then sold.
    """

    sleeve: Literal[Sleeve.ASSIGNED_SHARE] = Sleeve.ASSIGNED_SHARE


PositionT = Union[
    NormalSharePosition,
    AccumSharePosition,
    NakedCallPosition,
    CspPosition,
    CcOverlayPosition,
    AssignedSharePosition,
]

POSITION_CLASSES: dict[Sleeve, type[Position]] = {
    Sleeve.NORMAL_SHARE: NormalSharePosition,
    Sleeve.ACCUM_SHARE: AccumSharePosition,
    Sleeve.NAKED_CALL: NakedCallPosition,
    Sleeve.CSP: CspPosition,
    Sleeve.CC_OVERLAY: CcOverlayPosition,
    Sleeve.ASSIGNED_SHARE: AssignedSharePosition,
}


def position_from_dict(data: dict) -> Position:
    """Deserialize a position dict to its sleeve-specific class.

    Args:
        data: Parsed JSON dict with a ``sleeve`` key.

    Returns:
        The concrete :class:`Position` subclass instance.

    Raises:
        ValueError: On unknown sleeve.
    """
    cls = POSITION_CLASSES[Sleeve(data["sleeve"])]
    return cls.model_validate(data)


class PortfolioState(BaseModel):
    """Day-to-day persisted portfolio (advisory book).

    Attributes:
        ticker: Underlying.
        as_of: Date of the last advise/apply run.
        cash: Advisory cash balance (starts at ``initial_cash``).
        equity: cash + marked position values.
        positions: Open positions, each with its own stop/TP.
        cc_armed: Share position id -> consecutive days close > EMA200
            (the CC arm counter; state bookkeeping, not a tree node).
        proposals: Today's open suggestions.
        applied: Append-only log of applied fills (also in the journal).
    """

    ticker: str = "SPYM"
    as_of: Optional[date_type] = None
    cash: float = 10_000.0
    equity: float = 10_000.0
    positions: list[Position] = Field(default_factory=list)
    cc_armed: dict[str, int] = Field(default_factory=dict)
    proposals: list[Proposal] = Field(default_factory=list)
    applied: list[dict] = Field(default_factory=list)

    @field_serializer("positions")
    def _serialize_positions(self, positions: list[Position]) -> list[dict]:
        """Dump each position via its CONCRETE class (keeps subclass fields)."""
        return [p.model_dump(mode="json") for p in positions]

    # --- sleeve lookups ---------------------------------------------------

    def open_positions(self, sleeve: Sleeve) -> list[Position]:
        """Open positions of one sleeve."""
        return [p for p in self.positions if p.sleeve is sleeve]

    def find(self, position_id: str) -> Optional[Position]:
        """Find an open position by id, or None."""
        return next((p for p in self.positions if p.id == position_id), None)

    def open_cc_for(self, underlying_id: str, today: date_type) -> Optional[Position]:
        """The currently open CC overlay on a share position, or None.

        Args:
            underlying_id: Share position id the CC is written against.
            today: Evaluation date (a CC is open while ``expiry > today``).
        """
        for p in self.positions:
            if (
                p.sleeve is Sleeve.CC_OVERLAY
                and p.underlying_id == underlying_id
                and (p.expiry is None or p.expiry > today)
            ):
                return p
        return None

    # --- persistence -------------------------------------------------------

    @staticmethod
    def state_path(ticker: str, state_dir: str | Path = "data/strategy_state") -> Path:
        """Path of the portfolio JSON for a ticker."""
        return Path(state_dir) / f"{ticker.lower()}.json"

    @staticmethod
    def journal_path(ticker: str, state_dir: str | Path = "data/strategy_state") -> Path:
        """Path of the append-only fill journal for a ticker."""
        return Path(state_dir) / f"{ticker.lower()}_journal.jsonl"

    @classmethod
    def load(cls, path: str | Path) -> "PortfolioState":
        """Load state from JSON, or return a fresh $10k book if missing.

        Args:
            path: Portfolio JSON path.

        Returns:
            Deserialized :class:`PortfolioState`.
        """
        p = Path(path)
        if not p.exists():
            return cls()
        data = json.loads(p.read_text())
        data["positions"] = [position_from_dict(d) for d in data.get("positions", [])]
        return cls.model_validate(data)

    def save(self, path: str | Path) -> None:
        """Atomically write the portfolio JSON (tmp + rename)."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=str(p.parent), suffix=".tmp")
        try:
            with os.fdopen(fd, "w") as fh:
                fh.write(self.model_dump_json(indent=2))
            os.replace(tmp, p)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)

    def append_journal(self, ticker: str, entry: dict, state_dir: str | Path = "data/strategy_state") -> None:
        """Append one JSON line to the fill journal."""
        p = self.journal_path(ticker, state_dir)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a") as fh:
            fh.write(json.dumps(entry) + "\n")