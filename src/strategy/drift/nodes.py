"""Strategy tree nodes — one class per node in ``docs/spym_strategy_tree.md``.

The graph is a DAG by construction: every walk is a linear chain that
ends in a terminal ``Hold``/``NoAction`` node (the mermaid's hold
self-loops were dissolved into single-pass gates). Nodes never touch
the DB or JSON — they take a :class:`~src.strategy.drift.context.DayContext`,
the :class:`~src.strategy.drift.models.PortfolioState`, and a ``propose``
callable, and return ``(proposal_or_None, child_label)``.

Entry tree (capital deployment, evaluated once per day):

    BearGate -> normal: NormalDipGate -> IBSBandGate -> proposals
             -> bear:   BearAccumGate -> BearCallGate -> CspProgramGate

Exit trees (each open position walks ITS OWN tree daily):

    NORMAL_SHARE:   RecoveryGate -> TrailGate -> CcExpiredGate -> CcArmGate -> HoldShares
    ACCUM_SHARE:    BearStillGate -> AccumRecoveryGate -> AccumTrailGate -> HoldAccum
    NAKED_CALL:     CallExpiryGate -> HoldCall
    CSP:            CspTpGate -> CspExpiryGate -> HoldCsp
    CC_OVERLAY:     CcExpiryGate -> HoldCc
    ASSIGNED_SHARE: AssignedZGate -> HoldAssigned
"""

from __future__ import annotations

from typing import Callable, Optional

from src.backtest.bs import bs_price
from src.strategy.drift.context import DayContext
from src.strategy.drift.models import (
    PortfolioState,
    Position,
    Proposal,
    Sleeve,
)

MAX_DEPTH = 24

# Proposer: engine-supplied factory that mints proposal ids and appends
# to the day's proposal list. Signature: (action, sleeve, execute_at,
# pct_equity, detail, rationale, position_id) -> Proposal
Proposer = Callable[..., Proposal]


class Node:
    """Base tree node.

    Subclasses implement :meth:`evaluate`; the engine calls :meth:`run`
    which walks ``children`` by the returned label until a terminal
    (``None``) label. A depth guard asserts the DAG property.
    """

    name: str = "node"

    def __init__(self, children: Optional[dict[str, "Node"]] = None) -> None:
        """Wire children by routing label.

        Args:
            children: Label -> child node mapping (empty for terminals).
        """
        self.children: dict[str, Node] = children or {}

    def evaluate(
        self,
        ctx: DayContext,
        port: PortfolioState,
        propose: Proposer,
        pos: Optional[Position] = None,
    ) -> tuple[Optional[Proposal], Optional[str]]:
        """Evaluate this node.

        Args:
            ctx: Today's context.
            port: Portfolio state (positions, counters).
            propose: Proposal factory (see :data:`Proposer`).
            pos: The position being walked (exit trees only; None for
                the entry tree).

        Returns:
            ``(proposal or None, child_label or None)``. A ``None``
            label terminates the walk (hold / no action).
        """
        raise NotImplementedError

    def run(
        self,
        ctx: DayContext,
        port: PortfolioState,
        propose: Proposer,
        pos: Optional[Position] = None,
        depth: int = 0,
    ) -> None:
        """Walk this node and its routed children, collecting proposals.

        Args:
            ctx: Today's context.
            port: Portfolio state.
            propose: Proposal factory.
            pos: Position under evaluation (exit trees).
            depth: Recursion guard depth.

        Raises:
            RuntimeError: If the walk exceeds :data:`MAX_DEPTH` (the
                graph must be acyclic).
        """
        if depth > MAX_DEPTH:
            raise RuntimeError(f"drift tree cycle: {self.name} exceeded depth {MAX_DEPTH}")
        proposal, label = self.evaluate(ctx, port, propose, pos)
        if proposal is not None:
            port.proposals.append(proposal)
        child = self.children.get(label) if label else None
        if child is not None:
            child.run(ctx, port, propose, pos, depth + 1)


# ============================================================================
# Entry tree
# ============================================================================


class BearGate(Node):
    """Mermaid B — ``EMA30 < EMA200 OR z <= -1.5`` routes the day."""

    name = "bear_gate"

    def evaluate(self, ctx, port, propose, pos=None):
        return None, ("bear" if ctx.is_bear else "normal")


class NormalDipGate(Node):
    """Mermaid N1 — normal regime, dip day = close < EMA200."""

    name = "normal_dip_gate"

    def evaluate(self, ctx, port, propose, pos=None):
        return None, ("dip" if ctx.is_dip else "none")


class IBSBandGate(Node):
    """Mermaid N2 — shallow dip (0.10 <= IBS < 0.20) buys 20% shares at
    signal close; deep exhaustion (IBS < 0.10) buys a 30-DTE ~0.85Δ call
    at t+1 open (10% of equity)."""

    name = "ibs_band"

    def evaluate(self, ctx, port, propose, pos=None):
        if 0.10 <= ctx.ibs < 0.20:
            return (
                propose(
                    action="BUY_SHARES",
                    sleeve=Sleeve.NORMAL_SHARE,
                    execute_at="signal_close",
                    pct_equity=0.20,
                    detail={"ibs_band": [0.10, 0.20]},
                    rationale=(
                        f"normal regime, dip day (close {ctx.bar.close:.2f} < "
                        f"EMA200 {ctx.ema200:.2f}), shallow IBS {ctx.ibs:.2f}"
                    ),
                ),
                None,
            )
        if ctx.ibs < 0.10:
            return (
                propose(
                    action="BUY_CALL",
                    sleeve=Sleeve.NAKED_CALL,
                    execute_at="t+1_open",
                    pct_equity=0.10,
                    detail={"delta_target": 0.85, "dte": 30},
                    rationale=(
                        f"normal regime, dip day, deep exhaustion IBS {ctx.ibs:.2f}"
                    ),
                ),
                None,
            )
        return None, None  # IBS >= 0.20: no action


class BearAccumGate(Node):
    """Mermaid R1 — bear regime dip-day share accumulation, 5% of equity
    per add, no IBS filter, fills at signal close."""

    name = "bear_accum_gate"

    def evaluate(self, ctx, port, propose, pos=None):
        if not ctx.is_dip:
            return None, None
        return (
            propose(
                action="BUY_SHARES",
                sleeve=Sleeve.ACCUM_SHARE,
                execute_at="signal_close",
                pct_equity=0.05,
                detail={"accumulation": True},
                rationale=(
                    f"bear regime ({'EMA30<EMA200' if ctx.ema30 < ctx.ema200 else ''}"
                    f"{' and ' if ctx.ema30 < ctx.ema200 and ctx.z <= -1.5 else ''}"
                    f"{'z<=-1.5' if ctx.z <= -1.5 else ''}), dip day, "
                    f"accumulation add, IBS {ctx.ibs:.2f}"
                ),
            ),
            "calls",
        )


class BearCallGate(Node):
    """Mermaid R3 — bear regime, IBS < 0.10 also buys the 30-DTE call."""

    name = "bear_call_gate"

    def evaluate(self, ctx, port, propose, pos=None):
        if ctx.ibs < 0.10:
            return (
                propose(
                    action="BUY_CALL",
                    sleeve=Sleeve.NAKED_CALL,
                    execute_at="t+1_open",
                    pct_equity=0.10,
                    detail={"delta_target": 0.85, "dte": 30},
                    rationale=f"bear regime, deep exhaustion IBS {ctx.ibs:.2f}",
                ),
                "csp",
            )
        return None, "csp"


class CspProgramGate(Node):
    """Mermaid R2 — one CSP at a time; -2.0σ strike, DTE 25 (Tier 1) or
    10 (Extreme, z <= -2.0), 15% of equity, sold at t+1 open."""

    name = "csp_program_gate"

    def evaluate(self, ctx, port, propose, pos=None):
        if port.open_positions(Sleeve.CSP):
            return None, None  # one CSP at a time
        tier = "extreme" if ctx.z <= -2.0 else "tier1"
        dte = 10 if tier == "extreme" else 25
        return (
            propose(
                action="SELL_CSP",
                sleeve=Sleeve.CSP,
                execute_at="t+1_open",
                pct_equity=0.15,
                detail={"sigma_band": -2.0, "dte": dte, "tier": tier},
                rationale=(
                    f"bear regime, no CSP open, z={ctx.z:.2f} ({tier}), "
                    f"strike anchored to -2.0σ band {ctx.band_m2:.2f}"
                ),
            ),
            None,
        )


def build_entry_tree() -> Node:
    """Assemble the entry tree (mermaid B/N1/N2/R1/R2/R3), acyclic."""
    return BearGate(
        children={
            "normal": NormalDipGate(children={"dip": IBSBandGate()}),
            "bear": BearAccumGate(children={"calls": BearCallGate(children={"csp": CspProgramGate()})}),
        }
    )


# ============================================================================
# Exit trees — normal-regime shares (X1)
# ============================================================================


class RecoveryGate(Node):
    """Mermaid S1 — close > EMA200 (1 day): sell shares, close CC at mark."""

    name = "recovery_gate"

    def evaluate(self, ctx, port, propose, pos=None):
        if ctx.bar.close > ctx.ema200:
            return (
                propose(
                    action="SELL_SHARES",
                    sleeve=Sleeve.NORMAL_SHARE,
                    execute_at="signal_close",
                    position_id=pos.id,
                    detail={"reason": "recovered_above_ema200", "close_cc": True},
                    rationale=(
                        f"recovered above EMA200 (close {ctx.bar.close:.2f} > "
                        f"{ctx.ema200:.2f})"
                    ),
                ),
                None,
            )
        return None, "trail"


class TrailGate(Node):
    """Mermaid S3 — value <= 85% of peak: -15% trailing backup stop."""

    name = "trail_gate"

    def evaluate(self, ctx, port, propose, pos=None):
        stop = pos.evaluated_stop()
        if stop is not None and pos.last_value <= stop:
            return (
                propose(
                    action="SELL_SHARES",
                    sleeve=pos.sleeve,
                    execute_at="signal_close",
                    position_id=pos.id,
                    detail={"reason": "trailing_stop", "close_cc": True},
                    rationale=(
                        f"-15% trail hit: value {pos.last_value:.2f} <= "
                        f"{stop:.2f} (85% of peak {pos.peak_value:.2f})"
                    ),
                ),
                None,
            )
        return None, "cc_expiry"


class CcExpiredGate(Node):
    """Mermaid S8 — an open CC that reached expiry: settle at intrinsic;
    roll (new CC at t+1 open) only if the arm counter is still >= 2."""

    name = "cc_expired_gate"

    def evaluate(self, ctx, port, propose, pos=None):
        cc = port.open_cc_for(pos.id, ctx.date)
        if cc is not None and cc.expiry is not None and cc.expiry <= ctx.date:
            armed = port.cc_armed.get(pos.id, 0)
            return (
                propose(
                    action="SETTLE_CC",
                    sleeve=Sleeve.CC_OVERLAY,
                    execute_at="signal_close",
                    position_id=cc.id,
                    detail={"roll": armed >= 2, "underlying_id": pos.id},
                    rationale=(
                        f"CC {cc.id} expired; settle at intrinsic"
                        + (f"; roll armed ({armed}d above EMA200)" if armed >= 2 else "")
                    ),
                ),
                None,
            )
        return None, "cc_arm"


class CcArmGate(Node):
    """Mermaid S6 — 2 consecutive days close > EMA200 and no CC open:
    propose selling a 0.15Δ 30-DTE CC at t+1 open. The counter itself is
    engine bookkeeping (``port.cc_armed``), so this gate keeps the graph
    acyclic — no S5->S6 self-loop."""

    name = "cc_arm_gate"

    def evaluate(self, ctx, port, propose, pos=None):
        armed = port.cc_armed.get(pos.id, 0)
        if armed >= 2 and port.open_cc_for(pos.id, ctx.date) is None:
            return (
                propose(
                    action="SELL_CC",
                    sleeve=Sleeve.CC_OVERLAY,
                    execute_at="t+1_open",
                    position_id=pos.id,
                    detail={"delta_target": 0.15, "dte": 30, "underlying_id": pos.id},
                    rationale=(
                        f"{armed} consecutive days above EMA200, no CC open — "
                        f"arm covered call on {pos.id}"
                    ),
                ),
                None,
            )
        return None, None


class HoldShares(Node):
    """Mermaid S5 — terminal: hold shares, run CC overlay logic tomorrow."""

    name = "hold_shares"

    def evaluate(self, ctx, port, propose, pos=None):
        return None, None


def build_normal_share_exit_tree() -> Node:
    """S1 -> S3 -> S8 -> S6 -> S5 as a linear, acyclic chain."""
    return RecoveryGate(children={"trail": TrailGate(children={
        "cc_expiry": CcExpiredGate(children={"cc_arm": CcArmGate(children={})}),
    })})
    # HoldShares is the implicit terminal (no children wired); kept as a
    # named class for doc 1:1 mapping — CcArmGate's None label lands there.


# ============================================================================
# Exit trees — accumulation shares (X3)
# ============================================================================


class BearStillGate(Node):
    """Mermaid A1 — bear still on: NO stop, NO overlay, NO exits."""

    name = "bear_still_gate"

    def evaluate(self, ctx, port, propose, pos=None):
        return None, ("recovery" if not ctx.is_bear else None)  # None label = hold


class AccumRecoveryGate(Node):
    """Mermaid A3 — post-bear: close > EMA200 sells the accumulation."""

    name = "accum_recovery_gate"

    def evaluate(self, ctx, port, propose, pos=None):
        if ctx.bar.close > ctx.ema200:
            return (
                propose(
                    action="SELL_SHARES",
                    sleeve=Sleeve.ACCUM_SHARE,
                    execute_at="signal_close",
                    position_id=pos.id,
                    detail={"reason": "recovered_above_ema200_post_bear"},
                    rationale="bear ended, recovered above EMA200 (post-bear)",
                ),
                None,
            )
        return None, "trail"


class AccumTrailGate(Node):
    """Mermaid A5 — post-bear: -15% trail re-armed at bear end."""

    name = "accum_trail_gate"

    def evaluate(self, ctx, port, propose, pos=None):
        stop = pos.evaluated_stop()
        if stop is not None and pos.last_value <= stop:
            return (
                propose(
                    action="SELL_SHARES",
                    sleeve=Sleeve.ACCUM_SHARE,
                    execute_at="signal_close",
                    position_id=pos.id,
                    detail={"reason": "trailing_stop_post_bear"},
                    rationale=(
                        f"-15% post-bear trail hit: value {pos.last_value:.2f} "
                        f"<= {stop:.2f} (peak re-armed {getattr(pos, 'trail_rearmed_on', None)})"
                    ),
                ),
                None,
            )
        return None, None


def build_accum_exit_tree() -> Node:
    """A1 -> A3 -> A5 as a linear, acyclic chain."""
    return BearStillGate(children={"recovery": AccumRecoveryGate(children={"trail": AccumTrailGate()})})


# ============================================================================
# Exit trees — naked calls (X2/X4)
# ============================================================================


class CallExpiryGate(Node):
    """Mermaid CA1/CA3 — hold to expiry, then settle at intrinsic."""

    name = "call_expiry_gate"

    def evaluate(self, ctx, port, propose, pos=None):
        if pos.expiry is not None and ctx.date >= pos.expiry:
            intrinsic = max(ctx.bar.close - pos.strike, 0.0) if pos.strike else 0.0
            return (
                propose(
                    action="SETTLE_CALL",
                    sleeve=Sleeve.NAKED_CALL,
                    execute_at="signal_close",
                    position_id=pos.id,
                    detail={"intrinsic": intrinsic},
                    rationale=f"call {pos.id} at expiry, settle at intrinsic {intrinsic:.2f}",
                ),
                None,
            )
        return None, None  # hold — no stop, no overlay


def build_call_exit_tree() -> Node:
    """CA1 chain (terminal hold when not expired)."""
    return CallExpiryGate()


# ============================================================================
# Exit trees — CSP program (X5)
# ============================================================================


def _put_liability(port: PortfolioState, pos: Position, ctx: DayContext) -> float:
    """Current buy-back cost of a short put (BS, IV proxy), per position."""
    if pos.strike is None or pos.expiry is None:
        return 0.0
    tau = max((pos.expiry - ctx.date).days, 1) / 365.25
    px = bs_price(ctx.bar.close, pos.strike, 0.0, max(ctx.iv, 1e-4), tau, option_type="put")
    return px * pos.qty


class CspTpGate(Node):
    """Mermaid P1 — liability <= 50% of premium received: buy back (TP +50%)."""

    name = "csp_tp_gate"

    def evaluate(self, ctx, port, propose, pos=None):
        received = getattr(pos, "premium_received", 0.0)
        if pos.take_profit is not None and received > 0:
            liability = _put_liability(port, pos, ctx)
            if liability <= pos.take_profit:
                return (
                    propose(
                        action="BUY_PUT_TP",
                        sleeve=Sleeve.CSP,
                        execute_at="t+1_open",
                        position_id=pos.id,
                        detail={"liability": liability},
                        rationale=(
                            f"CSP take-profit: liability {liability:.2f} <= "
                            f"50% of premium {received:.2f}"
                        ),
                    ),
                    None,
                )
        return None, "expiry"


class CspExpiryGate(Node):
    """Mermaid P3 — expiry: OTM keeps the premium; ITM assigns at the strike."""

    name = "csp_expiry_gate"

    def evaluate(self, ctx, port, propose, pos=None):
        if pos.expiry is not None and ctx.date >= pos.expiry:
            itm = pos.strike is not None and ctx.bar.close < pos.strike
            if itm:
                return (
                    propose(
                        action="ASSIGN_CSP",
                        sleeve=Sleeve.CSP,
                        execute_at="signal_close",
                        position_id=pos.id,
                        detail={"strike": pos.strike, "shares": pos.qty},
                        rationale=(
                            f"CSP ITM at expiry (close {ctx.bar.close:.2f} < "
                            f"strike {pos.strike:.2f}) — assignment at K"
                        ),
                    ),
                    None,
                )
            return (
                propose(
                    action="EXPIRE_CSP",
                    sleeve=Sleeve.CSP,
                    execute_at="signal_close",
                    position_id=pos.id,
                    detail={"premium_received": getattr(pos, "premium_received", 0.0)},
                    rationale="CSP expired OTM — keep premium",
                ),
                None,
            )
        return None, None  # hold, mark daily


def build_csp_exit_tree() -> Node:
    """P1 -> P3 chain (terminal hold before expiry)."""
    return CspTpGate(children={"expiry": CspExpiryGate()})


# ============================================================================
# Exit trees — CC overlay
# ============================================================================


class CcExpiryGate(Node):
    """CC sleeve view of expiry — settles at intrinsic; the roll decision
    is proposed by the owning share position's :class:`CcExpiredGate`."""

    name = "cc_expiry_gate"

    def evaluate(self, ctx, port, propose, pos=None):
        if pos.expiry is not None and ctx.date >= pos.expiry:
            intrinsic = max(ctx.bar.close - pos.strike, 0.0) if pos.strike else 0.0
            return (
                propose(
                    action="SETTLE_CC",
                    sleeve=Sleeve.CC_OVERLAY,
                    execute_at="signal_close",
                    position_id=pos.id,
                    detail={"intrinsic": intrinsic, "underlying_id": pos.underlying_id},
                    rationale=f"CC {pos.id} at expiry, settle at intrinsic {intrinsic:.2f}",
                ),
                None,
            )
        return None, None


def build_cc_exit_tree() -> Node:
    """CC lifecycle (expiry settle only; arming lives on the share tree)."""
    return CcExpiryGate()


# ============================================================================
# Exit trees — assigned shares (P7/P8)
# ============================================================================


class AssignedZGate(Node):
    """Mermaid P8 — assigned shares exit when z >= 0 (back on the line)."""

    name = "assigned_z_gate"

    def evaluate(self, ctx, port, propose, pos=None):
        if ctx.z >= 0.0:
            return (
                propose(
                    action="SELL_SHARES",
                    sleeve=Sleeve.ASSIGNED_SHARE,
                    execute_at="signal_close",
                    position_id=pos.id,
                    detail={"reason": "exited_at_regression_line", "close_cc": True},
                    rationale=f"assigned shares: z={ctx.z:.2f} >= 0 — exited at regression line",
                ),
                None,
            )
        return None, None  # hold + CC overlay (CC is its own position)


def build_assigned_exit_tree() -> Node:
    """P7/P8 chain."""
    return AssignedZGate()


# ============================================================================
# Registry
# ============================================================================

EXIT_TREE_BUILDERS: dict[Sleeve, Callable[[], Node]] = {
    Sleeve.NORMAL_SHARE: build_normal_share_exit_tree,
    Sleeve.ACCUM_SHARE: build_accum_exit_tree,
    Sleeve.NAKED_CALL: build_call_exit_tree,
    Sleeve.CSP: build_csp_exit_tree,
    Sleeve.CC_OVERLAY: build_cc_exit_tree,
    Sleeve.ASSIGNED_SHARE: build_assigned_exit_tree,
}


def build_exit_tree(sleeve: Sleeve) -> Node:
    """The exit tree root for a position sleeve.

    Args:
        sleeve: Position sleeve.

    Returns:
        The tree root node for that sleeve.
    """
    return EXIT_TREE_BUILDERS[sleeve]()