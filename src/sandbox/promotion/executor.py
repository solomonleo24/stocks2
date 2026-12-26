"""Executor: review -> place -> capture approval -> poll to terminal.

Dry-run by default (review only, no place_*). Fail-closed guard: abort
placement unless get_trade_approval_setting(human_must_approve_trades)
is true AND account is agentic_allowed (decision 2/3, Q3).
Transport retries reuse the SAME ref_id; terminal rejections are never
auto-retried (Q7). Polling is injectable (sleep/poll_fn) for tests.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

from src.sandbox.promotion.rh_types import BrokerClient, RHOrder
from src.sandbox.promotion.store import PromotionStore

TERMINAL_APPROVAL_STATES = {"APPROVAL_STATE_APPROVED", "APPROVAL_STATE_DECLINED",
                            "APPROVAL_STATE_EXPIRED", "APPROVAL_STATE_AUTO_APPROVED"}
TERMINAL_ORDER_STATES = {"filled", "partially_filled", "rejected", "cancelled", "failed", "voided"}
MAX_TRANSPORT_RETRIES = 3


class GuardError(RuntimeError):
    """Fail-closed pre-flight guard tripped."""


@dataclass
class ExecutionResult:
    """Outcome of one order attempt."""

    ref_id: str
    state: str  # reviewed | placed | approval_pending | terminal | rejected | error
    approval_id: str | None = None
    order_id: str | None = None
    detail: str = ""
    review: dict = field(default_factory=dict)


def _dig(data: dict, *keys: str) -> object:
    cur: object = data
    for k in keys:
        if not isinstance(cur, dict):
            return None
        cur = cur.get(k)
    return cur


class Executor:
    """Places RHOrders via a BrokerClient, polling approvals to terminal."""

    def __init__(self, client: BrokerClient, store: PromotionStore,
                 account_number: str = "", execute: bool = False,
                 poll_interval: float = 5.0, poll_timeout: float = 3600.0,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        self._client = client
        self._store = store
        self._account = account_number
        self._execute = execute
        self._poll_interval = poll_interval
        self._poll_timeout = poll_timeout
        self._sleep = sleep

    # ------------------------------------------------------------------
    def preflight(self) -> None:
        """Fail closed unless approval gate is on and account is agentic."""
        accounts = self._client.get_accounts()
        accts = accounts.get("accounts") or []
        if not accts:
            raise GuardError("no accounts returned by get_accounts")
        acct = accts[0]
        if not self._account:
            self._account = acct.get("account_number", "")
        if not acct.get("agentic_allowed"):
            raise GuardError("account is not agentic_allowed")
        setting = self._client.get_trade_approval_setting(self._account)
        if not setting.get("human_must_approve_trades"):
            raise GuardError("human_must_approve_trades is false — refusing to place")

    # ------------------------------------------------------------------
    def execute_order(self, order: RHOrder, manifest_hash: str = "") -> ExecutionResult:
        """Review (always); place only when execute=True and guard passes."""
        try:
            review = self._review(order)
        except Exception as exc:  # noqa: BLE001 - skip + log, continue batch (Q7)
            self._store.audit("review_error", manifest_hash=manifest_hash, tag=order.tag, detail=str(exc))
            return ExecutionResult(order.ref_id, "error", detail=f"review: {exc}")
        if not self._execute:
            self._store.audit("dry_run_reviewed", manifest_hash=manifest_hash, tag=order.tag)
            return ExecutionResult(order.ref_id, "reviewed", review=review)
        try:
            self.preflight()
        except GuardError as exc:
            self._store.audit("guard_blocked", manifest_hash=manifest_hash, tag=order.tag, detail=str(exc))
            return ExecutionResult(order.ref_id, "error", detail=str(exc), review=review)
        return self._place_and_poll(order, manifest_hash, review)

    # ------------------------------------------------------------------
    def _review(self, order: RHOrder) -> dict:
        if order.is_equity:
            return self._client.review_equity_order(
                symbol=order.symbol, side=order.side, quantity=order.quantity,
                type=order.type, price=order.price, time_in_force=order.time_in_force,
                ref_id=order.ref_id, account_number=self._account or None)
        return self._client.review_option_order(
            legs=[{"option_id": l.option_id, "side": l.side,
                   "position_effect": l.position_effect, "ratio_quantity": l.ratio_quantity}
                  for l in order.legs],
            quantity=order.quantity, price=order.price, direction=order.direction,
            type=order.type, time_in_force=order.time_in_force,
            ref_id=order.ref_id, account_number=self._account or None)

    def _place(self, order: RHOrder) -> dict:
        for attempt in range(MAX_TRANSPORT_RETRIES):
            try:
                if order.is_equity:
                    return self._client.place_equity_order(
                        symbol=order.symbol, side=order.side, quantity=order.quantity,
                        type=order.type, price=order.price, time_in_force=order.time_in_force,
                        ref_id=order.ref_id, account_number=self._account or None)
                return self._client.place_option_order(
                    legs=[{"option_id": l.option_id, "side": l.side,
                           "position_effect": l.position_effect, "ratio_quantity": l.ratio_quantity}
                          for l in order.legs],
                    quantity=order.quantity, price=order.price, direction=order.direction,
                    type=order.type, time_in_force=order.time_in_force,
                    ref_id=order.ref_id, account_number=self._account or None)
            except Exception:  # transient transport: retry with SAME ref_id
                if attempt == MAX_TRANSPORT_RETRIES - 1:
                    raise
        raise RuntimeError("unreachable")

    def _place_and_poll(self, order: RHOrder, manifest_hash: str, review: dict) -> ExecutionResult:
        try:
            placed = self._place(order)
        except Exception as exc:  # noqa: BLE001
            self._store.audit("place_error", manifest_hash=manifest_hash, tag=order.tag, detail=str(exc))
            return ExecutionResult(order.ref_id, "error", detail=f"place: {exc}", review=review)
        data = placed.get("data") or {}
        approval_id = data.get("approval_id") or _dig(data, "approval", "id")
        order_obj = data.get("order") or {}
        order_id = order_obj.get("id") if isinstance(order_obj, dict) else None
        state = "approval_pending" if approval_id else (order_obj.get("state") if isinstance(order_obj, dict) else "placed")
        self._store.record_ledger(order.ref_id, manifest_hash=manifest_hash, tag=order.tag,
                                  approval_id=approval_id, order_id=order_id, state=state, payload=data)
        if not approval_id:
            return ExecutionResult(order.ref_id, "placed", order_id=order_id, review=review)
        return self._poll(order, manifest_hash, approval_id, order_id, review)

    def _poll(self, order: RHOrder, manifest_hash: str, approval_id: str,
              order_id: str | None, review: dict) -> ExecutionResult:
        waited = 0.0
        while waited <= self._poll_timeout:
            try:
                approvals = self._client.get_trade_approvals(approval_ids=[approval_id])
            except Exception as exc:  # noqa: BLE001
                self._store.audit("poll_error", manifest_hash=manifest_hash, tag=order.tag, detail=str(exc))
                return ExecutionResult(order.ref_id, "error", approval_id=approval_id,
                                       order_id=order_id, detail=str(exc), review=review)
            for ap in approvals.get("approvals") or []:
                if ap.get("approval_id") == approval_id or ap.get("id") == approval_id:
                    st = ap.get("state") or ap.get("approval_state") or ""
                    if st in TERMINAL_APPROVAL_STATES:
                        final_order = ap.get("order") or {}
                        oid = final_order.get("id") if isinstance(final_order, dict) else order_id
                        self._store.record_ledger(order.ref_id, manifest_hash=manifest_hash, tag=order.tag,
                                                  approval_id=approval_id, order_id=oid, state=st)
                        return ExecutionResult(order.ref_id, "terminal", approval_id=approval_id,
                                               order_id=oid, detail=st, review=review)
            self._sleep(self._poll_interval)
            waited += self._poll_interval
        self._store.audit("poll_timeout", manifest_hash=manifest_hash, tag=order.tag,
                          detail=f"approval {approval_id} still pending after {self._poll_timeout}s")
        return ExecutionResult(order.ref_id, "approval_pending", approval_id=approval_id,
                               order_id=order_id, detail="poll timeout", review=review)
