"""PositionReconciler: engine expectation vs live RH positions (drift)."""

from __future__ import annotations

from dataclasses import dataclass, field

from src.sandbox.promotion.rh_types import BrokerClient, LivePosition, parse_equity_positions, parse_option_positions


@dataclass
class Reconciliation:
    """Diff between expected (engine) and live positions."""

    expected: dict[str, int] = field(default_factory=dict)  # instrument_key -> qty
    live: dict[str, int] = field(default_factory=dict)
    drift: dict[str, int] = field(default_factory=dict)  # key -> live - expected
    ok: bool = True

    @property
    def drifts(self) -> list[str]:
        return sorted(k for k, v in self.drift.items() if v != 0)


def fetch_live_positions(client: BrokerClient, account_number: str) -> list[LivePosition]:
    """Fresh option + equity positions for an account."""
    out: list[LivePosition] = []
    out += parse_option_positions(client.get_option_positions(account_number, nonzero=True))
    out += parse_equity_positions(client.get_equity_positions(account_number))
    return out


def reconcile(expected: dict[str, int], live: list[LivePosition]) -> Reconciliation:
    """Compare expected qty map against live positions; flag drift."""
    live_map: dict[str, int] = {}
    for p in live:
        live_map[p.instrument_key] = live_map.get(p.instrument_key, 0) + p.qty
    drift = {k: live_map.get(k, 0) - expected.get(k, 0)
             for k in set(expected) | set(live_map)}
    return Reconciliation(expected=dict(expected), live=live_map, drift=drift,
                          ok=all(v == 0 for v in drift.values()))
