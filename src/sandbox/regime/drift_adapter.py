"""Adapter registering DriftRevEngine under the DRIFT_UP home regime.

Per plan decision #4, DriftRevEngine is one of the regime engines without
any change to its own code: when this adapter fires it delegates to a full
sandbox run (the only path that can produce real orders), then packages
the outcome as SignalEnvelope(s). The engine's internal z-score banding
still drives sleeve selection unchanged — the outer gate decides *whether*
it runs at all.

v1 keeps delegation lazy and explicit: ``--execute-drift`` style flags are
future work; today the adapter reports the routing decision plus a
no-trade HOLD envelope unless called with a prepared sandbox Context. This
avoids silently starting long backtests from inside a lightweight CLI read.
"""

from __future__ import annotations

from typing import Callable

from src.sandbox.regime.read import Regime, RegimeRead
from src.sandbox.regime.router import EngineSpec
from src.sandbox.regime.signal import SignalEnvelope


def make_drift_handler(runner: Callable[[RegimeRead], list[SignalEnvelope]] | None = None):
    """Build the DRIFT_UP handler closure.

    Args:
        runner: Optional injection point used by tests. When omitted, the
            default v1 behavior emits an advisory HOLD envelope explaining
            that DriftRevEngine is registered but not executed inline from
            this CLI path yet (run it via ``python -m src.sandbox.run
            --strategy drift`` or wire execution through the promotion CLI).

    Returns:
        ``(read) -> [SignalEnvelope]`` callable.
    """
    if runner is not None:

        def _handler(read: RegimeRead) -> list[SignalEnvelope]:
            return runner(read)

        return _handler

    def _default(read: RegimeRead) -> list[SignalEnvelope]:
        f = read.features
        rationale = (
            "Drift up regime — DriftRevEngine is the registered engine; "
            "this lightweight path does not execute orders inline. "
            f"Run `python -m src.sandbox.promote --tickers {read.ticker} --strategy drift` "
            "(dry-run) for sleeve proposals, or a full sandbox run for backtests."
        )
        return [
            SignalEnvelope(
                ticker=read.ticker,
                regime=Regime.DRIFT_UP,
                engine="drift",
                action="HOLD",
                confidence=0.5,
                rationale=rationale,
                as_of=f.as_of,
            )
        ]

    return _default


def make_drift_spec(runner: Callable[[RegimeRead], list[SignalEnvelope]] | None = None) -> EngineSpec:
    """Create an :class:`EngineSpec` wiring DriftRevEngine into the router.

    Args:
        runner: Optional handler override (tests). Production default
            emits the advisory envelope above.

    Returns:
        Registry-ready spec named ``"drift"`` under Regime.DRIFT_UP.
    """
    return EngineSpec(name="drift", handler=make_drift_handler(runner))