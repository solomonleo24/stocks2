"""No-op stub engines for the three regimes without real strategies yet.

Each stub implements the :class:`~src.sandbox.strategies.base.Strategy`
shape minimally (params dict + ``on_bar(ctx)`` contract spirit) so that
swapping in a real strategy later touches only this module's spec factory.
v1 emits HOLD envelopes with an audit rationale; no orders are produced.
"""

from __future__ import annotations

from src.sandbox.regime.read import Regime, RegimeRead
from src.sandbox.regime.router import EngineSpec
from src.sandbox.regime.signal import SignalEnvelope

_RATIONALE = {
    Regime.PULLBACK: "Pullback regime active — dip-entry engine not implemented (stub); standing aside.",
    Regime.BEAR: "Bear regime active — hedge/flat engine not implemented (stub); standing aside.",
    Regime.SIDEWAYS: "Sideways regime active — mean-reversion/range engine not implemented (stub); standing aside.",
}


def make_stub_handler(regime: Regime):
    """Build the handler closure for one stubbed regime.

    Args:
        regime: The home regime of this stub.

    Returns:
        ``(read) -> [SignalEnvelope]`` callable emitting a single HOLD.
    """

    def _handler(read: RegimeRead) -> list[SignalEnvelope]:
        return [
            SignalEnvelope(
                ticker=read.ticker,
                regime=regime,
                engine=f"stub:{regime.value}",
                action="HOLD",
                confidence=0.5,
                rationale=_RATIONALE[regime],
                as_of=read.features.as_of,
            )
        ]

    return _handler


def make_stub_spec(regime: Regime) -> EngineSpec:
    """Create an :class:`EngineSpec` for a stubbed regime.

    Args:
        regime: Home regime; must be PULLBACK, BEAR or SIDEWAYS in v1.

    Returns:
        Registry-ready spec named ``stub:<regime>``.
    """
    return EngineSpec(name=f"stub:{regime.value}", handler=make_stub_handler(regime))