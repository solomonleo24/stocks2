"""Regime → engine dispatch registry.

Adding a new regime/engine pairing is one registry entry — no router
logic changes (plan design decision). Unmatched regimes fall through to
an explicit no-op HOLD envelope rather than silently dropping.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from src.sandbox.regime.read import Regime, RegimeRead
from src.sandbox.regime.signal import SignalEnvelope


@dataclass(frozen=True)
class EngineSpec:
    """How the router invokes one engine for its home regime(s).

    Attributes:
        name: Registry key echoed onto the emitted envelope's ``engine``.
        handler: ``(read) -> list[SignalEnvelope]`` callable. For sandbox
            strategies this wraps an adapter around ``Strategy.on_bar``;
            stubs and no-ops are plain functions/callables. Multiple
            regimes may share one spec instance (e.g. DriftRevEngine is
            registered only under DRIFT_UP but could gain others later).
    """

    name: str
    handler: Callable[[RegimeRead], list[SignalEnvelope]]


def no_op_handler(read: RegimeRead) -> list[SignalEnvelope]:
    """Fallback handler: emit a single HOLD envelope with an audit line."""
    return [
        SignalEnvelope(
            ticker=read.ticker,
            regime=read.regime,
            engine="no-op",
            action="HOLD",
            confidence=0.5,
            rationale=(
                f"No engine registered for {read.regime.value}; standing aside "
                f"(close={read.features.close:.2f}, sma200={read.features.sma_200:.2f}, "
                f"trend3m={read.features.trend_3m:+.1%}, off_high_1m={read.features.off_high_1m:+.1%})."
            ),
            as_of=read.features.as_of,
        )
    ]


@dataclass
class Router:
    """Dispatch :class:`RegimeRead`\\s to registered engines by regime.

    Attributes:
        registry: Mapping of home regime → engine spec. Populated at
            construction; immutable afterwards in v1 (swap in place if
            dynamic registration is ever needed).
        fallback: Handler used when no spec covers ``read.regime`` —
            defaults to the explicit no-op HOLD envelope.
    """

    registry: dict[Regime, EngineSpec] = field(default_factory=dict)
    fallback: Callable[[RegimeRead], list[SignalEnvelope]] = no_op_handler

    def route(self, read: RegimeRead) -> list[SignalEnvelope]:
        """Produce envelopes for one classified read.

        Never returns an empty list silently: either an engine's
        envelopes or exactly one fallback HOLD envelope.

        Args:
            read: Classifier output to dispatch on.

        Returns:
            Zero-or-more signal envelopes from the winning engine, or a
            single no-op HOLD envelope when unregistered/unmatched.
        """
        spec = self.registry.get(read.regime)
        if spec is None:
            return self.fallback(read)
        envelopes = spec.handler(read)
        # An engine that legitimately stands aside may return []; we do NOT
        # invent a synthetic envelope for it — but we DO guarantee the router
        # itself never vanishes into nothingness without explanation. If a
        # registered engine returns [], keep its silence (documented behavior).
        return envelopes

    def describe(self) -> str:
        """Human-readable routing table for logs and --help style output."""
        lines = [f"{r.value} -> {s.name}" for r, s in sorted(self.registry.items(), key=lambda kv: kv[0].value)]
        return "; ".join(lines) if lines else "(empty registry)"


def build_default_router(extra_specs: dict[Regime, EngineSpec] | None = None) -> Router:
    """Assemble the v1 default registry.

    DriftRevEngine registers under DRIFT_UP via an adapter; PULLBACK /
    BEAR / SIDEWAYS get named stub specs until real strategies land.
    Callers can override any entry through ``extra_specs`` (used by tests
    to inject fakes without touching production code paths).

    Args:
        extra_specs: Optional overrides/additions merged over defaults.

    Returns:
        A ready-to-use :class:`Router`.
    """
    from src.sandbox.regime.stubs import make_stub_spec

    specs: dict[Regime, EngineSpec] = {}
    # Lazy-import drift adapter here to avoid pulling sandbox engine deps at
    # module import time for consumers that only want classification.
    from src.sandbox.regime.drift_adapter import make_drift_spec

    specs[Regime.DRIFT_UP] = make_drift_spec()
    specs[Regime.PULLBACK] = make_stub_spec(Regime.PULLBACK)
    specs[Regime.BEAR] = make_stub_spec(Regime.BEAR)
    specs[Regime.SIDEWAYS] = make_stub_spec(Regime.SIDEWAYS)

    if extra_specs:
        specs.update(extra_specs)
    return Router(registry=specs)