"""The output contract between engines and consumers."""

from __future__ import annotations

from datetime import date as date_type

from pydantic import BaseModel

from src.sandbox.regime.read import Regime


class SignalEnvelope(BaseModel):
    """One signal produced for one ticker/day by a routed engine.

    Attributes:
        ticker: Symbol classified/routed.
        regime: Regime the router dispatched on.
        engine: Registered engine name that produced this envelope
            (``"drift"``, ``"stub:pullback"``, or ``"no-op"``).
        action: Recommended action string; stubs emit ``HOLD``. Real
            strategies later may emit richer actions with strike/DTE
            payloads via an optional ``payload`` dict.
        confidence: Classifier confidence proxy in [0, 1]; stubs use 0.5.
        rationale: Human-readable audit line citing the winning rule's
            feature values.
        as_of: Date of the bar the read describes.
        payload: Optional structured extras (e.g. sleeve proposals from a
            real engine). Kept free-form so the envelope stays stable.
    """

    ticker: str
    regime: Regime
    engine: str
    action: str = "HOLD"
    confidence: float = 0.5
    rationale: str = ""
    as_of: date_type | None = None
    payload: dict | None = None