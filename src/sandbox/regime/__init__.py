"""Daily-close regime filter — price data → regime → engine → signal.

See ``.agents/plans/regime_filter_plan.md`` for the approved design.
"""

from src.sandbox.regime.classifier import RegimeClassifier
from src.sandbox.regime.config import RegimeConfig
from src.sandbox.regime.features import FeatureCalculator, RegimeFeatures
from src.sandbox.regime.read import RegimeRead
from src.sandbox.regime.router import EngineSpec, Router, build_default_router
from src.sandbox.regime.signal import SignalEnvelope

__all__ = [
    "EngineSpec",
    "FeatureCalculator",
    "NoOpEngine",
    "RegimeClassifier",
    "RegimeConfig",
    "RegimeFeatures",
    "RegimeRead",
    "RouteResult",
    "Router",
    "SignalEnvelope",
]