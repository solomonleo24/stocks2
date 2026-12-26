"""Sandbox promotion: validated strategy -> live Robinhood flow.

Single trade-handling engine: strategies stay unmodified; this package
translates their ``Order`` output into RH orders, audits proposals, and
reconciles positions. Dry-run by default; RH in-app approval is the
sole approval gate (fail-closed guard verifies it is on).
"""

from src.sandbox.promotion.manifest import PromotionManifest
from src.sandbox.promotion.proposal import PromotionProposal
from src.sandbox.promotion.rh_types import RHOrder, RHLeg, BrokerClient

__all__ = ["PromotionManifest", "PromotionProposal", "RHOrder", "RHLeg", "BrokerClient"]
