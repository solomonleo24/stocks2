"""The ordered rule table — single source of truth for regime logic.

Rules are evaluated top-down; first match wins. No engine-specific
knowledge lives here (plan design decision).

1. BEAR      close < SMA200 AND (trend_3m < 0 OR drawdown >= bear threshold)
2. PULLBACK  close > SMA200 AND off_high_1m <= -pullback drop threshold
3. DRIFT_UP  close > SMA200 AND trend_3m >= +positive-trend threshold
4. SIDEWAYS  everything else
"""

from __future__ import annotations

import math

from src.sandbox.regime.config import RegimeConfig
from src.sandbox.regime.read import Regime, RegimeRead


class RegimeClassifier:
    """Classify one :class:`RegimeFeatures` snapshot into a :class:`Regime`.

    Stateless and pure — the same features always yield the same read.
    All thresholds come from a :class:`RegimeConfig`; nothing is inline.
    """

    def __init__(self, config: RegimeConfig | None = None) -> None:
        """Bind configuration.

        Args:
            config: Thresholds/windows; defaults when omitted.
        """
        self.config = config or RegimeConfig()

    @staticmethod
    def _defined(*values: float) -> bool:
        """True when none of ``values`` is NaN."""
        return all(math.isfinite(v) for v in values)

    def decide(self, features) -> Regime:
        """Apply the ordered rule table to one feature snapshot.

        All rows fed here must have finite features; warmup rows with NaN
        windows are the caller's responsibility to skip (see
        :meth:`classify_frame`).

        Args:
            features: A :class:`~src.sandbox.regime.features.RegimeFeatures`
                or anything attribute-shaped with the same five fields.

        Returns:
            The winning regime per the precedence table.
        """
        cfg = self.config

        above_ma = features.close > features.sma_200
        below_ma = features.close < features.sma_200  # exact-equal → neither; falls to SIDEWAYS
        negative_trend = features.trend_3m < 0.0

        # Rule 1 — BEAR.
        if below_ma and (negative_trend or abs(features.drawdown) >= cfg.bear_drawdown_pct):
            regime = Regime.BEAR

        # Rule 2 — PULLBACK (sharp drop from the 1-month high while above MA).
        elif above_ma and features.off_high_1m <= cfg.pullback_drop_pct:
            regime = Regime.PULLBACK

        # Rule 3 — DRIFT_UP (clearly positive trend while above MA).
        elif above_ma and features.trend_3m >= cfg.trend_min_pct:
            regime = Regime.DRIFT_UP

        # Rule 4 — SIDEWAYS.
        else:
            regime = Regime.SIDEWAYS

        return regime

    def classify(self, ticker: str, features) -> RegimeRead:
        """Classify one feature snapshot into an auditable read.

        Args:
            ticker: Symbol identifier echoed onto the read.
            features: A :class:`~src.sandbox.regime.features.RegimeFeatures`.

        Returns:
            The winning :class:`RegimeRead`, including the inputs for audit.

        Raises:
            ValueError: When any required feature is non-finite — callers
                should refuse classification instead of emitting noise
                (the CLI enforces this via ``min_bars``).
        """
        if not self._defined(
            features.close, features.sma_200, features.trend_3m, features.off_high_1m, features.drawdown
        ):
            raise ValueError(
                f"{ticker}: incomplete features {features.model_dump()} "
                "(insufficient history?)"
            )
        from src.sandbox.regime.features import RegimeFeatures as _RF  # local: type only

        typed = features if isinstance(features, _RF) else _RF(**dict(features))
        return RegimeRead(ticker=ticker, regime=self.decide(typed), features=typed)

    def classify_frame(self, ticker: str, feature_df) -> dict[object, Regime]:
        """Label every row of a :meth:`~FeatureCalculator.compute_series` frame.

        Rows with NaN windows (warmup) map to no entry — never guessed.

        Args:
            ticker: Symbol identifier for the reads (audit only; labels
                are keyed by bar date here).
            feature_df: Output frame of ``compute_series``.

        Returns:
            Mapping of bar date → winning regime for labelled rows only.
        """
        import math

        import pandas as pd

        from src.sandbox.regime.features import RegimeFeatures

        labels: dict[object, Regime] = {}
        for idx, row in feature_df.iterrows():
            vals = (
                row.get("close"), row.get("sma_200"), row.get("trend_3m"),
                row.get("off_high_1m"), row.get("drawdown"),
            )
            if not all(math.isfinite(float(v)) for v in vals):
                continue
            feats = RegimeFeatures(
                close=float(vals[0]), sma_200=float(vals[1]), trend_3m=float(vals[2]),
                off_high_1m=float(vals[3]), drawdown=float(vals[4]),
                as_of=pd.Timestamp(idx).date(), bars_used=0,
            )
            labels[pd.Timestamp(idx).date()] = self.decide(feats)
        del ticker  # echoed onto single-bar reads; frame keys carry the dates
        return labels