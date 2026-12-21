"""Committee ensemble — combine multiple sensors into one signal.

The :class:`Action` vocabulary is signed by design ("signals from
multiple strategies can be combined numerically — averaged, thresholded
at zero"). This strategy is that combination: fit N member strategies on
the same window, average their signed actions (weighted), and emit a
committee signal only when a quorum agrees:

- ``score ≥ buy_threshold``  → BUY
- ``score ≤ sell_threshold`` → SELL
- otherwise                  → HOLD

Members with opposite views cancel (trend + reversion disagreement →
flat), which is exactly the multi-regime discipline the trade desk wants
from a portfolio of jr analysts.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from src.signals.base import Action, BaseStrategy
from src.technical.dataclass import Technical


class EnsembleStrategy(BaseStrategy):
    """Weighted committee of member strategies.

    Args:
        members: List of ``(cls, params, weight)`` tuples. ``cls`` must
            be an importable strategy class (picklable for the
            permutation harness); ``params`` a plain dict; ``weight`` a
            float (default 1.0 per member when a 2-tuple is given).
        buy_threshold: Minimum mean signed action to fire BUY (e.g. 0.5
            = a majority of unit-weight members bullish).
        sell_threshold: Maximum mean signed action to fire SELL.
    """

    def __init__(
        self,
        members: list,
        buy_threshold: float = 0.5,
        sell_threshold: float = -0.5,
    ) -> None:
        normalized = []
        for m in members:
            if len(m) == 2:
                cls, params = m
                weight = 1.0
            else:
                cls, params, weight = m
            normalized.append((cls, dict(params), float(weight)))
        self.members = normalized
        self.buy_threshold = float(buy_threshold)
        self.sell_threshold = float(sell_threshold)
        self._subs: list = []
        self._fitted: list[bool] = []

    @property
    def strategy_id(self) -> str:
        names = "+".join(cls.__name__ for cls, _, _ in self.members)
        return f"ensemble({names})"

    @property
    def required_lookback_years(self) -> float | None:
        reqs = []
        for cls, params, _ in self.members:
            inst = cls(**params)
            r = inst.required_lookback_years
            if r is not None:
                reqs.append(r)
        return max(reqs) if reqs else None

    def fit(self, technical: Technical) -> None:
        if not self._subs:
            self._subs = [cls(**params) for cls, params, _ in self.members]
            self._fitted = [False] * len(self._subs)

        any_fit = False
        for i, sub in enumerate(self._subs):
            try:
                sub.fit(technical)
                self._fitted[i] = True
                any_fit = True
            except ValueError:
                # Member still warming up — excluded from the vote.
                self._fitted[i] = False

        if not any_fit:
            raise ValueError("no ensemble member has enough data to fit")

    def predict(self, price: float) -> Action:
        if not self._subs:
            raise RuntimeError("EnsembleStrategy.fit() not called")

        total_weight = 0.0
        score = 0.0
        for sub, fitted, (_, _, weight) in zip(
            self._subs, self._fitted, self.members
        ):
            if not fitted:
                continue
            try:
                action = sub.predict(price)
            except RuntimeError:
                continue
            score += weight * int(action)
            total_weight += weight

        if total_weight == 0.0:
            raise RuntimeError("no ensemble member fitted")

        mean = score / total_weight
        if mean >= self.buy_threshold:
            return Action.BUY
        if mean <= self.sell_threshold:
            return Action.SELL
        return Action.HOLD