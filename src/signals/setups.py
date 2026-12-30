"""Unified setup-class specs for momentum/reversion long/short candidate trades.

The label machinery (:mod:`src.signals.labels`) is direction-agnostic once it
receives a per-bar trade direction; WHAT qualifies as a candidate row was
previously split between ``labels.select_signal_rows`` (long dip only) and
``ml_momentum.selection`` (long continuation, frozen ±1.5). This module puts
all four classes behind one declarable spec so selection logic lives in a
single place:

==================  =====  ===========================  ==========================
class               dir    stretch (last N bars)        trigger at signal bar t
==================  =====  ===========================  ==========================
mom_long            +1     max(z_20, N) > +threshold   close_t > prior day high
mom_short           -1     min(z_20, N) < -threshold   close_t < prior day low
rev_buy             +1     min(z_20, N) < -threshold   close_t > prior day high
rev_short           -1     max(z_20, N) > +threshold   close_t < prior day low
==================  =====  ===========================  ==========================

Each spec reduces to {direction, z_col, threshold, lookback_days=N, side}:
"the z-score spent time beyond its threshold on the required side within
the trailing window AND today's close triggered against the prior day's
range edge". Recency semantics match legacy ``select_signal_rows`` exactly;
the momentum thresholds default tighter (±0.5 vs ∓1.5) per the unified plan
(``.agents/plans/unified_setup_labels_plan.md``, decision D1).
History: bumped to ±1.0 and then REVERTED back to ±0.5 on 2026-12-30 after the
q60 head-to-head comparison showed no gain at 1σ (see DEFAULT_SETUPS note).

Criteria are evaluated with information through close of t only — the same
causality contract as every feature builder here. The label geometry then
looks forward by design downstream in ``build_labels(directions=...)``.

No dedupe across classes: one ticker-day may legitimately produce both a
momentum and a reversion candidate after whipsaw around equilibrium
(decision D3); overlap suppression stays a per-setup-timeline concern in
``dataset.build_dataset(setups=[...])``.

Usage::

    from src.signals.setups import DEFAULT_SETUPS, select_setup_rows

    sel = select_setup_rows(df)                     # all four classes
    ds  = build_dataset(ticker="SPY", setups=[DEFAULT_SETUPS["rev_buy"]])
"""

from __future__ import annotations

import dataclasses
from typing import Optional

import numpy as np
import pandas as pd


@dataclasses.dataclass(frozen=True)
class SetupSpec:
    """Declarable definition of one setup class's candidate-trade criteria.

    Attributes:
        name: Unique identifier used as the ``setup_class`` value on dataset
            rows (e.g. "mom_long").
        direction: Trade direction — +1 long, -1 short. Labels mirror their
            barrier geometry accordingly.
        z_col: Feature column holding the stretch score (default "z_20").
        threshold: Absolute cutoff for the stretch condition; compared with
            sign according to ``side``.
        lookback_days: N bars over which "stretched somewhere recently" is
            evaluated via rolling-max/min (legacy dip-rule semantics).
        side: Which side of zero counts as stretched — "above" pairs with a
            positive trigger bar (up), "below" with a down trigger... except
            reversion shorts invert deliberately: see each spec below.
        trigger_side: Direction of the confirmation bar at t — "up" means
            close_t above prior day's high, "down" below prior day's low.

    How ``side`` interacts with ``direction`` differs by family, which is why
    all four combinations appear in DEFAULT_SETUPS:
      * momentum bets WITH recent movement: stretched above (+θ, +0.5 per D1) AND up trigger
        → mom_long; stretched below (−θ) AND down trigger → mom_short;
      * reversion bets AGAINST it: stretched below (−θ) BUT up-trigger reclaim
        → rev_buy; stretched above (+θ) BUT down-trigger failure → rev_short.
    ``direction`` therefore equals sign(z-side) for momenta and its negation
    for reversions — captured explicitly per spec, never inferred.
    """

    name: str
    direction: int                    # +1 long / -1 short
    threshold: float                  # absolute; sign implied by side/threshold usage
    lookback_days: int = 5
    z_col: str = "z_20"
    side: str = "above"               # which equilibrium side was stretched ("above"|"below")
    trigger_side: str = "up"          # confirmation bar direction at t ("up"|"down")

    def __post_init__(self) -> None:
        if self.direction not in (1, -1):
            raise ValueError(f"{self.name}: direction must be +1 or -1, got {self.direction}")
        if self.side not in ("above", "below"):
            raise ValueError(f"{self.name}: side must be 'above' or 'below', got {self.side!r}")
        if self.trigger_side not in ("up", "down"):
            raise ValueError(f"{self.name}: trigger_side must be 'up'|'down', got {self.trigger_side!r}")
        if self.threshold <= 0:
            raise ValueError(f"{self.name}: threshold is an absolute magnitude and must be > 0")
        if self.lookback_days < 1:
            raise ValueError(f"{self.name}: lookback_days must be >= 1")

    @property
    def signed_threshold(self) -> float:
        """Threshold signed by ``side`` — the value z must cross to stretch."""
        return self.threshold if self.side == "above" else -self.threshold


#: Four-class default set: momentum legs per unified plan decision D1 (±0.5,
#: recency N=5); reversion legs loosened from D1's ∓1.5 to ∓1.0 per request
#: (2027 change: reversion sigma threshold set to -1 sigma). Provenance note:
#: a same-day 2026-12-30 experiment bumped mom to ±1.0 and then reverted after
#: the q60 head-to-head comparison notebook showed no edge at 1σ.
DEFAULT_SETUPS: dict[str, SetupSpec] = {
    spec.name: spec for spec in (
        SetupSpec(name="mom_long", direction=+1, threshold=0.5, side="above", trigger_side="up"),
        SetupSpec(name="mom_short", direction=-1, threshold=0.5, side="below", trigger_side="down"),
        SetupSpec(name="rev_buy", direction=+1, threshold=1.0, side="below", trigger_side="up"),
        SetupSpec(name="rev_short", direction=-1, threshold=1.0, side="above", trigger_side="down"),
    )
}


def evaluate_setup(
    ohlcv: pd.DataFrame,
    features: Optional[pd.DataFrame],
    spec: SetupSpec,
) -> tuple[pd.Series, pd.Series]:
    """Evaluate one spec's two criteria on bars ≤ t.

    Args:
        ohlcv: Daily bars with canonical Open/High/Low/Close columns (any
            casing accepted via normalization), indexed by date oldest-first.
        features: Feature frame containing ``spec.z_col`` (e.g. from
            ``feature_frame``); its index must cover ``ohlcv.index``. May be
            None when the spec uses no feature column — currently none do, so
            passing None raises KeyError instead of silently misfiring.
        spec: The setup definition to apply.

    Returns:
        Tuple ``(stretched, triggered)`` of boolean Series aligned to
        ``ohlcv.index``. Warmup bars where z is NaN never satisfy either leg
        (they cannot qualify as signals). Trigger comparisons are computed on
        shifted prior-day High/Low, so bar t only ever sees data through t-1.

    Raises:
        KeyError: If ``features`` lacks ``spec.z_col`` (or was omitted while
            needed).
    """
    df = _normalize(ohlcv)
    if features is None:
        raise KeyError(f"setup {spec.name!r} needs a feature frame for {spec.z_col!r}")
    if spec.z_col not in features.columns:
        raise KeyError(f"features have no {spec.z_col!r}; got columns starting {[c for c in list(features)[:8]]}")

    z = pd.Series(features[spec.z_col].to_numpy(dtype=float), index=df.index)

    # Stretch-with-recency: rolling max/min across the lookback implements
    # "was stretched past the threshold somewhere within the last N bars".
    window = int(spec.lookback_days)
    rolled = z.rolling(window, min_periods=window).max() if spec.side == "above" \
        else z.rolling(window, min_periods=window).min()
    stretched = ((rolled > spec.signed_threshold) if spec.side == "above"
                 else (rolled < spec.signed_threshold)) & rolled.notna()

    # Trigger bar at t vs prior day's range edge (strict inequality; equal to
    # yesterday's high does NOT trigger — matches legacy selector behavior).
    c, ph, pl = df["Close"], df["High"].shift(1), df["Low"].shift(1)
    triggered = (c > ph) if spec.trigger_side == "up" else (c < pl)

    return stretched.fillna(False), triggered.fillna(False)


def select_setup_rows(
    ohlcv: pd.DataFrame,
    features: Optional[pd.DataFrame] = None,
    setups: Optional[list[SetupSpec]] = None,
) -> pd.DataFrame:
    """Select candidate signal rows for every requested setup class.

    Applies each spec's criteria pair ANDed together and emits one row per
    qualifying (signal-date, setup-class) pair. Multiple classes may qualify
    on the same date after whipsaw around equilibrium — intentional per D3.

    Args:
        ohlcv: Daily bars with canonical OHLC columns (case-insensitive names
            accepted), indexed by date oldest-first.
        features: Feature frame supplying z-columns for stretching tests. Omit
            to build it internally from ``ohlcv`` via feature_frame when the
            selected specs need one (all default specs do); pass your own to
            reuse precomputed features or add market_close context first.
        setups: Specs to evaluate; defaults to all four in DEFAULT_SETUPS.

    Returns:
        DataFrame indexed by signal timestamp carrying ``setup_class`` (str)
        and ``direction`` (int ±1) columns, sorted chronologically then by
        class name. Empty result (not an exception) when no bar qualifies —
        callers decide whether that is fatal.

    Raises:
        KeyError: Unknown/missing feature column required by any selected spec.
    """
    if setups is None:
        setups = list(DEFAULT_SETUPS.values())
    elif isinstance(setups, SetupSpec):
        setups = [setups]
    if len(setups) == 0:
        raise ValueError("setups list is empty")

    df = _normalize(ohlcv)                       # OHLC-only view for criteria math
    feats = features
    if feats is None:
        # Build internally from the CALLER's frame (keeps Volume etc.); the
        # normalized OHLC-only projection above would fail feature_frame's
        # volume requirement.
        from src.signals import feature_frame
        feats = feature_frame(pd.DataFrame(ohlcv).sort_index())
    else:
        missing = sorted({s.z_col for s in setups} - set(feats.columns))
        if missing:
            raise KeyError(f"feature frame lacks {missing}; got columns starting {list(feats)[:8]}")

    parts: list[pd.DataFrame] = []
    for spec in setups:
        stretched, triggered = evaluate_setup(df, feats, spec)
        hits = df.index[stretched & triggered]
        if len(hits):
            part = pd.DataFrame({
                "setup_class": spec.name,
                "direction": int(spec.direction),
            }, index=hits)
            parts.append(part)

    # Force the flattened key to 'signal_date' regardless of whatever name the
    # source bar index carries (yfinance labels its DatetimeIndex "Date").
    out = (pd.concat(parts).sort_index()
           if parts else pd.DataFrame(columns=["setup_class", "direction"]))
    out.index.name = None                       # reset_index -> "index" column
    out = out.reset_index().rename(columns={"index": "signal_date"})
    return out


def direction_map(selection: pd.DataFrame, bar_index: pd.DatetimeIndex) -> pd.Series:
    """Expand a selection table into the per-bar +1/-1 direction series labels need.

    Multiple classes may share one signal date; because momentum/reversion and
    short/long pairs can conflict on the same bar by design (D3, no dedupe),
    this raises rather than silently picking a winner when opposing directions
    coexist at a single timestamp — callers must resolve ambiguity upstream.

    Args:
        selection: Output frame of :func:`select_setup_rows` (must carry
            ``signal_date`` and ``direction`` columns).
        bar_index: Full sorted DatetimeIndex of the source bars; every
            selected date must exist in it exactly once.

    Returns:
        Float64 Series (+1/-1) aligned to ``bar_index``, **NaN** for unselected
        bars (unlabelable rows downstream — deliberately not 0, which labels
        reject as an invalid direction). Suitable as the ``directions``
        argument of :func:`~src.signals.labels.build_labels`.

    Raises:
        KeyError: A selected timestamp is absent from ``bar_index``.
        ValueError: Opposing directions claimed the same bar.
    """
    out = pd.Series(np.nan, index=pd.DatetimeIndex(bar_index), dtype=float)
    if selection.empty:
        return out

    grouped = (selection.assign(signal_date=pd.to_datetime(selection["signal_date"]))
               .groupby("signal_date")["direction"].agg(set))
    conflicting = {ts: vals for ts, vals in grouped.items() if len(vals) > 1}
    if conflicting:
        sample = next(iter(conflicting.items()))
        raise ValueError(
            f"opposing setup classes fired on the same bar(s): first example {sample[0].date()} "
            f"claims directions {sorted(sample[1])}; resolve upstream before labeling"
        )

    unknown = set(grouped.index) - set(out.index)
    if unknown:
        raise KeyError(f"selected timestamps not found in bar_index: {sorted(map(str, unknown))[:5]}...")

    for ts, dirs in grouped.items():
        out.loc[ts] = float(next(iter(dirs)))
    return out


def _normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Map arbitrary-cased column names to canonical OHLCV and sort ascending."""
    lower = {str(c).lower(): c for c in df.columns}
    renames = {}
    for want in ("open", "high", "low", "close"):
        if want not in lower:
            raise KeyError(f"missing required column {want!r}; got {list(df.columns)}")
        renames[lower[want]] = want.capitalize()
    cols = [renames[lower[w]] for w in ("open", "high", "low", "close")]
    out = df.rename(columns=renames)[cols].copy()
    out.index = pd.DatetimeIndex(out.index)
    return out.sort_index()


__all__ = ["SetupSpec", "DEFAULT_SETUPS", "evaluate_setup", "select_setup_rows", "direction_map"]