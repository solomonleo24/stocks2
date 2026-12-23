"""Options-chain derived statistics for the Technical object.

Reads the most recent stored option-chain snapshot (from
:mod:`src.ingest.options` / the ``option_chains`` SQLite table) and
exposes the small set of derived values the ETF-regime workflow needs:
spot, ATM implied volatility, a ~30-DTE implied volatility read, and the
per-expiration chain frames for strike selection.

Advisory-grade only — no pricing model lives here; Black-Scholes lives
in :mod:`src.backtest.bs` so both the planner and the backtester share
one implementation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

import pandas as pd

# Strikes within this fraction of spot count as "at the money".
ATM_TOLERANCE = 0.02
# Expirations within this many days of the 30-DTE target qualify for iv30.
IV30_WINDOW_DAYS = 10


@dataclass
class OptionsSnapshot:
    """Derived stats from the latest stored option-chain snapshot.

    Attributes:
        ticker: Underlying ticker.
        as_of: ISO timestamp of the stored chain snapshot.
        spot: Underlying spot at snapshot time (None if unavailable).
        atm_iv: Mean implied vol of call/put strikes bracketing spot.
        iv30: Mean IV of near-the-money strikes at the expiration
            closest to 30 calendar days out (None if no chain qualifies).
        expirations: Expiration dates (YYYY-MM-DD) present in the chain,
            sorted.
        expirations_dte: Calendar days to each expiration from the
            snapshot timestamp, aligned with ``expirations``.
        chains: Per-expiration DataFrames (calls + puts stacked, with an
            ``option_type`` column) for strike selection.
    """

    ticker: str
    as_of: str
    spot: Optional[float] = None
    atm_iv: Optional[float] = None
    iv30: Optional[float] = None
    expirations: list[str] = field(default_factory=list)
    expirations_dte: list[float] = field(default_factory=list)
    chains: dict[str, pd.DataFrame] = field(default_factory=dict)

    @classmethod
    def from_storage(
        cls,
        storage: "OptionsStorage",  # type: ignore[name-defined]
        ticker: str,
        spot_fallback: Optional[float] = None,
    ) -> "OptionsSnapshot":
        """Build a snapshot from the latest stored chain for a ticker.

        Args:
            storage: OptionsStorage with stored chains.
            ticker: Underlying ticker symbol.
            spot_fallback: Spot price to use when the stored chain rows
                carry no spot (Yahoo ``info.currentPrice`` is sometimes
                missing at fetch time).

        Returns:
            Populated :class:`OptionsSnapshot`.

        Raises:
            ValueError: If the ticker has no stored option chains.
        """
        from src.ingest.options import OptionsStorage  # noqa: F401 (typing)

        frame = storage.load_latest_snapshot(ticker)
        if frame is None or frame.empty:
            raise ValueError(f"No stored option chains for ticker '{ticker}'")

        spot_vals = frame["spot"].dropna()
        spot = float(spot_vals.iloc[-1]) if len(spot_vals) else spot_fallback
        as_of = str(frame["snapshot_ts"].iloc[-1])

        chains = {
            exp: grp.reset_index(drop=True)
            for exp, grp in frame.groupby("expiration")
        }
        expirations = sorted(chains)
        dtes = [_dte_from(as_of, exp) for exp in expirations]

        return cls(
            ticker=ticker.upper(),
            as_of=as_of,
            spot=spot,
            atm_iv=_atm_iv(frame, spot),
            iv30=_iv_near_dte(chains, dtes, spot, target_dte=30.0),
            expirations=expirations,
            expirations_dte=dtes,
            chains=chains,
        )

    def nearest_expiration(self, target_dte: float, tolerance: float = 10.0) -> Optional[str]:
        """Return the expiration closest to a target DTE.

        Args:
            target_dte: Desired calendar days to expiry.
            tolerance: Max calendar-day distance from the target to
                qualify (default 10).

        Returns:
            Expiration date string (YYYY-MM-DD), or None if no
            unexpired expiration is within the tolerance.
        """
        best: Optional[str] = None
        best_dist = float(tolerance)
        for exp, dte in zip(self.expirations, self.expirations_dte):
            if dte < 0:
                continue
            dist = abs(dte - target_dte)
            if dist <= best_dist:
                best_dist = dist
                best = exp
        return best

    def chain_for(self, expiration: str) -> Optional[pd.DataFrame]:
        """Return the stored chain frame for an expiration, or None."""
        return self.chains.get(expiration)


def _dte_from(snapshot_ts: str, expiration: str) -> float:
    """Calendar days from the snapshot timestamp to an expiration date."""
    try:
        snap = datetime.fromisoformat(snapshot_ts)
        if snap.tzinfo is None:
            snap = snap.replace(tzinfo=timezone.utc)
        exp = datetime.strptime(expiration, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        return (exp - snap).total_seconds() / 86400.0
    except ValueError:
        return -1.0


def _atm_iv(frame: pd.DataFrame, spot: Optional[float]) -> Optional[float]:
    """Mean IV of the strikes closest to spot (call and put averaged)."""
    if spot is None or spot <= 0:
        return None
    near = frame[
        (frame["strike"] > 0)
        & (frame["strike"].between(spot * (1 - ATM_TOLERANCE), spot * (1 + ATM_TOLERANCE)))
        & frame["implied_volatility"].notna()
    ]
    if near.empty:
        return None
    return float(near["implied_volatility"].mean())


def _iv_near_dte(
    chains: dict[str, pd.DataFrame],
    dtes: list[float],
    spot: Optional[float],
    target_dte: float = 30.0,
) -> Optional[float]:
    """Mean near-the-money IV at the expiration closest to target DTE."""
    if spot is None or spot <= 0 or not chains:
        return None
    best_exp: Optional[str] = None
    best_dist = float(IV30_WINDOW_DAYS)
    for exp, dte in zip(chains, dtes):
        if dte < 0:
            continue
        dist = abs(dte - target_dte)
        if dist <= best_dist:
            best_dist = dist
            best_exp = exp
    if best_exp is None:
        return None
    frame = chains[best_exp]
    near = frame[
        (frame["strike"] > 0)
        & (frame["strike"].between(spot * (1 - ATM_TOLERANCE), spot * (1 + ATM_TOLERANCE)))
        & frame["implied_volatility"].notna()
    ]
    if near.empty:
        return None
    return float(near["implied_volatility"].mean())


__all__ = ["OptionsSnapshot"]