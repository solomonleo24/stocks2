"""Mover-rank filter for LEAPS entry — sorts the universe by move size.

Replaces the old hard "spike" gate (v1.1) with a ranking approach (v1.2):
instead of excluding tickers in the top N movers, we rank the whole
universe by |% move| across Day / 3M / 52W and surface a combined
"start rank" — rank 1 = biggest mover overall = start analysis here
(they are the most dislocated and most likely to be in deep regime
dip territory).

Rationale: with a screened universe of ~30 names, a top-N exclusion
gate filters out everything trivially. Ranking tells us WHERE to start
instead of WHO to skip.
"""

from dataclasses import dataclass
from typing import Optional

import pandas as pd
import yfinance as yf


@dataclass
class MoverRank:
    """Per-ticker mover ranking across timeframes.

    Attributes:
        ticker: Symbol.
        day_change: Fraction change over the latest session.
        m3_change: Fraction change over ~63 trading days.
        w52_change: Fraction change over the full 1y window.
        day_rank: Rank by |day change| (1 = biggest mover).
        m3_rank: Rank by |3M change|.
        w52_rank: Rank by |52W change|.
        avg_rank: Mean of the three ranks (lower = bigger combined mover).
        start_rank: Rank by avg_rank (1 = start here).
    """

    ticker: str
    day_change: float
    m3_change: float
    w52_change: float
    day_rank: int
    m3_rank: int
    w52_rank: int
    avg_rank: float
    start_rank: int


def get_movers(universe: list[str]) -> pd.DataFrame:
    """Fetch 1y history for the universe and compute per-timeframe moves.

    Args:
        universe: List of tickers.

    Returns:
        DataFrame indexed by ticker with columns day_change, m3_change,
        w52_change (fractions, not percentages).
    """
    data: dict[str, dict[str, float]] = {}
    for ticker in universe:
        try:
            hist = yf.download(ticker, period="1y", interval="1d", progress=False)
            if hist.empty or len(hist) < 2:
                continue

            close = hist["Close"]
            if close.ndim > 1:
                close = close.iloc[:, 0]  # MultiIndex columns from yfinance

            current_price = float(close.iloc[-1])

            day_change = 0.0
            if len(close) >= 2:
                prev_close = float(close.iloc[-2])
                day_change = (current_price - prev_close) / prev_close

            m3_change = 0.0
            if len(close) >= 63:
                price_3m = float(close.iloc[-63])
                m3_change = (current_price - price_3m) / price_3m

            price_52w = float(close.iloc[0])
            w52_change = (current_price - price_52w) / price_52w

            data[ticker] = {
                "day_change": day_change,
                "m3_change": m3_change,
                "w52_change": w52_change,
            }
        except Exception as e:
            print(f"Error fetching {ticker}: {e}")
            continue

    return pd.DataFrame.from_dict(data, orient="index")


def rank_movers(universe: list[str]) -> list[MoverRank]:
    """Rank the universe by biggest moves — biggest mover first.

    Ranks are computed WITHIN the provided universe by absolute move,
    independently per timeframe. The combined ``avg_rank`` is the mean
    of the three per-timeframe ranks; ``start_rank`` sorts the universe
    by avg_rank so rank 1 is the biggest combined mover — the natural
    starting point for regime / LEAPS analysis (most dislocated names).

    Args:
        universe: List of tickers to rank.

    Returns:
        List of MoverRank sorted by start_rank ascending
        (biggest combined mover first).
    """
    df = get_movers(universe)
    if df.empty:
        return []

    df["day_rank"] = df["day_change"].abs().rank(ascending=False, method="min").astype(int)
    df["m3_rank"] = df["m3_change"].abs().rank(ascending=False, method="min").astype(int)
    df["w52_rank"] = df["w52_change"].abs().rank(ascending=False, method="min").astype(int)
    df["avg_rank"] = df[["day_rank", "m3_rank", "w52_rank"]].mean(axis=1)
    df["start_rank"] = df["avg_rank"].rank(ascending=True, method="min").astype(int)

    results: list[MoverRank] = []
    for ticker, row in df.iterrows():
        results.append(
            MoverRank(
                ticker=str(ticker),
                day_change=float(row["day_change"]),
                m3_change=float(row["m3_change"]),
                w52_change=float(row["w52_change"]),
                day_rank=int(row["day_rank"]),
                m3_rank=int(row["m3_rank"]),
                w52_rank=int(row["w52_rank"]),
                avg_rank=float(row["avg_rank"]),
                start_rank=int(row["start_rank"]),
            )
        )

    results.sort(key=lambda r: r.start_rank)
    return results