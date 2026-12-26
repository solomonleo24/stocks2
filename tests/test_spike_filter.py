"""Tests for the mover-rank filter (v1.2)."""

import pandas as pd

from src.filters.spike_filter import spike_filter
from src.filters.spike_filter.spike_filter import MoverRank, rank_movers


FAKE_DATA = {
    # ticker: (day_change, m3_change, w52_change) as fractions
    "AAA": (0.05, -0.30, 0.80),   # big day, big m3, biggest 52W -> #1 overall
    "BBB": (-0.04, 0.20, -0.10),  # big day (neg), moderate
    "CCC": (0.001, 0.01, 0.02),   # stable
    "DDD": (-0.002, -0.01, -0.03),# stable
}


def _fake_get_movers(universe):
    rows = {
        t: {
            "day_change": v[0],
            "m3_change": v[1],
            "w52_change": v[2],
        }
        for t, v in FAKE_DATA.items()
        if t in universe
    }
    return pd.DataFrame.from_dict(rows, orient="index")


def test_rank_movers_orders_biggest_first(monkeypatch):
    monkeypatch.setattr(spike_filter, "get_movers", _fake_get_movers)

    results = rank_movers(list(FAKE_DATA))

    assert len(results) == 4
    assert all(isinstance(r, MoverRank) for r in results)

    # AAA has the largest absolute moves overall -> start_rank 1
    assert results[0].ticker == "AAA"
    assert results[0].start_rank == 1
    # CCC is the most stable -> last
    assert results[-1].start_rank == 4

    # start_rank order is ascending by construction
    ranks = [r.start_rank for r in results]
    assert ranks == sorted(ranks)


def test_rank_movers_individual_timeframe_ranks(monkeypatch):
    monkeypatch.setattr(spike_filter, "get_movers", _fake_get_movers)

    by_ticker = {r.ticker: r for r in rank_movers(list(FAKE_DATA))}

    # Biggest 52W mover: AAA (+0.80)
    assert by_ticker["AAA"].w52_rank == 1
    # Biggest day mover (abs): AAA (+0.05) vs BBB (-0.04) -> AAA
    assert by_ticker["AAA"].day_rank == 1
    assert by_ticker["BBB"].day_rank == 2
    # CCC's moves are the smallest in all timeframes
    assert by_ticker["CCC"].day_rank == 3 or by_ticker["CCC"].day_rank == 4


def test_rank_movers_empty_universe(monkeypatch):
    monkeypatch.setattr(
        spike_filter, "get_movers", lambda universe: pd.DataFrame()
    )
    assert rank_movers(["NOPE"]) == []