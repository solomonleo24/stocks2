"""Tests for the Pre-Gate screeners (beaten_value, squeeze_stabilize,
insider_cluster, credit_stress) — synthetic price windows + fixture
enrichment, no network."""

from __future__ import annotations

import dataclasses
from datetime import date

import pytest

from src.openinsider.aggregate import InsiderClusterStats
from src.screening.enrich import EnrichmentMetrics
from src.screening.models import Candidate, PriceWindow, UniverseEntry
from src.screening.screeners import beaten_value, credit_stress, insider_cluster, squeeze_stabilize


def _window(closes, highs=None, lows=None, volumes=None, n_days=None) -> PriceWindow:
    n = n_days or len(closes)
    closes = list(closes) + [closes[-1]] * (n - len(closes)) if n_days else closes
    return PriceWindow(
        ticker="TEST",
        dates=[f"d{i}" for i in range(len(closes))],
        closes=closes,
        highs=highs or closes,
        lows=lows or closes,
        volumes=volumes or [1_000_000] * len(closes),
    )


def _candidate(
    closes,
    highs=None,
    lows=None,
    volumes=None,
    n_days=None,
    market_cap=1e9,
    enrichment=None,
) -> Candidate:
    return Candidate(
        entry=UniverseEntry(ticker="TEST", market_cap=market_cap),
        prices=_window(closes, highs, lows, volumes, n_days),
        enrichment=enrichment or {},
    )


# ----------------------------------------------------------------------
# beaten_value
# ----------------------------------------------------------------------

def _value_candidate(market_cap=1e9, **enrich_kwargs) -> Candidate:
    closes = [100.0] * 1099 + [40.0]
    highs = [100.0] * 1100
    enrichment = {"valuation": EnrichmentMetrics(ticker="TEST", **enrich_kwargs)}
    return _candidate(
        closes, highs=highs, n_days=1100, market_cap=market_cap,
        enrichment=enrichment,
        volumes=[200_000] * 1100,  # 40 * 200k = $8M/day dollar vol
    )


def test_beaten_value_passes() -> None:
    c = _value_candidate(ev_ebitda=5.0)
    results = beaten_value.screen([c])
    assert results[0].passed
    assert "EV/EBITDA" in results[0].reason
    assert results[0].metrics["pct_off_5y_high"] == pytest.approx(60.0)


def test_beaten_value_too_expensive_fails() -> None:
    c = _value_candidate(ev_ebitda=20.0, pb=3.0, ps_ttm=5.0)
    results = beaten_value.screen([c])
    assert not results[0].passed
    assert "no_cheap_multiple" in results[0].failures


def test_beaten_value_no_valuation_data_fails() -> None:
    c = _candidate([100.0] * 1099 + [40.0], highs=[100.0] * 1100, n_days=1100)
    results = beaten_value.screen([c])
    assert not results[0].passed
    assert "no_valuation_data" in results[0].failures


def test_beaten_value_mcap_band() -> None:
    big = _value_candidate(ev_ebitda=5.0, market_cap=2e10)
    assert "mcap_out_of_band" in beaten_value.screen([big])[0].failures


def test_beaten_value_insufficient_drop() -> None:
    closes = [100.0] * 1099 + [80.0]
    c = _candidate(
        closes, highs=[100.0] * 1100, n_days=1100,
        enrichment={"valuation": EnrichmentMetrics(ticker="TEST", pb=0.9)},
    )
    assert "drop<35%" in beaten_value.screen([c])[0].failures


def test_beaten_value_ranks_cheapest_first() -> None:
    cheap = dataclasses.replace(
        _value_candidate(pb=0.5), entry=UniverseEntry(ticker="CHEAP", market_cap=1e9))
    dear = dataclasses.replace(
        _value_candidate(pb=1.1), entry=UniverseEntry(ticker="DEAR", market_cap=1e9))
    results = beaten_value.screen([dear, cheap])
    passed = [r for r in results if r.passed]
    assert [r.ticker for r in passed] == ["CHEAP", "DEAR"]


# ----------------------------------------------------------------------
# squeeze_stabilize
# ----------------------------------------------------------------------

def _squeeze_candidate(si=12.0, off_low_pct=20.0, ret30=None) -> Candidate:
    closes = [50.0] * 250 + [60.0 + off_low_pct / 2]
    lows = [50.0] * 251
    highs = [120.0] * 251
    if ret30 is not None:
        closes = [50.0] * 220 + [50.0] * 30 + [50.0 * (1 + ret30 / 100)]
    enrichment = {"valuation": EnrichmentMetrics(ticker="TEST", short_pct_float=si)}
    return _candidate(closes, highs=highs, lows=lows, n_days=251, enrichment=enrichment)


def test_squeeze_passes_off_low() -> None:
    results = squeeze_stabilize.screen([_squeeze_candidate()])
    assert results[0].passed
    assert "off 52w low" in results[0].reason


def test_squeeze_passes_positive_return() -> None:
    c = _squeeze_candidate(off_low_pct=-5.0, ret30=8.0)
    results = squeeze_stabilize.screen([c])
    assert results[0].passed
    assert "30d" in results[0].reason


def test_squeeze_falling_knife_fails() -> None:
    closes = [60.0] * 220 + [52.0] * 31  # down 13% over 30d, near lows
    lows = [50.0] * 251
    c = Candidate(
        entry=UniverseEntry(ticker="TEST", market_cap=1e9),
        prices=PriceWindow(
            ticker="TEST", dates=[f"d{i}" for i in range(251)],
            closes=closes, highs=[120.0] * 251, lows=lows,
            volumes=[1_000_000] * 251,
        ),
        enrichment={"valuation": EnrichmentMetrics(ticker="TEST", short_pct_float=12.0)},
    )
    results = squeeze_stabilize.screen([c])
    assert not results[0].passed
    assert "not_stabilizing" in results[0].failures


def test_squeeze_low_si_fails_and_no_data() -> None:
    low_si = _squeeze_candidate(si=3.0)
    assert "si<8%" in squeeze_stabilize.screen([low_si])[0].failures
    no_data = dataclasses.replace(_squeeze_candidate(), enrichment={})
    assert "no_si_data" in squeeze_stabilize.screen([no_data])[0].failures


def test_squeeze_ranks_si_desc() -> None:
    a = _squeeze_candidate(si=20.0)
    b = dataclasses.replace(
        _squeeze_candidate(si=9.0), entry=UniverseEntry(ticker="BBB", market_cap=1e9))
    results = squeeze_stabilize.screen([b, a])
    passed = [r for r in results if r.passed]
    assert passed[0].ticker == "TEST"


# ----------------------------------------------------------------------
# insider_cluster
# ----------------------------------------------------------------------

def _insider_candidate(buyers=3, usd=50_000, execs=0, cluster=False) -> Candidate:
    closes = [100.0] * 251 + [70.0]  # 30% off high
    highs = [100.0] * 252
    stats = InsiderClusterStats(
        ticker="TEST", buyer_count=buyers, trade_count=buyers,
        aggregate_usd=usd, exec_buy_count=execs, cluster=cluster,
        first_buy=date(2025, 1, 1), last_buy=date(2025, 2, 1),
    )
    return _candidate(closes, highs=highs, n_days=252,
                      enrichment={"insider": stats})


def test_insider_passes_via_buyers() -> None:
    results = insider_cluster.screen([_insider_candidate(buyers=3, usd=10_000)])
    assert results[0].passed
    assert "3 insider buyers" in results[0].reason
    assert results[0].metrics["insider_buy_usd_60d"] == 10_000


def test_insider_passes_via_dollars() -> None:
    results = insider_cluster.screen([_insider_candidate(buyers=1, usd=300_000)])
    assert results[0].passed


def test_insider_no_conviction_fails() -> None:
    results = insider_cluster.screen([_insider_candidate(buyers=1, usd=50_000)])
    assert not results[0].passed
    assert any(f.startswith("no_conviction") for f in results[0].failures)


def test_insider_not_beaten_down_fails() -> None:
    c = dataclasses.replace(_insider_candidate(buyers=4, usd=500_000), prices=PriceWindow(
        ticker="TEST", dates=[f"d{i}" for i in range(252)],
        closes=[100.0] * 252, highs=[100.0] * 252, lows=[99.0] * 252,
        volumes=[1_000_000] * 252,
    ))
    assert "drop<15%" in insider_cluster.screen([c])[0].failures


def test_insider_no_data_fails() -> None:
    c = dataclasses.replace(_insider_candidate(), enrichment={})
    assert "no_insider_data" in insider_cluster.screen([c])[0].failures


def test_insider_ranks_exec_first() -> None:
    with_exec = _insider_candidate(buyers=2, usd=250_000, execs=1)
    plain = dataclasses.replace(
        _insider_candidate(buyers=4, usd=500_000),
        entry=UniverseEntry(ticker="PLAIN", market_cap=None))
    results = insider_cluster.screen([plain, with_exec])
    passed = [r for r in results if r.passed]
    assert passed[0].ticker == "TEST"  # exec buy outranks bigger cluster


# ----------------------------------------------------------------------
# credit_stress
# ----------------------------------------------------------------------

def _credit_candidate(nd_ebitda=5.0, ocf=1e8, drop_pct=50.0, **overrides) -> Candidate:
    last = 100.0 * (1 - drop_pct / 100)
    closes = [100.0] * 251 + [last]
    highs = [100.0] * 252
    kwargs = dict(
        ticker="TEST", total_debt=5e9, cash=1e9, ebitda_ttm=1e9,
        operating_cash_flow=ocf,
    )
    kwargs.update(overrides)
    enrichment = {"valuation": EnrichmentMetrics(**kwargs)}
    return _candidate(closes, highs=highs, n_days=252, enrichment=enrichment)


def test_credit_passes_with_ocf() -> None:
    results = credit_stress.screen([_credit_candidate()])
    assert results[0].passed
    assert "OCF+" in results[0].reason
    assert results[0].metrics["net_debt_ebitda"] == pytest.approx(4.0)


def test_credit_passes_stable_gm_not_ocf() -> None:
    c = _credit_candidate(ocf=-5e7, gross_margin_ttm=30.0, gross_margin_annual=31.0)
    results = credit_stress.screen([c])
    assert results[0].passed
    assert "stable GM" in results[0].reason


def test_credit_unstable_gm_negative_ocf_fails() -> None:
    c = _credit_candidate(ocf=-5e7, gross_margin_ttm=30.0, gross_margin_annual=15.0)
    assert "no_survival_cue" in credit_stress.screen([c])[0].failures


def test_credit_low_leverage_fails() -> None:
    c = dataclasses.replace(_credit_candidate(), enrichment={"valuation": EnrichmentMetrics(
        ticker="TEST", total_debt=1.5e9, cash=1e9, ebitda_ttm=1e9,
        operating_cash_flow=1e8,
    )})
    assert "nd_ebitda<3x" in credit_stress.screen([c])[0].failures


def test_credit_missing_debt_data_fails() -> None:
    c = dataclasses.replace(
        _credit_candidate(), enrichment={"valuation": EnrichmentMetrics(ticker="TEST")})
    assert "no_debt_data" in credit_stress.screen([c])[0].failures


def test_credit_not_beaten_down_fails() -> None:
    c = _credit_candidate(drop_pct=10.0)
    assert "drop<40%" in credit_stress.screen([c])[0].failures


def test_credit_ranks_most_levered_first() -> None:
    a = _credit_candidate()  # 4x
    b = dataclasses.replace(_credit_candidate(), enrichment={"valuation": EnrichmentMetrics(
        ticker="TEST", total_debt=9e9, cash=1e9, ebitda_ttm=1e9,
        operating_cash_flow=1e8,
    )}, entry=UniverseEntry(ticker="BBB", market_cap=1e9))
    results = credit_stress.screen([a, b])
    passed = [r for r in results if r.passed]
    assert passed[0].ticker == "BBB"