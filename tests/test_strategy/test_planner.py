"""Unit tests for the sleeve planner and RegimeConfig."""

from __future__ import annotations

import numpy as np
import pytest

from src.strategy.etf_regime.planner import RegimeConfig, SleevePlanner
from src.strategy.etf_regime.regime import Regime, RegimeEngine, RegimeState


def _state(z_target: float, line: float = 500.0, sigma: float = 0.01) -> RegimeState:
    """Build a RegimeState at an exact z target.

    Args:
        z_target: Desired z-score.
        line: Regression line price.
        sigma: Residual sigma (log units).

    Returns:
        RegimeState with bands computed from the line/sigma.
    """
    from src.strategy.etf_regime.regime import RegimeEngine as RE

    price = line * float(np.exp(z_target * sigma))
    engine = RE()  # real init (threshold attrs); then set fitted state
    engine._fitted = True
    engine.slope = 0.0003
    engine.sigma = sigma
    engine._log_line_last = float(np.log(line))
    return engine.state(price)


class TestRegimeConfig:
    """Config picklability and defaults."""

    def test_defaults_match_plan(self):
        """Key tunables match the approved plan table."""
        cfg = RegimeConfig()
        assert cfg.window_years == 5.0
        assert cfg.extended_z == 1.5
        assert cfg.tier1_z == -2.0
        assert cfg.tp_fraction == 0.50
        assert cfg.roll_dte == 21
        assert cfg.pcs_width_sigma == 0.5
        assert cfg.pcs_dte_normal == (30, 45)
        assert cfg.leaps_delta == 0.80
        assert cfg.ibs_exhaust == 0.20
        assert cfg.dip_strikes == (-2.0, -2.5)

    def test_pickle_round_trip(self):
        """Config survives pickle (permutation-harness contract)."""
        import pickle

        cfg = RegimeConfig(vrp=0.05, window_years=3.0)
        cfg2 = pickle.loads(pickle.dumps(cfg))
        assert cfg2.vrp == 0.05
        assert cfg2.window_years == 3.0


class TestSleevePlanner:
    """Regime → proposal mapping."""

    def test_normal_regime_put_credit_spread(self):
        """NORMAL proposes one put credit spread with TP/roll notes."""
        proposals = SleevePlanner().plan(_state(-0.5), snapshot=None, rv=0.15, spot=490.0)
        assert len(proposals) == 1
        p = proposals[0]
        assert p.structure == "put_credit_spread"
        assert p.regime is Regime.NORMAL
        assert "take-profit" in p.notes
        assert "no assignment" in p.notes
        assert p.est_premium is not None and p.est_premium > 0
        assert p.width is not None and p.width > 0
        assert p.est_premium < p.width  # credit strictly inside the width
        assert p.max_loss is not None and p.max_loss > 0
        assert p.max_loss == pytest.approx(p.width - p.est_premium)
        assert p.pop is not None and 0 < p.pop < 1
        assert p.pop_profit is not None and p.pop_profit >= p.pop

    def test_spread_strikes_on_the_band_grid(self):
        """Short strike at the -1.5σ band, long strike 0.5σ lower."""
        import math

        proposals = SleevePlanner().plan(_state(-0.5), snapshot=None, rv=0.15, spot=490.0)
        p = proposals[0]
        expected_short = 500.0 * math.exp(-1.5 * 0.01)
        expected_long = 500.0 * math.exp(-2.0 * 0.01)
        # Strike-grid rounding (default $1 increment) moves each leg ≤ $0.5.
        assert p.strike == pytest.approx(expected_short, abs=0.51)
        assert p.long_strike == pytest.approx(expected_long, abs=0.51)
        assert p.long_strike < p.strike

    def test_extended_regime_spread_and_cc(self):
        """EXTENDED proposes a spread plus an optional covered call."""
        proposals = SleevePlanner().plan(_state(2.0), snapshot=None, rv=0.15, spot=520.0)
        structures = {p.structure for p in proposals}
        assert structures == {"put_credit_spread", "covered_call"}

    def test_tier1_dip_spread_and_conditional_deploy(self):
        """TIER1_DIP proposes the -2.0σ spread + conditional cash deploy."""
        proposals = SleevePlanner().plan(_state(-1.7), snapshot=None, rv=0.2, spot=460.0)
        by_structure = {p.structure: p for p in proposals}
        assert set(by_structure) == {"put_credit_spread", "cash_deploy"}
        assert by_structure["cash_deploy"].size_pct == pytest.approx(0.30)
        assert "IBS" in by_structure["cash_deploy"].rationale

    def test_extreme_dislocation_full_program(self):
        """EXTREME proposes spread + LEAPS + two staged cash deploys."""
        proposals = SleevePlanner().plan(_state(-2.5), snapshot=None, rv=0.3, spot=400.0)
        structures = [p.structure for p in proposals]
        assert structures.count("put_credit_spread") == 1
        assert structures.count("leaps") == 1
        assert structures.count("cash_deploy") == 2
        deploys = [p for p in proposals if p.structure == "cash_deploy"]
        assert sum(p.size_pct for p in deploys) == pytest.approx(0.70)
        leaps = next(p for p in proposals if p.structure == "leaps")
        # 0.80Δ deep-ITM call: strike well below spot.
        assert leaps.strike < 400.0
        assert leaps.est_premium is not None and leaps.est_premium > 0

    def test_leaps_strike_solves_delta(self):
        """The LEAPS strike lands near the target delta."""
        from src.backtest.bs import bs_delta

        cfg = RegimeConfig()
        proposals = SleevePlanner(cfg).plan(_state(-2.5), snapshot=None, rv=0.3, spot=400.0)
        leaps = next(p for p in proposals if p.structure == "leaps")
        sigma = 0.3 + cfg.vrp
        d = bs_delta(400.0, leaps.strike, cfg.tbill_rate, sigma, cfg.leaps_min_years, "call")
        assert d == pytest.approx(cfg.leaps_delta, abs=0.02)

    def test_no_spot_no_pricing(self):
        """Without snapshot or spot, premiums stay None (no crash)."""
        proposals = SleevePlanner().plan(_state(-2.5), snapshot=None, rv=None, spot=None)
        assert all(p.est_premium is None for p in proposals if p.structure != "cash_deploy")

    def test_to_dict_serializable(self):
        """Proposals serialize to JSON-friendly dicts."""
        import json

        proposals = SleevePlanner().plan(_state(-0.5), snapshot=None, rv=0.15, spot=490.0)
        s = json.dumps([p.to_dict() for p in proposals])
        assert "put_credit_spread" in s
        assert "long_strike" in s and "max_loss" in s and "pop_profit" in s