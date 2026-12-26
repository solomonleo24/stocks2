"""Permutation testing: shuffled-return walks preserve the return multiset."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from src.sandbox.analysis.permutation import (
    run_permutation_test,
    shuffle_returns,
    shuffled_market,
)
from src.sandbox.engine.broker import BrokerConfig
from src.sandbox.engine.harness import SandboxConfig
from src.sandbox.strategies.buy_hold import BuyHoldStrategy
from src.sandbox.tests.conftest import business_days, make_market


def _frame(closes: list[float]) -> pd.DataFrame:
    days = business_days(date(2024, 1, 1), len(closes))
    rows = [
        {"Date": d, "Open": c, "High": c, "Low": c, "Close": c,
         "Volume": 1_000_000.0, "Dividends": 0.0, "Stock Splits": 0.0}
        for d, c in zip(days, closes)
    ]
    return pd.DataFrame(rows).set_index("Date")


def test_shuffle_preserves_start_and_return_multiset() -> None:
    frame = _frame([100.0, 102.0, 99.0, 105.0, 103.0, 110.0])
    out = shuffle_returns(frame, np.random.default_rng(1))
    assert out["Close"].iloc[0] == 100.0
    orig = np.sort(np.log(frame["Close"].to_numpy()[1:] / frame["Close"].to_numpy()[:-1]))
    new = np.sort(np.log(out["Close"].to_numpy()[1:] / out["Close"].to_numpy()[:-1]))
    np.testing.assert_allclose(orig, new)
    # OHLC rescaled consistently with Close.
    assert (out["High"] / out["Close"]).equals(pd.Series([1.0] * 6, index=out.index))


def test_shuffle_is_deterministic_for_seed() -> None:
    frame = _frame([100.0, 101.0, 99.0, 103.0, 102.0])
    a = shuffle_returns(frame, np.random.default_rng(7))
    b = shuffle_returns(frame, np.random.default_rng(7))
    pd.testing.assert_frame_equal(a, b)


def test_permutation_test_runs_and_reports_p_value() -> None:
    days = business_days(date(2024, 1, 1), 60)
    closes = [100.0 * (1.002 ** i) for i in range(60)]
    market = make_market(
        list(zip(days, closes)), start=days[0], end=days[-1], symbol="TEST"
    )

    def config_factory(start, end):  # noqa: ANN001
        return SandboxConfig(
            symbol="TEST", start=start, end=end, initial_cash=100_000.0,
            market=market, broker=BrokerConfig(),
        )

    result = run_permutation_test(
        lambda p: BuyHoldStrategy(p), config_factory,
        days[0], days[-1], n=3, seed=42, market=market,
    )
    assert result.n == 3 and len(result.rows) == 3
    assert all(r.metrics is not None for r in result.rows)
    assert 0.0 <= result.p_value <= 1.0
    assert result.baseline.n_trades >= 0
    # Shuffled markets keep the same window and symbol.
    perm_market = shuffled_market(market, np.random.default_rng(0))
    assert perm_market.symbol == "TEST" and perm_market.start == days[0]
