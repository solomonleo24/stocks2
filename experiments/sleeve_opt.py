"""Sleeve-level strategy optimization harness (exit rules / sizing / regime routing).

Orthogonal to the signal-model hunt in ``experiments/momentum_hunt.py`` etc.: that track
optimizes WHICH rows fire; this one optimizes WHAT THE ENGINE DOES with them — entries,
exits (take-profit / trailing stop / horizon timeout), position sizing, and which leg is
allowed to fire under which SPY market regime. Built for the drift-up + sideways edge ask
(2027 session); ledger lives in ``.agents/notes/strategy_optimization_loop.md``.

Conventions inherited from ``scripts/backtest_ml_verdict.py`` / ``signal_backtest_sharpe.ipynb``:
  * entry at SIGNAL-DAY close, fractional shares, inverse-vol cap min(TARGET_VOL/rv63_ann, 1)
    of equity-at-entry while cash remains;
  * NEW here: ONE position at a time per sleeve (no pyramiding), exits evaluated at closes:
      - tp_pct        : liquidate when close >= entry_close * (1 + tp_pct)
      - trail_pct     : liquidate when close <= peak_since_entry * (1 - trail_pct)
      - timeout_bars  : liquidate after N trading days in position (label-horizon exit)
    first rule met wins on the bar; a new signal may re-enter any later flat bar.
  * window-end positions are marked-to-market into the curve AND closed for trade stats.

Sharpe convention: sqrt(252)-annualized daily simple returns of the equity curve, computed
over ALL window bars (flat days contribute ~0 return and dilute toward zero — this is the
"capital efficiency" read). Regime tables additionally report same-regime-day buy-and-hold
reference Sharpes so legs are judged against what holding would have done ON THOSE DAYS.
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / ".agents" / "cache"
TEST_START = pd.Timestamp("2024-01-01")
CASH0 = 100_000.0
RV_WINDOW = 63


# --------------------------------------------------------------------------- prices / regimes

def _naive_series(s: pd.Series) -> pd.Series:
    idx = pd.DatetimeIndex(pd.to_datetime(s.index))
    out = s.copy()
    out.index = idx.tz_localize(None) if idx.tz is not None else idx
    return out.sort_index()


def load_prices(tickers: list[str]) -> dict[str, pd.Series]:
    """Cached daily closes for universe + SPY; TSLA via cached fetch (else raises)."""
    from experiments.multi_panel import PANEL_CACHE

    blob = pickle.loads(PANEL_CACHE.read_bytes())["prices"]
    prices = {str(k).upper(): _naive_series(v) for k, v in blob.items()}
    bench = pickle.loads((CACHE_DIR / "benchmarks.pkl").read_bytes()).get("series", {})
    for k, v in bench.items():
        prices.setdefault(str(k).upper(), _naive_series(v))
    missing = [t for t in tickers if t not in prices]
    if any(t != "TSLA" for t in missing):
        raise KeyError(f"no cached series and no auto-fetch path for {missing}")
    tsla_cache = CACHE_DIR / "tsla_daily.pkl"
    if "TSLA" in tickers and "TSLA" not in prices:
        if not tsla_cache.exists():
            raise FileNotFoundError("run signal_backtest_sharpe.ipynb once to create the TSLA cache")
        prices["TSLA"] = _naive_series(pickle.loads(tsla_cache.read_bytes()))
    return prices


def regime_by_date() -> dict:
    """SPY market-regime label per calendar date (src.sandbox.regime, production config)."""
    from src.sandbox.regime.classifier import RegimeClassifier
    from src.sandbox.regime.config import RegimeConfig
    from src.sandbox.regime.features import FeatureCalculator

    cfg = RegimeConfig()
    spy_bars = pickle.loads((CACHE_DIR / "spy_ohlcv_momentum_regime.pkl").read_bytes())
    feat_df = FeatureCalculator(cfg).compute_series(spy_bars)
    clf = RegimeClassifier(cfg)
    return {pd.Timestamp(d).date(): str(r.value)
            for d, r in clf.classify_frame("SPY", feat_df).items()}


REG_ORDER = ["drift_up", "sideways", "pullback", "bear"]


# --------------------------------------------------------------------------- exit policy / sizing

@dataclass(frozen=True)
class ExitPolicy:
    tp_pct: float | None = None          # take-profit as fraction above entry close
    trail_pct: float | None = None       # trailing stop below post-entry peak close
    timeout_bars: int | None = None      # force-exit after N trading days in position
    name: str = "hold_through"

    def is_hold(self) -> bool:
        return self.tp_pct is None and self.trail_pct is None and self.timeout_bars is None


@dataclass(frozen=True)
class SizingPolicy:
    target_vol: float = 0.20             # inverse-vol cap: min(target/rv63_ann, 1) of equity
    confidence_scale: bool = False       # multiply size by P(+1) score when provided
    cash_buffer: float = 1.0             # fraction of cash deployable per entry
    rv_window: int = RV_WINDOW


@dataclass(frozen=True)
class EVSizing:
    """Expected-value-driven position multiplier (additive to inverse-vol scale).

    mult(ev) = clip(((max(ev - floor, 0)) / span) ** gamma, lo_cap, hi_cap) when ev_enabled,
               else base_mult for below-threshold signals. ``floor``/``span`` are typically OOF
    EV quantiles so the mapping is calibrated on TRAIN rows only; gamma >= 1 convexifies toward
    high-conviction names while keeping a non-zero base allocation.
    """
    enabled: bool = True
    floor: float = 0.0                   # EV at/below which the multiplier collapses to base_mult
    span: float = 0.05                   # EV range mapped onto [base_mult .. hi_cap] after power
    gamma: float = 2.0                   # convexity exponent applied to the normalized EV
    base_mult: float = 0.35              # multiplier for signals at/below floor
    hi_cap: float = 1.0                  # maximum size fraction of equity-at-entry (vol cap still applies)
    lo_cap: float = 0.05                 # numerical floor so tiny-EV fires keep symbolic exposure


def replay_sleeve(win_px: pd.Series, entries: Iterable[pd.Timestamp],
                  exits: ExitPolicy = ExitPolicy(), sizing: SizingPolicy = SizingPolicy(),
                  scores: dict[pd.Timestamp, float] | None = None,
                  initial_cash: float = CASH0,
                  exits_by_date: dict[int, ExitPolicy] | None = None,
                  ev_map: dict[int, float] | None = None,
                  ev_sizing: EVSizing | None = None):
    """One sleeve over a window's daily closes. Returns (equity_curve, trades DataFrame).

    ``entries`` may repeat dates (deduped); ``scores`` optionally maps date->P(+1) for
    confidence-scaled sizing. Exits execute at the trigger bar's CLOSE; re-entry allowed on
    any later signal bar while flat. End-of-window: mark-to-market curve keeps open position,
    trade ledger force-closes at final close (flagged ``forced=True``).
    """
    px = win_px.sort_index()
    idx = px.index.astype("datetime64[ns]")
    closes = px.to_numpy(float)
    log_ret = np.log(px / px.shift(1)).to_numpy(float)
    rv = pd.Series(log_ret).rolling(sizing.rv_window, min_periods=sizing.rv_window) \
        .std().mul(np.sqrt(252)).to_numpy(float)

    DAY_NS = 86_400_000_000_000                       # ns per day; midnight Timestamps divide exactly
    def _day_key(ts) -> int:
        return pd.Timestamp(ts).normalize().value // DAY_NS

    entry_set: set[int] = {_day_key(d) for d in entries}
    score_at: dict[int, float] = {_day_key(k): float(v) for k, v in (scores or {}).items()}
    # per-entry exit policies keyed by day number (composite configs: each source track brings
    # its own geometry — e.g. momentum rides with a trail while reversion locks profit at TP).
    ex_by_day: dict[int, ExitPolicy] = dict(exits_by_date or {})

    cash, shares = float(initial_cash), 0.0
    in_pos = False
    entry_close = peak = float("nan")
    bars_in = 0
    pos_exits: ExitPolicy = exits               # active policy for the OPEN position
    equity_vals = []
    trades: list[dict] = []

    held_state: dict = {"date": None}

    def close_position(i: int, reason: str):
        nonlocal cash, shares, in_pos, entry_close, peak, bars_in
        proceeds = shares * closes[i]
        ret = proceeds / (shares * entry_close) - 1.0 if shares > 0 and entry_close > 0 else 0.0
        trades.append({"entry": held_state["date"], "exit": idx[i], "bars_held": bars_in,
                       "entry_px": entry_close, "exit_px": float(closes[i]),
                       "net_ret": float(ret), "reason": reason})
        cash += proceeds
        shares, in_pos, bars_in = 0.0, False, 0
        entry_close = peak = float("nan")

    day_ints = idx.values.astype("datetime64[D]").astype(np.int64)       # vectorized day keys
    for i in range(len(idx)):
        p_ = closes[i]
        if in_pos:
            bars_in += 1
            if p_ > peak:
                peak = p_
            hit_tp = pos_exits.tp_pct is not None and p_ >= entry_close * (1 + pos_exits.tp_pct)
            hit_trail = pos_exits.trail_pct is not None and p_ <= peak * (1 - pos_exits.trail_pct)
            hit_timeout = pos_exits.timeout_bars is not None and bars_in > pos_exits.timeout_bars
            if hit_tp or hit_trail or hit_timeout:
                close_position(i, "tp" if hit_tp else ("trail" if hit_trail else "timeout"))
        if not in_pos and int(day_ints[i]) in entry_set and p_ > 0 and cash > 0:
            scale = 1.0 if not np.isfinite(rv[i]) or rv[i] <= 0 else min(sizing.target_vol / rv[i], 1.0)
            if sizing.confidence_scale:
                s = score_at.get(int(day_ints[i]))
                scale *= max(0.25, min(1.0, float(s))) if s is not None else 1.0   # floor keeps size meaningful
            if ev_sizing is not None and ev_sizing.enabled:
                dk = int(day_ints[i]); ev = ev_map.get(dk) if ev_map else None
                if ev is not None and np.isfinite(ev):
                    norm = max(0.0, float(ev) - ev_sizing.floor) / max(ev_sizing.span, 1e-12)
                    mult = min(max(norm ** ev_sizing.gamma, ev_sizing.lo_cap), ev_sizing.hi_cap)
                else:
                    mult = ev_sizing.base_mult          # unscored signal -> symbolic base allocation
                scale *= mult
            amount = min(cash * sizing.cash_buffer, scale * (cash + shares * p_))
            if amount > 0:
                shares += amount / p_
                cash -= amount
                in_pos = True
                entry_close = peak = p_
                bars_in = 0
                held_state["date"] = idx[i]
                pos_exits = ex_by_day.get(int(day_ints[i]), exits)
        equity_vals.append(cash + shares * p_)

    curve = pd.Series(equity_vals, index=idx)
    tr_df = pd.DataFrame(trades)
    if in_pos:                                   # mark-to-market close for the ledger only
        i_last = len(idx) - 1
        proceeds = shares * closes[i_last]
        ret = proceeds / (shares * entry_close) - 1.0 if shares > 0 and entry_close > 0 else 0.0
        trades_row = {"entry": held_state["date"], "exit": idx[i_last], "bars_held": bars_in,
                      "entry_px": entry_close, "exit_px": float(closes[i_last]),
                      "net_ret": float(ret), "reason": "eow"}
        tr_df = pd.concat([tr_df, pd.DataFrame([trades_row])], ignore_index=True)
    return curve, tr_df


def trade_stats(trades: pd.DataFrame) -> dict:
    """Exposure-free per-trade economics (protocol note #2 primary selection lens)."""
    if trades is None or not len(trades):
        return {"n": 0, "ev_pct": None, "win_pct": None, "pf": None, "avg_bars": None}
    r = trades["net_ret"].to_numpy(float)
    wins, losses = r[r > 0].sum(), abs(r[r <= 0].sum())
    return {"n": int(len(r)),
            "ev_pct": round(float(r.mean()) * 100, 3),
            "win_pct": round(float((r > 0).mean()) * 100, 1),
            "pf": round(float(wins / losses), 3) if losses > 0 else float("inf"),
            "avg_bars": round(float(trades["bars_held"].astype(float).mean()), 1)}


# --------------------------------------------------------------------------- metrics

def sharpe_annual(curve: pd.Series) -> float | None:
    r = curve.pct_change().dropna()
    if len(r) < 20 or float(r.std()) == 0:
        return None
    return round(float(r.mean() / r.std() * np.sqrt(252)), 3)


def max_drawdown_pct(curve: pd.Series) -> float:
    vals = curve.to_numpy(float)
    peak = np.maximum.accumulate(np.where(vals > 0, vals, np.nan))
    dd = np.nanmax(1 - vals / peak) if len(vals) else 0.0
    return round(float(dd) * 100, 2)


def regime_sharpe_table(curves_by_leg: dict[str, pd.Series], px: pd.Series,
                        reg_map: dict, test_start=TEST_START):
    """Per-leg full-window Sharpe + same-regime-day buy-and-hold reference Sharpes."""
    win = px[px.index >= test_start].sort_index()
    day_regimes = [reg_map.get(pd.Timestamp(d).normalize().date()) for d in win.index]
    ret_all = win.pct_change().to_numpy(float)
    bh = {}
    for rg in REG_ORDER:
        m = np.array([r == rg for r in day_regimes])
        r_ = pd.Series(ret_all[m]).dropna()
        bh[rg] = (round(float(r_.mean() / r_.std() * np.sqrt(252)), 3)
                  if len(r_) > 20 and float(r_.std()) > 0 else None)
    out = {"legs": {}, "bh_same_regime_days": bh,
           "day_mix": {rg: int(sum(1 for r in day_regimes if r == rg)) for rg in REG_ORDER}}
    for leg, c in curves_by_leg.items():
        cw = c[c.index >= test_start] if c.index.max() >= test_start else c
        row = {"sharpe": sharpe_annual(cw), "mult": round(float(cw.iloc[-1] / CASH0), 3),
               "maxdd_pct": max_drawdown_pct(cw)}
        # regime-subset Sharpe on the SAME curve's daily returns restricted to regime days
        idx_map = {pd.Timestamp(d).normalize().date(): i for i, d in enumerate(cw.index)}
        sub = {}
        for rg in REG_ORDER:
            ds = [i for d, i in idx_map.items() if reg_map.get(d) == rg]
            if len(ds) < 21:
                sub[rg] = None
                continue
            rr = cw.pct_change().to_numpy(float)[ds]
            rr = rr[np.isfinite(rr)]
            sub[rg] = (round(float(np.mean(rr) / np.std(rr) * np.sqrt(252)), 3)
                       if len(rr) > 20 and float(np.std(rr)) > 0 else None)
        row["regime_sharpe"] = sub
        out["legs"][leg] = row
    return out


# --------------------------------------------------------------------------- permutation

def block_bootstrap_p(observed_stat: np.ndarray, null_draws: list[np.ndarray]) -> float:
    """Two-sided-ish p-value: fraction of draws >= observed (one-sided upper tail)."""
    if not len(null_draws):
        return float("nan")
    n = sum(1 for x in null_draws if float(x) >= float(observed_stat))
    return round((n + 1) / (len(null_draws) + 1), 4)


def trade_return_block_permutation(trade_rets: np.ndarray, baseline_mean: float,
                                   n_paths: int = 2000, block: int = 20, seed: int = 7,
                                   zero_drift: bool = True) -> tuple[float, np.ndarray]:
    """Block-bootstrap the sleeve's realized per-trade returns against a mean-based null.

    Null distribution = means of block-resampled (and drift-zeroed when requested) versions
    of the SAME trade sequence; preserves serial correlation inside trades. Returns
    (p_value_upper_tail, null_means array). Used sparingly — one read per frozen config.
    """
    rng = np.random.default_rng(seed)
    x = np.asarray(trade_rets, dtype=float)
    if len(x) < block * 2:
        return float("nan"), np.array([])
    centered = x - (x.mean() if zero_drift else baseline_mean)
    n = len(centered)
    n_blocks = int(np.ceil(n / block))
    draws = np.empty(n_paths)
    for j in range(n_paths):
        starts = rng.integers(0, max(1, n - block + 1), size=n_blocks)
        sample = np.concatenate([centered[s:s + block] for s in starts])[:n]
        draws[j] = sample.mean() + (baseline_mean if not zero_drift else 0.0)
    obs = float(x.mean())
    p = float((draws >= obs).mean()) if zero_drift else float((np.abs(draws - baseline_mean) >= abs(obs - baseline_mean)).mean())
    return round(p, 4), draws
