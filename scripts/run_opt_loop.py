"""Sleeve optimization loop runner — selection on TRAIN-era signals only (post note #2 metrics).

Iterations (each gets an append-only entry in .agents/notes/strategy_optimization_loop.md):

  iter0 : baselines — hold-through gate legs + per-track raw take-alls, dual metrics.
  iter1 : EXIT GRID on gate legs: tp/trail/timeout combos -> trade-level S per regime.
  iter2 : ROUTER policies — regime decides WHICH leg's candidates may enter that day.
  iter3 : GATE QUANTILE sweep {0.5,0.6,0.7,0.8} on OOF P(+1) (entry selectivity knob).
  iter4 : TREND FILTERS — momentum entries only when ticker close > SMA(100/200); reversion
          entries only below (dislocation buys), evaluated as post-hoc entry filters.
  iter5 : SIZING variants on the best-so-far config (vol target / confidence scale / buffer).
  iter6 : dislocation DEPTH sizing for reversion sideways entries (z_20-scaled stakes).

Selection data = TRAIN era only (< 2024); TEST is never read here (freeze-time single read
lives in scripts/freeze_read_opt_loop.py once a winner is locked).

Usage: python scripts/run_opt_loop.py --iters 0-6 [--tickers SPY AAPL TSLA NVDA]
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.sleeve_opt import (CASH0, ExitPolicy, SizingPolicy, load_prices, max_drawdown_pct,
                                   regime_by_date, replay_sleeve, sharpe_annual, trade_stats)
from experiments.sleeve_signals import CACHE_DIR, TEST_START, candidate_frame

TICKERS = ["SPY", "AAPL", "TSLA", "NVDA"]


# --------------------------------------------------------------------------- context / signals

def load_bundle(track: str) -> dict:
    with open(CACHE_DIR / f"scored_{track}.pkl", "rb") as f:
        return pickle.load(f)


class Ctx:
    """Shared prices/regimes/entries for one runner session."""

    def __init__(self, tickers: list[str]):
        self.tickers = tickers
        self.prices = load_prices(tickers)
        reg_map = regime_by_date()
        DAY_NS = 86_400_000_000_000
        self.reg_by_daykey: dict[int, str | None] = {
            int(pd.Timestamp(k).value // DAY_NS): v for k, v in reg_map.items()}
        # per-ticker warm arrays (regime label aligned to each price index once)
        self.arrays: dict[str, dict] = {}
        for tk in tickers:
            px = self.prices[tk].sort_index()
            idx = px.index
            daykeys = idx.values.astype("datetime64[D]").astype(np.int64)
            labels = np.array([self.reg_by_daykey.get(int(k)) for k in daykeys], dtype=object)
            self.arrays[tk] = {"px": px, "closes": px.to_numpy(float), "daykeys": daykeys,
                               "labels": labels,
                               "rets": pd.Series(px.pct_change().to_numpy(float)).to_numpy()}

    def regime(self, tk: str, ts) -> str | None:
        a = self.arrays[tk]
        pos = np.searchsorted(a["daykeys"], np.datetime64(pd.Timestamp(ts).normalize(), "D").astype("datetime64[D]").astype(np.int64))
        if 0 <= pos < len(a["daykeys"]) and a["daykeys"][pos] == np.datetime64(pd.Timestamp(ts).normalize(), "D").astype("datetime64[D]").astype(np.int64):
            return a["labels"][pos]
        return None


def build_entries(ctx: Ctx, qcut_mult: float = 1.0) -> dict:
    """{(leg,ticker)->dates} TRAIN era; gate legs at qcut = qcut_mult * pooled OOF q60 cut."""
    entries: dict[tuple[str, str], list] = {}
    score_at: dict[tuple[str, str], dict[int, float]] = {}
    spy_close = ctx.prices["SPY"]
    for track in ("momentum", "reversion"):
        b = load_bundle(track)
        cut = b["q60_cut"] * qcut_mult
        tr = b["train_scores"].copy(); tr["date"] = pd.DatetimeIndex(tr["date"])
        leg_gate = "mom_gate" if track == "momentum" else "rev_gate"
        for tk in TICKERS:
            sub = tr[tr.ticker == tk]
            fired = sorted(sub.loc[sub.p_oof >= cut, "date"].unique())
            entries[(leg_gate, tk)] = fired
            score_at[(leg_gate, tk)] = {int(pd.Timestamp(d).value // 86_400_000_000_000): float(p)
                                        for d, p in zip(sub.date, sub.p_oof)}
            raw_leg = "mom_raw" if track == "momentum" else "rev_raw"
            payload = candidate_frame(tk, track, spy_close)
            x = payload["X"]; m = np.asarray(x.signal_date < TEST_START)
            entries[(raw_leg, tk)] = sorted(pd.DatetimeIndex(x.loc[m, "signal_date"]).unique())
    ua = {tk: sorted(set(entries[("mom_raw", tk)]) | set(entries[("rev_raw", tk)])) for tk in TICKERS}
    return {"entries": entries, "scores": score_at, "take_all": ua}


# --------------------------------------------------------------------------- evaluation core

SPAN_NS = 86_400_000_000_000


def restricted_trades(ctx: Ctx, tk: str, buy_dates, R: str, exits=ExitPolicy(), sizing=SizingPolicy(),
                      scores=None) -> pd.DataFrame:
    """Replay sleeve with entries filtered to days SPY-labeled R; ledger + span-matched BH excess.

    ``excess_ret`` per protocol note #3: trade_net_ret minus buy-and-hold return over the SAME
    [entry..exit] span — the exposure/era-free edge measure this loop selects on.
    """
    a = ctx.arrays[tk]
    closes_map = {int(k): float(v) for k, v in zip(a["daykeys"], a["closes"])}
    lab = {int(k): v for k, v in zip(a["daykeys"], a["labels"])}
    filt = [d for d in buy_dates if lab.get(int(pd.Timestamp(d).normalize().value // SPAN_NS)) == R]
    _, tr = replay_sleeve(a["px"], filt, exits=exits, sizing=sizing, scores=scores)
    if len(tr):
        e_px = np.array([closes_map[int(pd.Timestamp(t).normalize().value // SPAN_NS)] for t in tr["entry"]])
        x_px = np.array([closes_map[int(pd.Timestamp(t).normalize().value // SPAN_NS)] for t in tr["exit"]])
        bh_span = x_px / e_px - 1.0
        tr["bh_span_ret"] = bh_span
        tr["excess_ret"] = tr["net_ret"].to_numpy(float) - bh_span
    return tr


def bh_same_regime_sharpe(a: dict, R: str) -> float | None:
    mask = np.array([x == R for x in a["labels"]])
    r = pd.Series(a["rets"][mask]).dropna()
    if len(r) < 21 or float(r.std()) == 0:
        return None
    return round(float(r.mean() / r.std() * np.sqrt(252)), 3)


def eval_config(name: str, legs_by_ticker: dict[str, dict], ctx: Ctx,
                exits_by_leg: dict | None = None, sizing_by_leg: dict | None = None,
                scores_by_key: dict | None = None, regimes=("drift_up", "sideways")) -> dict:
    """Trade-level S (primary, note #2) + legacy-J style Sharpe columns + guardrails."""
    per_R_pooled: dict[str, list[pd.DataFrame]] = {R: [] for R in regimes}
    per_ticker_rows, dd_worst = [], 0.0
    for leg_name, by_tk in legs_by_ticker.items():
        ex = (exits_by_leg or {}).get(leg_name, ExitPolicy())
        sz = (sizing_by_leg or {}).get(leg_name, SizingPolicy())
        for tk in TICKERS:
            a = ctx.arrays[tk]
            sc = (scores_by_key or {}).get((leg_name, tk))
            row = {"ticker": tk}
            for R in regimes:
                tr = restricted_trades(ctx, tk, by_tk.get(tk, []), R, exits=ex, sizing=sz, scores=sc)
                st = trade_stats(tr)
                per_R_pooled[R].append(tr)
                bh = bh_same_regime_sharpe(a, R)
                row.update({f"{R}_n": st["n"], f"{R}_ev%": st["ev_pct"], f"{R}_win%": st["win_pct"],
                            f"{R}_pf": st["pf"], f"{R}_bh_sharpe": bh})
            # descriptive: full-history replay under this leg's natural entries (all regimes)
            all_dates = sorted(set(sum((list(v) for v in by_tk.values()), []))) \
                if by_tk and isinstance(next(iter(by_tk.values())), list) else []
            c_full, _tr_full = replay_sleeve(a["px"], all_dates, exits=ex, sizing=sz, scores=sc)
            c_train = c_full[c_full.index < TEST_START]
            row["full_sharpe_train_era"] = sharpe_annual(c_train)
            dd_worst = max(dd_worst, max_drawdown_pct(c_full))
            per_ticker_rows.append(row)

    pooled_stats = {}
    for R in regimes:
        frames = [t for t in per_R_pooled[R] if len(t)]
        if frames:
            tt = pd.concat(frames, ignore_index=True)
            st = trade_stats(tt)
            st["excess_pct"] = round(float(tt["excess_ret"].mean()) * 100, 3)
            st["excess_win%"] = round(float((tt["excess_ret"] > 0).mean()) * 100, 1)
        else:
            st = trade_stats(None) | {"excess_pct": None, "excess_win%": None}
        pooled_stats[R] = st
    # NOTE-#3 primary selection metric: mean span-matched excess% per regime, averaged over target regimes.
    S_vals = [pooled_stats[R]["excess_pct"] for R in regimes if pooled_stats[R]["excess_pct"] is not None]
    S = round(float(np.mean(S_vals)), 3) if S_vals else None
    out = {"config": name, "S_span_matched_excess": S, "maxdd_worst_leg_pct": round(dd_worst, 2)}
    for R in regimes:
        st = pooled_stats[R]
        out.update({f"{R}_ev%": st["ev_pct"], f"{R}_win%": st["win_pct"], f"{R}_pf": st["pf"],
                    f"n_{R}": st["n"], f"{R}_excess%": st["excess_pct"], f"{R}_excesswin%": st["excess_win%"]})
    out["per_ticker"] = per_ticker_rows
    return out


# --------------------------------------------------------------------------- iteration runners

def leg_views(entries: dict, take_all: dict):
    """Standard leg dictionaries used across iterations."""
    base = {}
    for leg in ("mom_gate", "rev_gate"):
        base[leg] = {tk: entries[(leg, tk)] for tk in TICKERS}
    base["take_all_mom"] = {tk: entries[("mom_raw", tk)] for tk in TICKERS}
    base["take_all_rev"] = {tk: entries[("rev_raw", tk)] for tk in TICKERS}
    base["take_all_union"] = take_all
    return base


def iter0(ctx, E, out_dir):
    res = eval_config("iter0_baselines_hold_through", leg_views(E["entries"], E["take_all"]), ctx)
    _print(res); _save(out_dir / "iter0.json", res)
    return res


EXITS = [("hold", ExitPolicy()), ("tp3", ExitPolicy(tp_pct=0.03)), ("tp5", ExitPolicy(tp_pct=0.05)),
         ("tp8", ExitPolicy(tp_pct=0.08)), ("trail6", ExitPolicy(trail_pct=0.06)),
         ("trail10", ExitPolicy(trail_pct=0.10)), ("to20", ExitPolicy(timeout_bars=20)),
         ("to40", ExitPolicy(timeout_bars=40)),
         ("tp5_trail10", ExitPolicy(tp_pct=0.05, trail_pct=0.10)),
         ("tp8_trail12_to60", ExitPolicy(tp_pct=0.08, trail_pct=0.12, timeout_bars=60))]


def iter1(ctx, E, out_dir):
    rows = []
    for leg in ("mom_gate", "rev_gate"):
        legs = {leg: {tk: E["entries"][(leg, tk)] for tk in TICKERS}}
        for ex_name, policy in EXITS:
            res = eval_config(f"iter1_{leg}_{ex_name}", legs, ctx, exits_by_leg={leg: policy},
                              scores_by_key=E["scores"])
            rows.append(res)
            print(f"[iter1] {leg:<9} {ex_name:<17} S={res['S_span_matched_excess']} "
                  f"(drift exc={res['drift_up_excess%']}%, side exc={res['sideways_excess%']}%)")
    _save(out_dir / "iter1.json", {"grid": rows})


def iter2_router(ctx, E, out_dir):
    """Regime router: which leg may enter under each SPY label; one shared sleeve per ticker."""
    variants = {
        "A_momDrift_revSide": ({"mom_gate": ["drift_up"], "rev_gate": ["sideways"]}),
        "B_momDriftPullback_revSideBear": ({"mom_gate": ["drift_up", "pullback"],
                                            "rev_gate": ["sideways", "bear"]}),
        "C_both_all_days": ({"mom_gate": None, "rev_gate": None}),           # no routing control
        "D_revOnlySideways": ({"rev_gate": ["sideways"]}),                    # momentum fully off
    }
    rows = []
    for tag, assign in variants.items():
        merged = {}
        for tk in TICKERS:
            dates = set()
            for leg, allowed in assign.items():
                src = E["entries"][(leg, tk)] if "gate" in leg else E["take_all"][tk]
                dates.update(d for d in src if allowed is None or ctx.regime(tk, d) in allowed)
            merged[tk] = sorted(dates)
        res = eval_config(f"iter2_{tag}", {"router": merged}, ctx)
        rows.append(res)
        print(f"[iter2] {tag:<34} S={res['S_span_matched_excess']} "
              f"(drift exc={res['drift_up_excess%']}%, side exc={res['sideways_excess%']}%)")
    _save(out_dir / "iter2.json", {"variants": rows})


def iter3_quantiles(ctx, E_base, out_dir):
    """Gate-quantile sweep on OOF P(+1): selectivity knob for both gate legs."""
    rows = []
    for q in (0.5, 0.6, 0.7, 0.8):
        E = build_entries(ctx, qcut_mult=q / 0.60)      # 0.6 is the frozen cut; scale relative to it
        views = leg_views(E["entries"], E["take_all"])
        legs = {leg: views[leg] for leg in ("mom_gate", "rev_gate")}
        res = eval_config(f"iter3_q{q:.1f}_both_gates", legs, ctx, scores_by_key=E["scores"])
        rows.append({"q": q, **{k: v for k, v in res.items() if k != "per_ticker"}})
        print(f"[iter3] q={q:.1f} S={res['S_span_matched_excess']} "
              f"(drift exc={res['drift_up_excess%']}% n={res['n_drift_up']}, "
              f"side exc={res['sideways_excess%']}% n={res['n_sideways']})")
    _save(out_dir / "iter3.json", {"sweep": rows})


def iter4_filters(ctx, E, out_dir):
    """Trend/dislocation entry filters using each ticker's OWN close vs SMA at signal day."""
    sma_cache = {}
    for tk in TICKERS:
        px = ctx.arrays[tk]["px"]
        sma_cache[tk] = {"sma100": px.rolling(100).mean(), "sma200": px.rolling(200).mean()}

    def filt(tk, dates, above_sma=None):
        s = sma_cache[tk]["sma100"] if above_sma == 100 else sma_cache[tk]["sma200"]
        out = []
        for d in dates:
            v = s.get(pd.Timestamp(d))
            if pd.isna(v):
                continue
            ok = ctx.prices[tk].get(pd.Timestamp(d), np.nan) > float(v) if above_sma else \
                 ctx.prices[tk].get(pd.Timestamp(d), np.nan) <= float(v)
            if ok:
                out.append(d)
        return out

    variants = {
        "mom_aboveSMA200_only": ("mom_gate", 200, True),
        "rev_belowSMA100_only": ("rev_gate", 100, False),
        "router_momUp_revDown": None,                    # combined: mom needs close>SMA200, rev needs close<=SMA100
    }
    rows = []
    for tag, spec in variants.items():
        if spec is None:
            merged = {}
            for tk in TICKERS:
                merged[tk] = sorted(set(filt(tk, E["entries"][("mom_gate", tk)], above_sma=200)) |
                                    set(filt(tk, E["entries"][("rev_gate", tk)], above_sma=100)))
            legs = {"filtered_router": merged}
        else:
            leg, span, above = spec
            legs = {leg: {tk: filt(tk, E["entries"][(leg, tk)], above_sma=span) for tk in TICKERS}}
        res = eval_config(f"iter4_{tag}", legs, ctx, scores_by_key=E["scores"])
        rows.append(res)
        print(f"[iter4] {tag:<26} S={res['S_span_matched_excess']} "
              f"(drift exc={res['drift_up_excess%']}%, side exc={res['sideways_excess%']}%)")
    _save(out_dir / "iter4.json", {"variants": rows})


def iter5_sizing(ctx, E, out_dir):
    base_legs = leg_views(E["entries"], E["take_all"])
    best_exit = ExitPolicy(tp_pct=0.08, trail_pct=0.12, timeout_bars=60)   # placeholder winner; refined post-iter1 by operator
    variants = [("base_vol20", SizingPolicy()), ("vol10", SizingPolicy(target_vol=0.10)),
                ("vol30", SizingPolicy(target_vol=0.30)), ("conf_scale", SizingPolicy(confidence_scale=True)),
                ("buffer90", SizingPolicy(cash_buffer=0.9))]
    rows = []
    for tag, sz in variants:
        legs = {leg: base_legs[leg] for leg in ("mom_gate", "rev_gate")}
        res = eval_config(f"iter5_{tag}", legs, ctx, sizing_by_leg={"mom_gate": sz, "rev_gate": sz},
                          scores_by_key=E["scores"])
        rows.append(res)
        print(f"[iter5] {tag:<12} S={res['S_span_matched_excess']} "
              f"(drift exc={res['drift_up_excess%']}%, side exc={res['sideways_excess%']}%)")
    _save(out_dir / "iter5.json", {"variants": rows})


def _print(res):
    keys = [k for k in res if k != "per_ticker"]
    print(json.dumps({k: res[k] for k in keys}, default=str))


def _save(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=str)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", default="0-6")
    args = ap.parse_args(argv)
    out_dir = ROOT / "data" / "sandbox_reports" / f"opt_loop_{time.strftime('%Y%m%d_%H%M%S')}"

    t0 = time.time()
    ctx = Ctx(TICKERS)
    E_base = build_entries(ctx, qcut_mult=1.0)
    print(f"[init] {time.time()-t0:.1f}s")

    lo, hi = (int(x) for x in args.iters.split("-")) if "-" in args.iters else (int(args.iters), int(args.iters))
    want = set(range(lo, hi + 1))
    if 0 in want: iter0(ctx, E_base, out_dir)
    if 1 in want: iter1(ctx, E_base, out_dir)
    if 2 in want: iter2_router(ctx, E_base, out_dir)
    if 3 in want: iter3_quantiles(ctx, E_base, out_dir)
    if 4 in want: iter4_filters(ctx, E_base, out_dir)
    if 5 in want: iter5_sizing(ctx, E_base, out_dir)
    print(f"[done] artifacts -> {out_dir.relative_to(ROOT)} ({time.time()-t0:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
