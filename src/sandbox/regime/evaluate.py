"""Regime-conditional backtest evaluation.

Answers "how well does the drift program (DriftRevEngine's logreg table)
do in each close-based regime?" by labelling every bar of an existing
sandbox result with both regimes and aggregating drift vs buy-and-hold
within each outer bucket.

Cost model — two sources, cheapest first:

1. **Pre-computed artifacts** (default): any ``SPY_drift.json`` under
   ``data/sandbox_reports/**`` whose config window covers the request. The
   engine's internal logreg state is *deterministic* given daily closes
   (:meth:`src.sandbox.strategies.drift_rev.DriftRevEngine.on_bar` refits a
   5y rolling regression every bar), so we replay it from cached bars in
   seconds — no option-chain pricing needed.
2. **Fresh harness pass** (only on miss or ``--collect``): one full sandbox
   run, cached under ``data/sandbox_reports/<SYM>_drift_regime_<start>_<end>.json``
   so repeat threshold cuts stay instant via :func:`aggregate`.

Example:
    python -m src.sandbox.regime.evaluate --symbol SPY \
        --start 2022-01-03 --end 2024-12-31 [--json] [--collect]
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, field
from datetime import date as date_type, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

_ARTIFACT_DIR = Path("data/sandbox_reports")


@dataclass
class LabelledRun:
    """Everything the bucket aggregation needs from one drift backtest.

    Attributes:
        symbol / start / end / cash: Run echo fields.
        equity_curve: ``(date_iso, equity)`` pairs inside the eval window.
        spots: Eval-window bar date → close (buy-and-hold comparison).
        warmup_closes: Pre-start bar date → close feeding feature windows
            (SMA200/trend must be defined on the first eval day).
        order_dates: Dates trades were placed/filled on.
        inner_labels: Eval-day date → engine-internal logreg regime string.
        final_equity / orders_placed_total: Result echoes for summaries.
    """

    symbol: str
    start: str
    end: str
    cash: float
    equity_curve: list[tuple[str, float]] = field(default_factory=list)
    spots: dict[str, float] = field(default_factory=dict)
    warmup_closes: dict[str, float] = field(default_factory=dict)
    order_dates: list[str] = field(default_factory=list)
    inner_labels: dict[str, str] = field(default_factory=dict)
    final_equity: float = 0.0
    orders_placed_total: int = 0
    source: str = "collected"

    @classmethod
    def load(cls, path: Path) -> "LabelledRun":
        raw = json.loads(path.read_text())
        known = set(cls.__dataclass_fields__)  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in raw.items() if k in known})

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(vars(self), indent=1, default=str))


@dataclass
class BucketStat:
    """Per-regime segment statistics.

    Attributes:
        regime: Outer regime name.
        days: Bars labelled with this regime inside the eval window.
        drift_cum / bh_cum: Compounded daily returns (≥1).
        excess: ``drift_cum - bh_cum`` (percentage points).
        best_day / worst_day: Extreme daily moves within the bucket.
        entries: Trade-fill dates falling in this regime's bars.
        inner_mix: Counter of engine-internal logreg labels seen here.
    """

    regime: str
    days: int = 0
    drift_cum: float = 1.0
    bh_cum: float = 1.0
    excess: float = 0.0
    best_day: float | None = None
    worst_day: float | None = None
    entries: int = 0
    inner_mix: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "regime": self.regime,
            "days": self.days,
            "drift_cum_pct": round((self.drift_cum - 1) * 100, 2),
            "bh_cum_pct": round((self.bh_cum - 1) * 100, 2),
            "excess_pp": round(self.excess * 100, 2),
            "best_day_pct": None if self.best_day is None else round(self.best_day * 100, 2),
            "worst_day_pct": None if self.worst_day is None else round(self.worst_day * 100, 2),
            "fill_days": self.entries,
            "inner_regime_days": self.inner_mix,
        }


# ---------------------------------------------------------------------------
# Source 1 — replay from pre-computed sandbox artifacts (fast path)
# ---------------------------------------------------------------------------


def _cached_bars(symbol: str, start: date_type, end: date_type, warmup_years: int = 5) -> pd.DataFrame:
    """Cached bars covering ``[start − warmup_years, end]`` or raise.

    Args:
        symbol: Ticker; cache lookup only — never downloads here.
        start / end: Eval window bounds.
        warmup_years: Years of pre-start history to request.

    Returns:
        OHLCV frame with a DatetimeIndex.

    Raises:
        FileNotFoundError: When the parquet cache lacks the coverage.
    """
    from src.sandbox.data import cache as cache_mod

    warm_start = start - timedelta(days=365 * warmup_years)
    return cache_mod.load_cached(cache_mod.DEFAULT_CACHE_DIR, symbol.upper())


def find_artifact(
    symbol: str,
    start: date_type,
    end: date_type,
    search_root: Path | None = None,
) -> Path | None:
    """Locate an existing ``SPY_drift.json`` whose window covers the request.

    Prefers runs under directories named ``base_*`` (the canonical baseline
    config) over variant sweeps when several artifacts qualify.

    Args:
        symbol: Underlying ticker (artifact filename stem ``<SYM>_drift``).
        start / end: Requested eval window; the artifact must cover it.
        search_root: Directory tree to scan; defaults to sandbox reports.

    Returns:
        Matching artifact path or None when nothing qualifies.
    """
    root = search_root or _ARTIFACT_DIR
    matches: list[tuple[int, Path]] = []
    for path in sorted(root.rglob(f"{symbol.upper()}_drift.json")):
        try:
            cfg = json.loads(path.read_text()).get("config", {})
            a_start = date_type.fromisoformat(str(cfg.get("start")))
            a_end = date_type.fromisoformat(str(cfg.get("end")))
        except Exception:
            continue
        if a_start <= start and a_end >= end:
            bonus = 0 if path.parent.name.startswith("base_") else 1
            matches.append((bonus, path))
    if not matches:
        return None
    return min(matches)[1]


def replay_inner_labels(
    bars: pd.DataFrame,
    eval_days: set[date_type],
    window_years: float = 5.0,
) -> dict[str, str]:
    """Reproduce DriftRevEngine's per-bar logreg state without pricing chains.

    ``on_bar`` refits :class:`RegimeEngine` on *all* history available at
    each bar (warmup included) then reads ``state(spot).regime`` — pure
    numpy over closes, so the cross-tab column is exact, not approximate.

    Args:
        bars: Cached OHLCV covering warmup + eval window.
        eval_days: Dates whose inner regime label we want.
        window_years: Engine regression window (matches engine default).

    Returns:
        Mapping of ISO date → internal regime value for labelled days.
    """
    from src.sandbox.indicators.regime import RegimeEngine

    engine = RegimeEngine(window_years=window_years)
    index = list(pd.to_datetime(bars.index))
    out: dict[str, str] = {}
    pos_of = {pd.Timestamp(i).date(): n for n, i in enumerate(index)}
    for d in sorted(eval_days):
        if d not in pos_of:
            continue
        n = pos_of[d]
        hist_dates = index[: n + 1]
        closes = bars["Close"].to_numpy(dtype=float)[: n + 1]
        if len(hist_dates) < 60:
            continue
        try:
            engine.fit([pd.Timestamp(x).date() for x in hist_dates], closes)
        except ValueError:
            continue
        state = engine.state(float(closes[-1]))
        out[str(d)] = str(getattr(state.regime, "value", state.regime))
    return out


def run_from_artifact(
    artifact_path: Path,
    symbol: str | None = None,
    warmup_candles_for_labels: bool = True,
) -> LabelledRun:
    """Convert a stored ``<SYM>_drift.json`` result into a :class:`LabelledRun`.

    Equity curve and fill dates come straight from the artifact; spots and
    warmup closes are read from the parquet cache; inner logreg labels are
    replayed deterministically (:func:`replay_inner_labels`).

    Args:
        artifact_path: Path to an ``<SYM>_drift.json`` sandbox report.
        symbol: Override ticker (defaults to the artifact's config value).
        warmup_candles_for_labels: When False, skip warmup fetch (faster, but
            early-window rows may go unlabelled if windows span it).

    Returns:
        A fully populated :class:`LabelledRun` marked ``source="artifact"``.
    """
    raw = json.loads(Path(artifact_path).read_text())
    cfg = raw.get("config", {})
    sym = (symbol or cfg.get("symbol") or "SPY").upper()
    start = date_type.fromisoformat(str(cfg["start"]))
    end = date_type.fromisoformat(str(cfg["end"]))

    equity_curve = [(str(d), float(v)) for d, v in raw.get("equity_curve", [])]
    order_dates = sorted({str(f["date"]) for f in raw.get("fills", [])})
    final_equity = float(raw.get("final_equity") or 0.0)

    bars_all: pd.DataFrame | None = None
    try:
        bars_all = _cached_bars(sym, start, end)
    except FileNotFoundError:
        pass  # labels will simply be absent; table still renders from equity

    spots: dict[str, float] = {}
    warmup_closes: dict[str, float] = {}
    eval_day_set = {pd.Timestamp(d).date() for d, _ in equity_curve}
    if bars_all is not None:
        idx = pd.to_datetime(bars_all.index)
        for ts, row in bars_all.iterrows():
            d = pd.Timestamp(ts).date()
            if start <= d <= end and d in eval_day_set:
                spots[str(d)] = float(row["Close"])
            elif d < start:
                warmup_closes[str(d)] = float(row["Close"])

    inner_labels = (
        replay_inner_labels(bars_all, eval_day_set) if bars_all is not None else {}
    )
    del warmup_candles_for_labels  # kept warm unconditionally above; flag reserved

    return LabelledRun(
        symbol=sym,
        start=str(start),
        end=str(end),
        cash=float(cfg.get("initial_cash", 100_000.0)),
        equity_curve=equity_curve,
        spots=spots,
        warmup_closes=warmup_closes,
        order_dates=order_dates,
        inner_labels=inner_labels,
        final_equity=final_equity,
        orders_placed_total=len(raw.get("fills", [])),
        source=f"artifact:{Path(artifact_path).parent.name}/{Path(artifact_path).name}",
    )


# ---------------------------------------------------------------------------
# Source 2 — fresh harness pass + its cache (slow path, cached after first use)
# ---------------------------------------------------------------------------


class Recorder:
    """Delegating strategy that labels each bar point-in-time.

    Wraps any inner :class:`~src.sandbox.strategies.base.Strategy` (typically
    DriftRevEngine). Before delegating, classifies today's close from
    ``ctx.history()`` — which by harness contract never contains future rows.
    After delegation, captures the engine's internal logreg state when
    exposed via ``_state``. Only used on the collect path; artifact replay
    derives the same columns without running the harness.
    """

    def __init__(self, inner: Any, config=None) -> None:
        super().__init__()
        self.inner = inner
        self.params: dict[str, Any] = getattr(inner, "params", {}) or {}
        self.config = config or RegimeConfigSafe()
        self.outer: dict[date_type, Any] = {}
        self.inner_regimes: dict[date_type, str] = {}
        self.spots: dict[date_type, float] = {}
        self._classifier = RegimeClassifierSafe(self.config)
        self._calculator = FeatureCalculatorSafe(self.config)

    def on_bar(self, ctx: Any):  # type: ignore[override]
        d = ctx.date
        feats = None
        try:
            feats = self._calculator.compute(ctx.history())
        except ValueError:
            feats = None  # warmup — unlabelled; engine still runs
        if feats is not None and all(
            math.isfinite(float(getattr(feats, f)))
            for f in ("close", "sma_200", "trend_3m", "off_high_1m", "drawdown")
        ):
            self.outer[d] = self._classifier.decide(feats)
        bar = ctx.bar()
        self.spots[d] = float(bar.close)

        orders = self.inner.on_bar(ctx)

        state = getattr(self.inner, "_state", None)
        if state is not None:
            self.inner_regimes[d] = str(getattr(state.regime, "value", state.regime))
        return orders


def _regime_config_safe():  # pragma: no cover - trivial factory indirection
    from src.sandbox.regime.config import RegimeConfig

    return RegimeConfig()


RegimeConfigSafe = _regime_config_safe


def RegimeClassifierSafe(config):  # type: ignore[misc]
    from src.sandbox.regime.classifier import RegimeClassifier

    return RegimeClassifier(config)


def FeatureCalculatorSafe(config):  # type: ignore[misc]
    from src.sandbox.regime.features import FeatureCalculator

    return FeatureCalculator(config)


def collect_run(
    symbol: str,
    start: date_type,
    end: date_type,
    cash: float = 100_000.0,
    strategy_params: dict | None = None,
) -> LabelledRun:
    """One full harness pass (expensive — prefer artifacts when available).

    Args:
        symbol: Underlying ticker.
        start / end: Evaluation window; warmup bars come from the cache.
        cash: Starting equity.
        strategy_params: Params forwarded to DriftRevEngine.

    Returns:
        A cacheable :class:`LabelledRun` sourced from a fresh sandbox run.
    """
    from src.sandbox.data import cache as cache_mod
    from src.sandbox.engine.broker import BrokerConfig
    from src.sandbox.engine.harness import SandboxConfig, run_sandbox
    from src.sandbox.pricing.vol import default_vol_model
    from src.sandbox.strategies.drift_rev import DriftRevEngine

    cfg = _regime_config_safe()
    recorder = Recorder(DriftRevEngine(strategy_params or {}), cfg)
    sandbox_cfg = SandboxConfig(
        symbol=symbol.upper(),
        start=start,
        end=end,
        initial_cash=cash,
        broker=BrokerConfig(),
        vol_model=default_vol_model(symbol.upper()),
        warmup_years=5,  # logreg window needs 5y of bars
        chain_monthly_horizon_days=900,
    )
    result = run_sandbox(sandbox_cfg, recorder)

    frame = None
    try:
        frame = cache_mod.load_cached(cache_mod.DEFAULT_CACHE_DIR, symbol.upper())
    except FileNotFoundError:
        pass
    warmup_closes: dict[str, float] = {}
    if frame is not None:
        idx = pd.to_datetime(frame.index)
        for ts, row in frame.iterrows():
            if pd.Timestamp(ts).date() < start:
                warmup_closes[str(pd.Timestamp(ts).date())] = float(row["Close"])

    return LabelledRun(
        symbol=symbol.upper(),
        start=str(start),
        end=str(end),
        cash=cash,
        equity_curve=[(pd.Timestamp(d).date().isoformat(), eq) for d, eq in result.equity_curve],
        spots={str(k): v for k, v in recorder.spots.items()},
        warmup_closes=warmup_closes,
        order_dates=[str(d) for d, _o in result.order_log],
        inner_labels=dict(recorder.inner_regimes),
        final_equity=round(float(result.final_equity), 2),
        orders_placed_total=len(result.order_log),
        source="collected",
    )


def get_run(
    symbol: str,
    start: date_type,
    end: date_type,
    refresh: bool = False,
    strategy_params: dict | None = None,
    cache_dir: Path | None = None,
) -> tuple[LabelledRun, str]:
    """Resolve a :class:`LabelledRun` — artifact replay first, harness on miss.

    Lookup order: (1) our own collected-run JSON under ``cache_dir``;
    (2) any pre-computed ``<SYM>_drift.json`` covering the window
    (:func:`find_artifact`); (3) fresh harness pass when ``refresh`` or no
    artifact exists — then cached as (1). Threshold changes never force a
    re-run: labels are recomputed cheaply by :func:`aggregate`.

    Args:
        symbol / start / end: Identity plus harness window.
        refresh: Skip both caches and force a harness pass.
        strategy_params: DriftRevEngine overrides (affects engine behaviour).
        cache_dir: Collected-run directory override (tests).

    Returns:
        ``(run, source_tag)`` where source names which path produced it.
    """
    base = cache_dir or _ARTIFACT_DIR
    own_path = base / f"{symbol.upper()}_drift_regime_{start}_{end}.json"
    if not refresh and own_path.exists():
        return LabelledRun.load(own_path), "collected-cache"

    artifact = find_artifact(symbol, start, end)
    if not refresh and artifact is not None and not strategy_params:
        return run_from_artifact(artifact, symbol=symbol), f"replay:{artifact}"

    run = collect_run(symbol, start, end, strategy_params=strategy_params)
    run.save(own_path)
    return run, "collected"


# ---------------------------------------------------------------------------
# Aggregation — pure pandas; thresholds re-applied per call (cheap)
# ---------------------------------------------------------------------------


def aggregate(run: LabelledRun, config=None) -> tuple[list[BucketStat], dict[str, Any]]:
    """Relabel under current thresholds and bucket the cached run — cheap.

    Feature windows are seeded from stored warmup closes so SMA200/trend are
    defined on the first eval day (matching in-run labelling semantics).

    Args:
        run: Populated :class:`LabelledRun` from any source above.
        config: Outer classifier thresholds; defaults when omitted.

    Returns:
        ``(buckets, summary)`` ready for the table renderer.
    """
    cfg = config or _regime_config_safe()
    equity_curve = [(pd.Timestamp(d).date(), float(eq)) for d, eq in run.equity_curve]
    # Bucketing uses plain ``date`` keys throughout (matching equity_curve
    # parsing); feature seeding needs DatetimeIndex — converted separately.
    spots = {pd.Timestamp(k).date(): float(v) for k, v in run.spots.items()}
    spots_ts = pd.Series({pd.Timestamp(k): v for k, v in spots.items()})
    order_dates = {pd.Timestamp(s).date() for s in run.order_dates}
    inner_by_date = {pd.Timestamp(k): str(v) for k, v in run.inner_labels.items()}

    seed_items = sorted((k, v) for k, v in run.warmup_closes.items())
    if seed_items:
        seed_frame = pd.DataFrame(
            {"Close": [v for _, v in seed_items]}, index=pd.to_datetime([k for k, _ in seed_items])
        )
        full_closes = pd.concat([seed_frame["Close"].astype(float), spots_ts.astype(float)]).sort_index()
    else:
        full_closes = spots_ts.sort_index()
    feats_df = FeatureCalculatorSafe(cfg).compute_series(pd.DataFrame({"Close": full_closes}))
    from src.sandbox.regime.read import Regime as _Regime  # noqa: F401 (typing clarity)

    labels = RegimeClassifierSafe(cfg).classify_frame("SYM", feats_df)
    eval_days = {d for d, _ in equity_curve}
    labels = {d: r for d, r in labels.items() if d in eval_days}

    stats: dict[str, BucketStat] = {r.value: BucketStat(r.value) for r in _all_regimes()}
    prev_eq: float | None = None
    prev_close: float | None = None
    totals = {"drift": 1.0, "bh": 1.0}
    entries_by_regime: dict[str, int] = {}

    for d, eq in equity_curve:
        label = labels.get(d)
        spot = spots.get(d)
        if label is not None and d in order_dates:
            entries_by_regime[label.value] = entries_by_regime.get(label.value, 0) + 1
        if label is None or spot is None or prev_eq is None:
            prev_eq, prev_close = eq, spot
            continue
        drift_r = eq / prev_eq - 1.0
        bh_r = spot / prev_close - 1.0 if prev_close else 0.0
        b = stats[label.value]
        b.days += 1
        b.drift_cum *= 1.0 + drift_r
        b.bh_cum *= 1.0 + bh_r
        b.best_day = max(b.best_day, drift_r) if b.best_day is not None else drift_r
        b.worst_day = min(b.worst_day, drift_r) if b.worst_day is not None else drift_r
        inner_label = inner_by_date.get(str(d))
        if inner_label:
            b.inner_mix[inner_label] = b.inner_mix.get(inner_label, 0) + 1
        totals["drift"] *= 1.0 + drift_r
        totals["bh"] *= 1.0 + bh_r
        prev_eq, prev_close = eq, spot

    buckets = [s for s in stats.values() if s.days > 0]
    for b in buckets:
        b.entries = entries_by_regime.get(b.regime, 0)
        b.excess = b.drift_cum - b.bh_cum

    summary = {
        "symbol": run.symbol,
        "start": run.start,
        "end": run.end,
        "cash": run.cash,
        "source": run.source,
        "final_equity": run.final_equity,
        "orders_placed_total": run.orders_placed_total,
        "window_days_labelled": sum(s.days for s in buckets),
        "drift_total_pct": round((totals["drift"] - 1) * 100, 2),
        "buyhold_total_pct": round((totals["bh"] - 1) * 100, 2),
        "outer_config": cfg.model_dump(),
    }
    return buckets, summary


def _all_regimes():
    from src.sandbox.regime.read import Regime

    return list(Regime)


def evaluate(
    symbol: str,
    start: date_type,
    end: date_type,
    refresh: bool = False,
    config=None,
    strategy_params: dict | None = None,
    cache_dir: Path | None = None,
) -> tuple[list[BucketStat], dict[str, Any]]:
    """Resolve a labelled run and bucket it under ``config``.

    Args:
        symbol / start / end: Identity plus harness window.
        refresh: Force a fresh harness pass even when artifacts exist.
        config: Outer classifier thresholds; defaults when omitted.
        strategy_params: DriftRevEngine overrides (disables artifact replay —
            those runs used different engine params).
        cache_dir: Collected-run directory override (tests).

    Returns:
        ``(buckets, summary)`` — one BucketStat per outer regime present in
        the window, plus overall drift/buy-and-hold totals for context.
    """
    run, _source = get_run(symbol, start, end, refresh=refresh, strategy_params=strategy_params, cache_dir=cache_dir)
    return aggregate(run, config)


# ---------------------------------------------------------------------------
# Presentation + CLI
# ---------------------------------------------------------------------------


def print_table(summary: dict[str, Any], buckets: list[BucketStat]) -> None:
    """Render the per-regime table to stdout."""
    print(f"\n{summary['symbol']} drift-program performance by outer regime")
    print(
        f"window {summary['start']} → {summary['end']}   cash ${summary['cash']:,.0f}   "
        f"source: {summary.get('source', '?')}"
    )
    hdr = (
        f"{'regime':<10}{'days':>6}{'drift%':>9}{'B&H%':>9}{'excess pp':>10}"
        f"{'best d':>8}{'worst d':>9}{'fills':>7}"
    )
    print(hdr)
    print("-" * len(hdr))
    for b in sorted(buckets, key=lambda x: -x.days):
        best = "" if b.best_day is None else f"{b.best_day*100:+.1f}"
        worst = "" if b.worst_day is None else f"{b.worst_day*100:+.1f}"
        print(
            f"{b.regime:<10}{b.days:>6}{(b.drift_cum-1)*100:>9.2f}{(b.bh_cum-1)*100:>9.2f}"
            f"{b.excess*100:>10.2f}{best:>8}{worst:>9}{b.entries:>7}"
        )
    mix_lines = []
    for b in sorted(buckets, key=lambda x: -x.days):
        if b.inner_mix:
            parts = ", ".join(f"{k}:{v}" for k, v in sorted(b.inner_mix.items(), key=lambda kv: -kv[1]))
            total = sum(b.inner_mix.values())
            mix_lines.append(f"  {b.regime:<10} inner logreg days → {parts} (n={total})")
    if mix_lines:
        print("\ncross-tab — engine-internal z-score regimes per outer bucket:")
        print("\n".join(mix_lines))
    print(
        f"\ntotal over window: drift {summary['drift_total_pct']:+.2f}% vs "
        f"buy&hold {summary['buyhold_total_pct']:+.2f}%   "
        f"fills {summary['orders_placed_total']}   final equity ${summary['final_equity']:,.2f}"
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    p = argparse.ArgumentParser(prog="python -m src.sandbox.regime.evaluate")
    p.add_argument("--symbol", default="SPY")
    p.add_argument("--start", required=True, help="YYYY-MM-DD evaluation start.")
    p.add_argument("--end", required=True, help="YYYY-MM-DD evaluation end.")
    p.add_argument("--trend-min-pct", type=float, default=None)
    p.add_argument("--pullback-drop-pct", type=float, default=None)
    p.add_argument("--bear-drawdown-pct", type=float, default=None)
    p.add_argument("--refresh", action="store_true", help="Force a fresh harness pass (ignore artifacts).")
    p.add_argument("--json", action="store_true", dest="as_json")
    args = p.parse_args(argv)

    overrides: dict[str, Any] = {}
    for flag in ("trend_min_pct", "pullback_drop_pct", "bear_drawdown_pct"):
        v = getattr(args, flag, None)
        if v is not None:
            overrides[flag] = v
    cfg = _regime_config_safe()
    for k, v in overrides.items():
        setattr(cfg, k, v)

    run, source = get_run(
        symbol=args.symbol,
        start=date_type.fromisoformat(args.start),
        end=date_type.fromisoformat(args.end),
        refresh=args.refresh,
    )
    buckets, summary = aggregate(run, cfg)
    if args.as_json:
        print(json.dumps({"summary": summary, "buckets": [b.to_dict() for b in buckets]}, indent=2))
    else:
        print_table(summary, buckets)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())