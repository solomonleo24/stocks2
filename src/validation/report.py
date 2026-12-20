"""Artifact assembly for validation runs — CSV rows and console summaries.

Produces the flat row lists saved to ``results/step*_*.csv`` by the step
scripts in ``scripts/``, plus compact console renderings. Plots
(null histograms) are left to the notebook layer, which consumes the CSV.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from src.validation.forward import PooledValidation, ValidationReport, generalization_verdict
from src.validation.permutation import NullDistribution, ObservedMetrics, permutation_pvalue


def _r(value, nd: int = 3):
    """Round a possibly-NaN value for display/CSV.

    Args:
        value: Numeric value (may be NaN or None).
        nd: Decimal places.

    Returns:
        Rounded float, or None when not finite.
    """
    if value is None:
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return round(v, nd) if math.isfinite(v) else None


def observed_rows(observed: ObservedMetrics, era: str) -> list[dict]:
    """Build CSV rows for observed (real-data) metrics.

    Args:
        observed: Pooled observed metrics.
        era: Era label (e.g. ``"train 2007-2024"``).

    Returns:
        One ``"observed"`` row plus one row per ticker.
    """
    rows = [
        {
            "section": "observed",
            "era": era,
            "ticker": "POOLED",
            "variant": "",
            "metric": "profit_factor",
            "value": _r(observed.pooled_profit_factor),
            "detail": f"n_trades={observed.n_trades} "
            f"expectancy={_r(observed.pooled_expectancy, 1)} "
            f"maxDD={_r(observed.max_drawdown_pct, 1)}",
        }
    ]
    for ticker, tm in observed.per_ticker.items():
        rows.append(
            {
                "section": "observed",
                "era": era,
                "ticker": ticker,
                "variant": "",
                "metric": "profit_factor",
                "value": _r(tm.profit_factor),
                "detail": f"n_trades={tm.n_trades} "
                f"expectancy={_r(tm.expectancy, 1)} "
                f"maxDD={_r(tm.max_drawdown_pct, 1)}",
            }
        )
    return rows


def null_rows(
    dist: NullDistribution,
    observed_pf: float,
    era: str,
    variant: str,
) -> list[dict]:
    """Build CSV rows summarizing a null distribution and its p-value.

    Args:
        dist: Aggregated null distributions.
        observed_pf: Observed pooled PF the null is tested against.
        era: Era label.
        variant: Null variant label (e.g. ``"zero-drift"``).

    Returns:
        Rows for the pooled PF p-value plus distribution quantiles.
    """
    p = permutation_pvalue(observed_pf, dist.profit_factors)
    q = np.nanpercentile(dist.profit_factors, [5, 25, 50, 75, 95]) if len(dist.profit_factors) else [np.nan] * 5
    rows = [
        {
            "section": "null",
            "era": era,
            "ticker": "POOLED",
            "variant": variant,
            "metric": "p_value",
            "value": _r(p, 4),
            "detail": f"observed PF {_r(observed_pf, 2)} vs null "
            f"(n_paths={dist.n_paths})",
        },
        {
            "section": "null",
            "era": era,
            "ticker": "POOLED",
            "variant": variant,
            "metric": "null_pf_quantiles_5_25_50_75_95",
            "value": None,
            "detail": ",".join(str(_r(x, 2)) for x in q),
        },
    ]
    if len(dist.segment_profit_factors):
        rows.append(
            {
                "section": "null",
                "era": era,
                "ticker": "POOLED",
                "variant": variant,
                "metric": "null_segment_pf_median_1y",
                "value": _r(float(np.nanmedian(dist.segment_profit_factors)), 2),
                "detail": f"n_segments={len(dist.segment_profit_factors)}",
            }
        )
    return rows


def validation_rows(
    validation: PooledValidation,
    segment_null: NullDistribution | None,
    eval_start: str,
) -> list[dict]:
    """Build CSV rows for the out-of-sample validation run.

    Args:
        validation: Pooled validation metrics.
        segment_null: Optional 1-year-segment null distribution for the
            permutation comparison (may be None).
        eval_start: Eval window start date.

    Returns:
        Pooled row, per-ticker rows, one trade-forensics row per
        validation trade, and the segment p-value when available.
    """
    rows = [
        {
            "section": "validation",
            "era": f"eval>={eval_start}",
            "ticker": "POOLED",
            "variant": "",
            "metric": "profit_factor",
            "value": _r(validation.profit_factor),
            "detail": f"n_trades={validation.n_trades} "
            f"expectancy={_r(validation.expectancy, 1)} "
            f"maxDD={_r(validation.max_drawdown_pct, 1)}",
        }
    ]
    for ticker, report in validation.per_ticker.items():
        rows.append(
            {
                "section": "validation",
                "era": f"eval>={eval_start}",
                "ticker": ticker,
                "variant": "",
                "metric": "profit_factor",
                "value": _r(report.metrics.profit_factor),
                "detail": f"n_trades={report.metrics.n_trades} "
                f"maxDD={_r(report.max_drawdown_pct, 1)}",
            }
        )
        for _, trade in report.trades.iterrows():
            rows.append(
                {
                    "section": "trade",
                    "era": f"eval>={eval_start}",
                    "ticker": ticker,
                    "variant": "",
                    "metric": "forensics",
                    "value": _r(trade["pl"], 1),
                    "detail": f"{str(trade['entry_time'])[:10]} → "
                    f"{str(trade['exit_time'])[:10]} "
                    f"{trade['entry_price']:.2f}→{trade['exit_price']:.2f} "
                    f"pl_pct={_r(trade['pl_pct'], 1)}",
                }
            )
    if segment_null is not None and len(segment_null.segment_profit_factors):
        p = permutation_pvalue(validation.profit_factor, segment_null.segment_profit_factors)
        rows.append(
            {
                "section": "validation",
                "era": f"eval>={eval_start}",
                "ticker": "POOLED",
                "variant": "segment-null",
                "metric": "p_value_1y_segment",
                "value": _r(p, 4),
                "detail": f"observed PF {_r(validation.profit_factor, 2)} vs "
                f"1y-segment null (n={len(segment_null.segment_profit_factors)})",
            }
        )
    return rows


def verdict_rows(verdict) -> list[dict]:
    """Build CSV rows for the generalization verdict.

    Args:
        verdict: GeneralizationVerdict from
            :func:`src.validation.forward.generalization_verdict`.

    Returns:
        One status row plus one row per reason.
    """
    rows = [
        {
            "section": "verdict",
            "era": "",
            "ticker": "POOLED",
            "variant": "",
            "metric": "status",
            "value": verdict.status,
            "detail": "",
        }
    ]
    for reason in verdict.reasons:
        rows.append(
            {
                "section": "verdict",
                "era": "",
                "ticker": "POOLED",
                "variant": "",
                "metric": "check",
                "value": None,
                "detail": reason,
            }
        )
    return rows


def write_results(rows: list[dict], out_dir: Path) -> Path:
    """Write validation rows to a timestamped CSV.

    Args:
        rows: Row dicts from the builders above.
        out_dir: Directory for the CSV (created if missing).

    Returns:
        Path to the written file.
    """
    from datetime import datetime

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"validation_{datetime.now():%Y%m%d_%H%M%S}.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def print_verdict(verdict) -> None:
    """Print the generalization verdict to the console.

    Args:
        verdict: GeneralizationVerdict.
    """
    print(f"\n=== GENERALIZATION VERDICT: {verdict.status} ===", flush=True)
    for reason in verdict.reasons:
        print(f"  - {reason}", flush=True)