"""Report rendering: markdown + JSON for one run or a sweep."""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import date as date_type
from pathlib import Path

from src.sandbox.analysis.metrics import Metrics
from src.sandbox.engine.harness import Result


def result_to_json(result: Result, metrics: Metrics | None = None) -> dict:
    """Serializable dict for a result (+ optional metrics).

    Args:
        result: The run result.
        metrics: Optional computed metrics.

    Returns:
        JSON-ready dict.
    """
    payload: dict = {
        "config": result.config,
        "data_version": result.data_version,
        "final_equity": round(result.final_equity, 2),
        "equity_curve": [[d.isoformat(), round(e, 2)] for d, e in result.equity_curve],
        "fills": [
            {
                "date": f.date.isoformat(),
                "instrument": str(f.instrument),
                "qty": f.qty,
                "price": round(f.price, 4),
                "commission": round(f.commission, 2),
                "tag": f.tag,
            }
            for f in result.fills
        ],
        "trade_pnl": {tag: round(pnl, 2) for tag, pnl in result.trade_pnl.items()},
        "rejected": [
            {"date": r.date.isoformat(), "reason": r.reason, "tag": r.order.tag}
            for r in result.rejected
        ],
        "margin_breaches": len([e for e in result.margin_events if e.breached]),
    }
    if metrics is not None:
        payload["metrics"] = metrics.to_dict()
    return payload


def render_markdown(result: Result, metrics: Metrics | None = None) -> str:
    """Render a human-readable markdown report.

    Args:
        result: The run result.
        metrics: Optional computed metrics.

    Returns:
        Markdown string.
    """
    cfg = result.config
    lines = [
        f"# Sandbox run — {cfg['symbol']} {cfg['start']} → {cfg['end']}",
        "",
        f"Data version: {result.data_version} · final equity: "
        f"${result.final_equity:,.2f} (start ${cfg['initial_cash']:,.2f})",
        "",
    ]
    if metrics is not None:
        m = metrics.to_dict()
        lines += [
            "## Metrics",
            "",
            f"- CAGR: {m['cagr']:.2%} (buy-and-hold: {m['bh_cagr']:.2%})",
            f"- Max drawdown: {m['max_drawdown']:.2%}",
            f"- Sharpe: {m['sharpe']:.2f}",
            f"- Win rate: {m['win_rate']:.1%} over {m['n_trades']} trades",
            f"- Avg win: ${m['avg_win']:,.2f} · Avg loss: ${m['avg_loss']:,.2f}",
            f"- Peak collateral: ${m['peak_collateral']:,.2f}",
            "",
        ]
    lines += [
        "## Trade P&L (by tag)",
        "",
    ]
    pnl = result.trade_pnl
    if pnl:
        lines.append("| Tag | P&L |")
        lines.append("|---|---|")
        for tag, value in sorted(pnl.items(), key=lambda kv: -abs(kv[1])):
            lines.append(f"| {tag} | ${value:,.2f} |")
    else:
        lines.append("_No trades._")
    lines += ["", "## Rejected orders", ""]
    if result.rejected:
        for r in result.rejected:
            lines.append(f"- {r.date.isoformat()} `{r.order.tag}`: {r.reason}")
    else:
        lines.append("_None._")
    lines += [
        "",
        "> Synthetic BS pricing tests strategy logic and relative behavior —",
        "> not evidence of real profitability.",
        "",
    ]
    return "\n".join(lines)


def write_report(
    result: Result,
    metrics: Metrics | None,
    out_dir: Path,
    name: str,
) -> tuple[Path, Path]:
    """Write markdown + JSON reports.

    Args:
        result: The run result.
        metrics: Optional computed metrics.
        out_dir: Output directory (created if missing).
        name: Report basename.

    Returns:
        ``(md_path, json_path)``.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / f"{name}.md"
    json_path = out_dir / f"{name}.json"
    md_path.write_text(render_markdown(result, metrics))
    json_path.write_text(json.dumps(result_to_json(result, metrics), indent=2, default=str))
    return md_path, json_path