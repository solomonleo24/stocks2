"""Daily watchlist checker for the value-invest flow.

Reads ``watchlist.json`` (schema v2: typed triggers, state, event calendar,
risk block, priority, provenance) and prints a compact daily-check view.
Designed to be scanned in <1 minute each morning WITHOUT re-running the deep
dive.

Escalation rule: only triggers of type ``entry`` or ``invalidate`` escalate
(re-run the value-invest checklist, gates 1-4, for that ticker). ``info``
triggers update state or log only.

``--refresh`` computes live indicators (last price, SMA20/SMA200, RSI14,
volume ratio) via yfinance and shows them next to the file's as-of
references — moving averages must be computed at check time, never trusted
from the file.

Usage::

    python -m src.agents.watchlist             # print the daily watchlist
    python -m src.agents.watchlist --refresh   # + live indicators per ticker
    python -m src.agents.watchlist --json      # raw JSON
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

WATCHLIST_PATH = Path(__file__).resolve().parents[2] / ".agents" / "skills" / "value-invest" / "watchlist.json"


def load_watchlist(path: Path = WATCHLIST_PATH) -> dict:
    """Load the watchlist JSON.

    Args:
        path: Path to watchlist.json.

    Returns:
        Parsed watchlist dict.
    """
    with open(path) as f:
        return json.load(f)


def refresh_indicators(tickers: list[str]) -> dict[str, dict[str, Any]]:
    """Compute live indicators for the given tickers via yfinance.

    Args:
        tickers: Ticker symbols.

    Returns:
        Mapping ticker -> {last, sma20, sma200, rsi14, volume_ratio, above200}.
        Failed tickers map to an ``error`` key.
    """
    import yfinance as yf

    out: dict[str, dict[str, Any]] = {}
    for t in tickers:
        try:
            h = yf.Ticker(t).history(period="2y", interval="1d")
            c = h["Close"]
            sma20 = round(float(c.rolling(20).mean().iloc[-1]), 2)
            sma200 = round(float(c.rolling(200).mean().iloc[-1]), 2)
            delta = c.diff()
            gain = delta.clip(lower=0).rolling(14).mean()
            loss = (-delta.clip(upper=0)).rolling(14).mean()
            rsi = float(100 - 100 / (1 + gain.iloc[-1] / loss.iloc[-1]))
            vol = h["Volume"]
            avg20 = float(vol.tail(20).mean())
            last = float(c.iloc[-1])
            out[t] = {
                "last": round(last, 2),
                "sma20": sma20,
                "sma200": sma200,
                "rsi14": round(rsi, 1),
                "volume_ratio": round(float(vol.iloc[-1]) / avg20, 2) if avg20 else None,
                "above200": bool(last > sma200),
            }
        except Exception as e:  # noqa: BLE001 - keep scanning other tickers
            out[t] = {"error": str(e)}
    return out


def _render_v2_entry(entry: dict, live: dict | None, asof: str = "?") -> list[str]:
    """Render one schema-v2 watchlist entry.

    Args:
        entry: Parsed watchlist entry dict.
        live: Optional live indicator dict from refresh_indicators().
        asof: As-of date for the file's reference indicators.

    Returns:
        List of output lines.
    """
    tick = entry["ticker"]
    lines = [
        "",
        f"--- P{entry.get('priority', '?')} {tick}  [{entry.get('status', '?')}]  "
        f"{entry.get('decision', '')}  ({entry.get('direction', '')})  sector={entry.get('sector', '?')} ---",
    ]
    lines.append(f"  thesis: {entry.get('thesis', '')}")

    ind = entry.get("indicators", {})
    if ind:
        lines.append(
            f"  as-of {asof} (REFERENCE ONLY - recompute): last={ind.get('last_price')} "
            f"sma20={ind.get('sma20')} sma200={ind.get('sma200')} rsi={ind.get('rsi14')} "
            f"above200={ind.get('above_200d')}"
        )
    if live:
        if "error" in live:
            lines.append(f"  LIVE: ERROR {live['error']}")
        else:
            lines.append(
                f"  LIVE: last={live['last']} sma20={live['sma20']} sma200={live['sma200']} "
                f"rsi={live['rsi14']} vol_ratio={live['volume_ratio']} above200={live['above200']}"
            )
    if entry.get("distance_to_entry_pct") is not None:
        lines.append(f"  distance_to_entry: {entry['distance_to_entry_pct']}%")

    if entry.get("entry_plan"):
        lines.append(f"  entry: {entry['entry_plan']}")

    risk = entry.get("risk", {})
    if risk:
        bits = [f"size={risk.get('proposed_size_pct', '?')}%"]
        if risk.get("stop_level") is not None:
            bits.append(f"stop={risk['stop_level']}")
        if risk.get("target_level") is not None:
            bits.append(f"target={risk['target_level']}")
        bits.append(f"minRR={risk.get('min_reward_risk', '?')}")
        if risk.get("leverage_flag"):
            bits.append(f"FLAG: {risk['leverage_flag']}")
        lines.append("  risk: " + "  ".join(bits))

    ev = entry.get("events", {})
    if ev.get("next_earnings"):
        lines.append(f"  next_earnings: {ev['next_earnings']} (no entry +/-3 sessions)")
    for q in ev.get("quarterly_items", []):
        lines.append(f"    [event {q.get('next_check', '?')}] {q.get('item')}: {q.get('gate')}")

    lines.append("  triggers:")
    for t in entry.get("triggers", []):
        esc = "ESCALATE" if t.get("type") in ("entry", "invalidate") else "info"
        req = f"  requires: {t['requires']}" if t.get("requires") else ""
        note = f"  # {t['note']}" if t.get("note") else ""
        lines.append(
            f"    [{esc:8s}] {t['id']}: {t['metric']} {t['op']} {t['value']} "
            f"x{t.get('confirm_days', 1)}d -> {t['action']}{req}{note}"
        )

    prov = entry.get("fundamentals_provenance", [])
    for p in prov:
        lines.append(
            f"    [prov] {p['metric']}={p['value']} (as_of {p['as_of']}, "
            f"stale after {p['stale_after_days']}d)"
        )

    st = entry.get("state", {})
    if st:
        lines.append(
            f"  state: last_price={st.get('last_price')} ({st.get('last_price_asof', '?')}) "
            f"low_watermark={st.get('low_watermark')} sessions_since_low={st.get('sessions_since_low')} "
            f"last_triggered={st.get('last_triggered')}"
        )
    return lines


def _render_v1_entry(entry: dict) -> list[str]:
    """Render a legacy (schema v1) watchlist entry."""
    lines = [
        "",
        f"--- {entry['ticker']}  [{entry.get('status', '?')}]  {entry.get('decision', '')}  "
        f"({entry.get('direction', '')}) ---",
        f"  thesis: {entry.get('thesis', '')}",
        f"  options: {entry.get('options_strategy', {}).get('type', 'none')}",
    ]
    if entry.get("entry_plan"):
        lines.append(f"  entry: {entry['entry_plan']}")
    mon = entry.get("monitor", {})
    for t in mon.get("triggers", []):
        lines.append(f"    [price] {t}")
    for t in mon.get("fundamental_triggers", []):
        lines.append(f"    [fund]  {t}")
    lines.append(f"  last_reviewed: {entry.get('last_reviewed', '?')}")
    return lines


def render(wl: dict, live: dict[str, dict[str, Any]] | None = None) -> str:
    """Render a human-readable daily-check view.

    Args:
        wl: Parsed watchlist dict.
        live: Optional ticker -> live indicator mapping (from --refresh).

    Returns:
        Multi-line string.
    """
    meta = wl.get("_meta", {})
    version = meta.get("schema_version", 1)
    entries = sorted(wl.get("watchlist", []), key=lambda e: e.get("priority", 99))

    lines = [
        "=" * 70,
        f"VALUE-INVEST DAILY WATCHLIST  (generated {meta.get('generated', '?')}, "
        f"schema v{version}, indicators as-of {meta.get('indicators_asof', '?')})",
        f"Escalation: only type=entry/invalidate triggers escalate (re-run checklist). "
        "info triggers update state/log only.",
        meta.get("advisory", ""),
    ]
    if meta.get("earnings_rule"):
        lines.append(f"Earnings rule: {meta['earnings_rule']}")
    lines.append("=" * 70)

    for entry in entries:
        tick = entry["ticker"]
        live_map = (live or {}).get(tick)
        if version >= 2:
            lines.extend(_render_v2_entry(entry, live_map, meta.get("indicators_asof", "?")))
        else:
            lines.append("")
            lines.append(f"*** {tick}: schema v1 entry - upgrade to v2 (typed triggers) ***")
            lines.extend(_render_v1_entry(entry))

    lines.append("")
    lines.append("=" * 70)
    return "\n".join(lines)


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Print the value-invest daily watchlist")
    parser.add_argument("--json", action="store_true", help="Output raw JSON")
    parser.add_argument("--refresh", action="store_true",
                        help="Compute live indicators (yfinance) alongside as-of references")
    parser.add_argument("--path", default=None, help="Path to watchlist.json")
    args = parser.parse_args()

    path = Path(args.path) if args.path else WATCHLIST_PATH
    wl = load_watchlist(path)

    live = None
    if args.refresh:
        live = refresh_indicators([e["ticker"] for e in wl.get("watchlist", [])])

    if args.json:
        out = dict(wl)
        if live:
            out["_live_indicators"] = live
        print(json.dumps(out, indent=2))
    else:
        print(render(wl, live))


if __name__ == "__main__":
    main()