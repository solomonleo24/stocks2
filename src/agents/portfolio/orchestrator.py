"""The portfolio agent's daily step — wires PIT screen, fundamentals,
news, sensors, quant, allocator, and the ONE Server-A verdict call.

Reuses trade_desk building blocks (sensors via ``src.signals.sensors``,
quant case via ``build_quant_case``, decline-cause classification) and
the deterministic execution layer (``PaperPortfolio``). Every external
dependency is optional at the per-ticker level: missing data degrades to
UNCLEAR / empty news / skipped quant, never an exception.

The orchestrator is called once per trading day by
``scripts/backtest_agent.py`` with the day's data already resolved.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from dataclasses import asdict
from datetime import date as date_type
from pathlib import Path
from typing import Optional

import numpy as np

from src.agents.trade_desk import nodes as td_nodes
from src.agents.trade_desk.prompts import DECLINE_CAUSE_PROMPT, DECLINE_CAUSE_SYSTEM
from src.agents.trade_desk.state import (
    FundamentalAssessment,
    PriceWindow,
    QuantCase,
)
from src.agents.trade_desk.tools import (
    build_evidence,
    format_quant_input,
    format_snapshot_input,
    llm_json_with_retry,
    query_prior_fundamentals,
    realized_vol_annual,
    parse_llm_json,
)
from src.backtest.paper_portfolio import DayBar, Order, PaperPortfolio
from src.fundamentals.pit import ensure_history, get_fundamental_as_of
from src.screening.models import ScreenResult

from . import prompts as p
from .allocator import SizeEnvelope, allocate
from .state import DayResult, PortfolioVerdict, TickerAction, TickerAssessment

logger = logging.getLogger(__name__)

DEFAULT_DB = "data/stocks.db"

VALID_PORTFOLIO_ACTIONS = {"BUY", "ADD", "EXIT", "HOLD"}


# ====================================================================
# Pure helpers (unit-tested without LLM or I/O)
# ====================================================================

def apply_guards(
    response: Optional[dict],
    envelopes: dict[str, SizeEnvelope],
    assessments: dict[str, TickerAssessment],
    positions: dict[str, object],
    equity: float = 0.0,
) -> PortfolioVerdict:
    """Normalize + guard a parsed portfolio-verdict response. Pure Python.

    Guards (code-enforced, not left to the LLM):
        - Unparseable/missing response → all-HOLD fallback.
        - Invalid action string → HOLD.
        - size_pct clamped to the allocator envelope max_pct.
        - DISTRESS-blocked ticker with BUY/ADD → forced HOLD.
        - BUY on a held ticker → EXIT-style HOLD (adds are ADD only).
        - EXIT/HOLD on a ticker with no position → HOLD.

    Args:
        response: Parsed JSON dict from the verdict LLM call, or None.
        envelopes: Ticker → SizeEnvelope from the allocator.
        assessments: Ticker → TickerAssessment (decline causes).
        positions: Ticker → Position (open book).

    Returns:
        A guarded :class:`PortfolioVerdict`.
    """
    if response is None:
        return PortfolioVerdict(
            actions={
                t: TickerAction(
                    ticker=t, action="HOLD",
                    rationale="Verdict unavailable — LLM output unparseable.",
                    blocked=True,
                )
                for t in envelopes
            },
            portfolio_note="(unparseable — all HOLD)",
            parse_failed=True,
        )

    actions: dict[str, TickerAction] = {}
    raw_actions = response.get("actions")
    if not isinstance(raw_actions, list):
        raw_actions = []

    for item in raw_actions:
        if not isinstance(item, dict):
            continue
        ticker = str(item.get("ticker", "")).upper()
        if not ticker:
            continue
        actions[ticker] = _guard_action(item, envelopes, assessments, positions, equity)

    # Any envelope ticker the LLM omitted → HOLD.
    for ticker in envelopes:
        if ticker not in actions:
            actions[ticker] = TickerAction(
                ticker=ticker, action="HOLD",
                rationale="Omitted by verdict — default HOLD.",
                blocked=True,
            )

    return PortfolioVerdict(
        actions=actions,
        portfolio_note=str(response.get("portfolio_note", "")),
        parse_failed=False,
    )


def _deployed_pct(position: object, equity: float) -> float:
    """Estimate a held position's deployed size as % of equity.

    Args:
        position: The held Position (needs ``shares`` and ``avg_entry``).
        equity: Current equity (USD); 0 means unknowable.

    Returns:
        Deployed size as % of equity. When equity is unknown, returns 0.0
        (conservative — allows the full envelope; the fill layer
        re-verifies cash regardless).
    """
    cost = float(getattr(position, "shares", 0)) * float(getattr(position, "avg_entry", 0))
    if equity > 0:
        return cost / equity * 100.0
    return 0.0


def _guard_action(
    item: dict,
    envelopes: dict[str, SizeEnvelope],
    assessments: dict[str, TickerAssessment],
    positions: dict[str, object],
    equity: float = 0.0,
) -> TickerAction:
    """Apply deterministic guards to one verdict action item.

    Args:
        item: One raw action dict from the LLM.
        envelopes: Allocator envelopes keyed by ticker.
        assessments: Assessments keyed by ticker (decline causes).
        positions: Open book keyed by ticker.

    Returns:
        A guarded :class:`TickerAction`.
    """
    ticker = str(item.get("ticker", "")).upper()
    action = str(item.get("action", "HOLD")).upper()
    envelope = envelopes.get(ticker)
    assessment = assessments.get(ticker)
    blocked = False

    if action not in VALID_PORTFOLIO_ACTIONS:
        action, blocked = "HOLD", True

    def _opt_float(v: object) -> Optional[float]:
        try:
            return float(v) if v is not None else None
        except (TypeError, ValueError):
            return None

    size_pct = _opt_float(item.get("size_pct")) or 0.0
    conviction = min(max(_opt_float(item.get("conviction")) or 0.0, 0.0), 1.0)

    # Clamp size to the envelope (ADDs get the tighter headroom clamp
    # below — applied after position-consistency normalization).
    if action != "ADD" and envelope is not None and size_pct > envelope.max_pct:
        size_pct = envelope.max_pct
        blocked = True
    if action in {"EXIT", "HOLD"}:
        size_pct = 0.0

    # DISTRESS gate — entry blocked regardless of the LLM's answer.
    if envelope is not None and envelope.blocked and action in {"BUY", "ADD"}:
        action, size_pct, blocked = "HOLD", 0.0, True

    # Position-consistency gates.
    if action == "BUY" and ticker in positions:
        # Pyramiding: BUY on a held ticker is an add — normalize ADD.
        action = "ADD"
        blocked = True  # journal shows the normalization happened
    if action == "ADD" and ticker not in positions:
        action, blocked = "HOLD", True
    if action == "EXIT" and ticker not in positions:
        action, blocked = "HOLD", True

    # ADD sizing is incremental: the position is already deployed, so the
    # add cap is the headroom under the per-position max (0 at/over cap).
    if action == "ADD" and envelope is not None and size_pct > 0:
        held = positions.get(ticker)
        headroom = 0.0
        if held is not None and envelope.max_pct > 0:
            headroom = max(
                0.0, envelope.max_pct - _deployed_pct(held, equity),
            )
        if size_pct > headroom:
            size_pct = headroom
            blocked = True

    cited = item.get("cited_inputs") or []
    if isinstance(cited, str):
        cited = [cited]

    return TickerAction(
        ticker=ticker,
        action=action,
        size_pct=size_pct,
        conviction=conviction,
        target_price=_opt_float(item.get("target_price")),
        stop_price=_opt_float(item.get("stop_price")),
        rationale=str(item.get("rationale", "")),
        cited_inputs=[str(c) for c in cited],
        blocked=blocked,
    )


def verdict_to_orders(
    verdict: PortfolioVerdict,
    envelopes: dict[str, SizeEnvelope],
    issued_on: str,
) -> list[Order]:
    """Convert guarded verdict actions into portfolio orders.

    Args:
        verdict: Guarded portfolio verdict.
        envelopes: Allocator envelopes (for block checks).
        issued_on: Decision date (YYYY-MM-DD).

    Returns:
        List of BUY/SELL orders (EXIT → SELL; BUY/ADD → BUY; HOLD → none).
    """
    orders: list[Order] = []
    for ticker, action in sorted(verdict.actions.items()):
        if action.blocked:
            continue
        envelope = envelopes.get(ticker)
        if envelope is not None and envelope.blocked:
            continue
        if action.action == "BUY":
            orders.append(Order(ticker, "BUY", size_pct=action.size_pct,
                                rationale=action.rationale, issued_on=issued_on))
        elif action.action == "ADD":
            orders.append(Order(ticker, "ADD", size_pct=action.size_pct,
                                rationale=action.rationale,
                                issued_on=issued_on))
        elif action.action == "EXIT":
            orders.append(Order(ticker, "SELL", rationale=action.rationale,
                                issued_on=issued_on))
    return orders


# ====================================================================
# Prompt formatting
# ====================================================================

def format_candidates_block(assessments: dict[str, TickerAssessment]) -> str:
    """Format candidate assessments (quant + cause + news) for the prompt.

    Args:
        assessments: Ticker → assessment for screen candidates.

    Returns:
        Prompt-ready markdown block.
    """
    if not assessments:
        return "(no screened candidates today)"

    blocks = []
    for ticker, a in assessments.items():
        lines = [f"### {ticker}"]
        if a.screen is not None:
            lines.append(f"- Screen: drop {a.screen.metrics.get('drop_pct', 0):.1f}% "
                         f"from 3m high, close ${a.screen.metrics.get('last_close', 0):.2f}")
        lines.append(f"- Decline cause: {a.decline_cause}")
        if a.pit_metrics:
            m = a.pit_metrics
            lines.append(
                f"- PIT fundamentals (filed {m.get('filing_date', '?')}, "
                f"FY{m.get('fiscal_year_end', '?')}): "
                f"net margin {m.get('net_margin')}, debt/equity {m.get('debt_to_equity')}, "
                f"FCF margin {m.get('fcf_margin')}"
            )
        if a.quant is not None:
            qc: QuantCase = a.quant
            targets = ", ".join(f"{k}=${v:.2f}" for k, v in qc.upside_targets.items())
            lines.append(f"- Quant: price ${qc.price:.2f}, sensor {qc.sensor_id}, "
                         f"targets: {targets or 'none'}, "
                         f"P(success)={qc.p_success}, EV={qc.ev}")
        if a.snapshot_text:
            lines.append(a.snapshot_text)
        if a.news_summary:
            lines.append(f"- News:\n{a.news_summary}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def format_book_block(
    portfolio: PaperPortfolio,
    equity: float,
    assessments: dict[str, TickerAssessment],
) -> str:
    """Format the current book for the prompt.

    Args:
        portfolio: The paper portfolio.
        equity: Mark-to-market equity.
        assessments: Assessments for held tickers (context).

    Returns:
        Prompt-ready markdown block.
    """
    drawdown = (
        (equity / portfolio.peak_equity - 1.0) * 100.0
        if portfolio.peak_equity > 0 else 0.0
    )
    lines = [
        f"- Cash: ${portfolio.cash:,.0f} | Equity: ${equity:,.0f} "
        f"(peak ${portfolio.peak_equity:,.0f}, drawdown {drawdown:+.1f}%)",
        f"- Open positions: {len(portfolio.positions)}/{portfolio.max_positions}",
    ]
    for ticker, pos in sorted(portfolio.positions.items()):
        last = portfolio._last_close.get(ticker, pos.avg_entry)
        pnl = (last / pos.avg_entry - 1.0) * 100.0
        deployed_pct = (pos.cost_basis / equity * 100.0) if equity > 0 else 0.0
        lines.append(f"  - {ticker}: {pos.shares} sh @ ${pos.avg_entry:.2f} "
                     f"(since {pos.entry_date}, {pnl:+.1}%, "
                     f"{deployed_pct:.2f}% deployed of equity)")
        a = assessments.get(ticker)
        if a is not None and a.quant is not None:
            lines.append(f"    decline cause: {a.decline_cause}")
    if portfolio.is_risk_off():
        lines.append("- ⚠️ RISK-OFF: entries blocked (trailing-stop cooldown)")
    return "\n".join(lines)


def format_caps_block(envelopes: dict[str, SizeEnvelope]) -> str:
    """Format allocator envelopes as hard caps for the prompt.

    Args:
        envelopes: Ticker → SizeEnvelope.

    Returns:
        Prompt-ready markdown block.
    """
    lines = [
        f"- Max {2.0}% of equity per position; max 20 positions total.",
    ]
    for ticker, env in sorted(envelopes.items()):
        if env.blocked:
            lines.append(f"  - {ticker}: BLOCKED ({env.block_reason})")
        elif env.is_position:
            lines.append(f"  - {ticker}: ADD headroom max size_pct={env.max_pct:.2f} "
                         "(incremental — total deployment stays under the 2% cap)")
        else:
            lines.append(f"  - {ticker}: max size_pct={env.max_pct:.2f}")
    return "\n".join(lines)


# ====================================================================
# Per-ticker evidence assembly (reuses trade_desk blocks)
# ====================================================================

def classify_decline_cause(
    ticker: str,
    pit_metrics: dict,
    prior: Optional[dict],
    news_summary: str,
    base_url: str,
    model_name: str,
) -> str:
    """Classify one ticker's decline cause via Server B (reused prompt).

    Args:
        ticker: Stock ticker symbol.
        pit_metrics: PIT fundamental metrics (may be empty).
        prior: Prior-year metrics dict or None.
        news_summary: News digest (may be empty).
        base_url: Server B URL.
        model_name: Server B model name.

    Returns:
        ``"FLOW"``, ``"DISTRESS"``, or ``"UNCLEAR"``.
    """
    current = {
        k: pit_metrics.get(k)
        for k in ("gross_margin", "operating_margin", "net_margin",
                  "fcf_margin", "debt_to_equity")
    }
    evidence = build_evidence(ticker, current, prior, None, "")
    if not any(current.values()):
        evidence.append("No PIT fundamental data available — classification impossible")

    prompt_input = (
        f"Ticker: {ticker}\n"
        "NOTE: PIT fundamentals are the latest filing ON OR BEFORE the "
        "as-of date.\n"
        "\n## Fundamental evidence\n" + "\n".join(f"- {e}" for e in evidence)
        + "\n\n## Recent news\n" + (news_summary or "No news available.")
    )
    response = llm_json_with_retry(
        base_url, model_name,
        DECLINE_CAUSE_PROMPT.format(input=prompt_input),
        system_prompt=DECLINE_CAUSE_SYSTEM,
        max_retries=1,
    )
    return td_nodes.normalize_decline_cause(
        response.get("cause") if response else None
    )


def build_sensor_snapshot(
    ticker: str,
    rows: list[dict],
    as_of: str,
    price: float,
    sensor_ids: list[str],
) -> tuple[list, str, Optional[float]]:
    """Fit sensors on rows ≤ as_of and format snapshots (reuse strategy node).

    Args:
        ticker: Stock ticker symbol.
        rows: OHLCV rows (caller guarantees ≤ as_of, oldest first).
        as_of: Evaluation date.
        price: Latest close.
        sensor_ids: Enabled sensor ids.

    Returns:
        (snapshots, formatted_text, realized_vol) tuple.
    """
    from src.signals import sensors

    snapshots = []
    texts = []
    try:
        from src.technical.dataclass import Technical, TechnicalRaw

        raw = TechnicalRaw(
            ticker=ticker,
            dates=np.array([str(r["date"]) for r in rows]),
            open=np.array([float(r["open"]) for r in rows]),
            high=np.array([float(r["high"]) for r in rows]),
            low=np.array([float(r["low"]) for r in rows]),
            close=np.array([float(r["close"]) for r in rows]),
            volume=np.array([int(r["volume"]) for r in rows]),
        )
        technical = Technical.from_raw(raw)
        for sensor_id in sensor_ids:
            try:
                sensor = sensors.get(sensor_id)
                sensor.fit(technical)
                snap = sensor.snapshot(ticker, as_of, price)
                snapshots.append(snap)
                texts.append(format_snapshot_input(snap))
            except Exception as e:  # noqa: BLE001 — sensor failures vary
                logger.warning("Sensor %s failed for %s: %s", sensor_id, ticker, e)
    except Exception as e:  # noqa: BLE001 — data shape issues vary
        logger.warning("Sensor fit failed for %s: %s", ticker, e)

    vol = realized_vol_annual([float(r["close"]) for r in rows]) if rows else None
    return snapshots, "\n".join(f"- {t}" for t in texts), vol


# ====================================================================
# Journal
# ====================================================================

def journal_day(
    db_path: str,
    as_of: str,
    day_result: DayResult,
    envelopes: dict[str, SizeEnvelope],
    portfolio: PaperPortfolio,
    report_dir: Optional[Path] = None,
) -> Path:
    """Persist the day's decisions and write a markdown daily report.

    Args:
        db_path: SQLite path (portfolio_backtest_journal table).
        as_of: The day's date.
        day_result: The completed day step.
        envelopes: Allocator envelopes used.
        portfolio: Portfolio state after fills.
        report_dir: Report output directory. Defaults to
            ``src/agents/portfolio/reports``.

    Returns:
        Path to the written report.
    """
    from dataclasses import asdict as _asdict

    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(path)) as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS portfolio_backtest_journal (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT NOT NULL UNIQUE,
                ran INTEGER NOT NULL,
                risk_off INTEGER DEFAULT 0,
                equity REAL,
                cash REAL,
                n_positions INTEGER,
                verdict_json TEXT,
                envelopes_json TEXT,
                fills_json TEXT
            );
        """)
        conn.execute(
            """
            INSERT OR REPLACE INTO portfolio_backtest_journal
                (date, ran, risk_off, equity, cash, n_positions,
                 verdict_json, envelopes_json, fills_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                as_of,
                int(day_result.ran),
                int(day_result.risk_off_triggered),
                day_result.equity,
                portfolio.cash,
                len(portfolio.positions),
                json.dumps(_asdict(day_result.verdict)) if day_result.verdict else None,
                json.dumps({t: _asdict(e) for t, e in envelopes.items()}),
                json.dumps([_asdict(f) for f in day_result.fills]),
            ),
        )
        conn.commit()

    report_dir = report_dir or (Path(__file__).parent / "reports")
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / f"{as_of}_portfolio.md"
    report_path.write_text(_render_report(as_of, day_result, envelopes, portfolio))
    logger.info("Journal + report written for %s", as_of)
    return report_path


def _render_report(
    as_of: str,
    day_result: DayResult,
    envelopes: dict[str, SizeEnvelope],
    portfolio: PaperPortfolio,
) -> str:
    """Render the daily markdown report.

    Args:
        as_of: The day's date.
        day_result: Completed day step.
        envelopes: Allocator envelopes.
        portfolio: Post-fill portfolio.

    Returns:
        Markdown report string.
    """
    lines = [f"# Portfolio Backtest — {as_of}"]
    lines.append(f"\n**Equity:** ${day_result.equity:,.0f} | "
                 f"**Cash:** ${portfolio.cash:,.0f} | "
                 f"**Positions:** {len(portfolio.positions)}")
    if day_result.risk_off_triggered:
        lines.append("\n⚠️ **TRAILING STOP FIRED — full liquidation queued, entries paused**")
    if not day_result.ran:
        lines.append("\n_Quiet day — no candidates and no open positions; agent did not run._")
        return "\n".join(lines)

    if day_result.candidates:
        lines.append("\n## Candidates")
        for r in day_result.candidates:
            lines.append(f"- **{r.ticker}**: {r.reason}")

    if day_result.verdict:
        lines.append(f"\n## Verdict — {day_result.verdict.portfolio_note}")
        for ticker, action in sorted(day_result.verdict.actions.items()):
            flag = " ⚠️ blocked" if action.blocked else ""
            lines.append(f"\n### {ticker}: {action.action}{flag} "
                         f"(size {action.size_pct:.2f}%, conviction {action.conviction:.0%})")
            if action.rationale:
                lines.append(f"- {action.rationale}")
            if action.cited_inputs:
                lines.append("- Cited: " + "; ".join(action.cited_inputs))

    if day_result.fills:
        lines.append("\n## Fills (today, at open)")
        for f in day_result.fills:
            lines.append(f"- {f.side} {f.shares} × {f.ticker} @ ${f.price:.2f}")

    lines.append("\n## Book")
    for ticker, pos in sorted(portfolio.positions.items()):
        lines.append(f"- {ticker}: {pos.shares} sh @ ${pos.avg_entry:.2f} "
                     f"(since {pos.entry_date})")
    return "\n".join(lines)


# ====================================================================
# The daily step
# ====================================================================

class PortfolioOrchestrator:
    """Owns the portfolio and runs one agent decision per trigger day.

    Args:
        portfolio: The paper portfolio (state + execution).
        db_path: SQLite path for PIT/news/journal storage.
        base_url_a: Server A URL (portfolio verdict).
        model_name_a: Server A model name.
        base_url_b: Server B URL (decline-cause classification).
        model_name_b: Server B model name.
        sensor_ids: Enabled sensor ids.
        news_days: News lookback days per ticker.
        lazy_backfill: When True, trigger EDGAR history backfill on thin
            tickers (first touch only — cache makes later calls no-ops).
    """

    def __init__(
        self,
        portfolio: PaperPortfolio,
        db_path: str = DEFAULT_DB,
        base_url_a: str = "http://localhost:8080/v1",
        model_name_a: str = "",
        base_url_b: str = "http://localhost:8081/v1",
        model_name_b: str = "",
        sensor_ids: Optional[list[str]] = None,
        news_days: int = 7,
        lazy_backfill: bool = True,
    ) -> None:
        self.portfolio = portfolio
        self.db_path = db_path
        self.base_url_a = base_url_a
        self.model_name_a = model_name_a
        self.base_url_b = base_url_b
        self.model_name_b = model_name_b
        self.sensor_ids = sensor_ids or ["log_regression_bands"]
        self.news_days = news_days
        self.lazy_backfill = lazy_backfill

    def run_day(
        self,
        as_of: str,
        rows_by_ticker: dict[str, list[dict]],
        candidates: list[ScreenResult],
        next_day_rows: Optional[dict[str, list[dict]]] = None,
    ) -> DayResult:
        """Run the full agent loop for one trading day.

        Args:
            as_of: The day's date (YYYY-MM-DD).
            rows_by_ticker: Ticker → OHLCV rows ≤ as_of (full history).
            candidates: PIT screen passers for the day.
            next_day_rows: Ticker → OHLCV rows for the NEXT trading day
                (orders fill at their open). None = no fills possible.

        Returns:
            The :class:`DayResult` (also journaled).
        """
        self.portfolio.last_date = as_of
        day_bars = {
            t: DayBar(t, as_of, float(rows[-1]["open"]), float(rows[-1]["close"]))
            for t, rows in rows_by_ticker.items() if rows
        }

        # 1. Mark to market + trailing stop.
        equity = self.portfolio.mark_to_market(day_bars)
        risk_off = self.portfolio.check_trailing_stop()

        positions = self.portfolio.open_tickers()
        if not candidates and not positions and not risk_off:
            result = DayResult(date=as_of, ran=False, equity=equity)
            self.portfolio.save()
            return result

        # 2. Assemble per-ticker evidence for candidates + positions.
        assess_tickers = sorted(
            {c.ticker for c in candidates} | set(positions)
        )
        assessments = self._assess_tickers(as_of, rows_by_ticker, candidates,
                                           assess_tickers)

        # 3. Allocate envelopes (hard caps).
        envelopes = allocate(
            candidates,
            {t: a.decline_cause for t, a in assessments.items()},
            self.portfolio.positions,
            self.portfolio,
            equity,
        )

        # 4. ONE portfolio verdict call (Server A).
        verdict = self._portfolio_verdict(as_of, assessments, envelopes)

        # 5. Convert to orders; fill at next open.
        orders = verdict_to_orders(verdict, envelopes, as_of)
        if risk_off:
            # Trailing stop already queued liquidations; no new orders.
            orders = [o for o in orders if o.side == "SELL"]
        self.portfolio.submit(orders)

        fills = []
        if next_day_rows:
            next_bars = {
                t: DayBar(t, rows[-1]["date"], float(rows[-1]["open"]),
                          float(rows[-1]["close"]))
                for t, rows in next_day_rows.items() if rows
            }
            sector_map = {
                t: str((rows[-1].get("metadata") or {}).get("sector", ""))
                for t, rows in rows_by_ticker.items() if rows
            }
            fills = self.portfolio.execute_next_open(next_bars, sector_map)

        equity_after = self.portfolio.equity({t: b.close for t, b in day_bars.items()})
        result = DayResult(
            date=as_of,
            ran=True,
            risk_off_triggered=risk_off,
            candidates=candidates,
            verdict=verdict,
            fills=fills,
            equity=equity_after,
        )

        # 6. Journal + report.
        closes = {t: bar.close for t, bar in day_bars.items()}
        result.equity = self.portfolio.equity(closes)
        result.report_path = str(
            journal_day(self.db_path, as_of, result, envelopes, self.portfolio)
        )
        self.portfolio.save()
        return result

    # ------------------------------------------------------------------

    def _assess_tickers(
        self,
        as_of: str,
        rows_by_ticker: dict[str, list[dict]],
        candidates: list[ScreenResult],
        tickers: list[str],
    ) -> dict[str, TickerAssessment]:
        """Assemble PIT fundamentals, news, causes, and quant per ticker."""
        screen_by_ticker = {c.ticker: c for c in candidates}
        assessments: dict[str, TickerAssessment] = {}

        for ticker in tickers:
            rows = rows_by_ticker.get(ticker) or []
            assessment = TickerAssessment(
                ticker=ticker, screen=screen_by_ticker.get(ticker),
            )

            if self.lazy_backfill:
                ensure_history(ticker, db_path=self.db_path)

            # PIT fundamentals (no EDGAR in the read path).
            try:
                fund = get_fundamental_as_of(ticker, as_of, db_path=self.db_path)
                if fund:
                    assessment.pit_metrics = fund
            except Exception as e:  # noqa: BLE001
                logger.warning("PIT fundamentals failed for %s: %s", ticker, e)

            # News (cache read-through; empty when unavailable).
            try:
                from src.finnhub_news.storage import get_cached_news_as_result

                news = get_cached_news_as_result(
                    ticker, self.news_days, as_of, db_path=self.db_path,
                )
                if news and news.articles:
                    from src.finnhub_news.tools import format_company_news_for_sentiment
                    assessment.news_summary = format_company_news_for_sentiment(news)
            except Exception as e:  # noqa: BLE001
                logger.debug("News lookup failed for %s: %s", ticker, e)

            # Decline cause (Server B) — skip when the LLM is unconfigured.
            if self.base_url_b and self.model_name_b:
                try:
                    prior = query_prior_fundamentals(self.db_path, ticker)
                    assessment.decline_cause = classify_decline_cause(
                        ticker, assessment.pit_metrics, prior,
                        assessment.news_summary,
                        self.base_url_b, self.model_name_b,
                    )
                except Exception as e:  # noqa: BLE001
                    logger.warning("Decline-cause failed for %s: %s", ticker, e)

            # Sensors + quant (deterministic).
            if rows:
                price = float(rows[-1]["close"])
                snaps, snap_text, vol = build_sensor_snapshot(
                    ticker, rows, as_of, price, self.sensor_ids,
                )
                assessment.snapshot_text = snap_text
                snap = td_nodes.pick_actionable(snaps)
                if snap is not None:
                    fund_assessment = FundamentalAssessment(
                        ticker=ticker,
                        decline_cause=assessment.decline_cause,
                        advisory=True,
                    )
                    base_rates = td_nodes.get_base_rate_provider().query(
                        td_nodes.snap_features(snap)
                    )
                    assessment.quant = td_nodes.build_quant_case(
                        ticker, snap, fund_assessment, base_rates, vol,
                    )

            assessments[ticker] = assessment

        return assessments

    def _portfolio_verdict(
        self,
        as_of: str,
        assessments: dict[str, TickerAssessment],
        envelopes: dict[str, SizeEnvelope],
    ) -> PortfolioVerdict:
        """Make the ONE Server-A verdict call and guard its output."""
        candidate_assessments = {
            t: a for t, a in assessments.items() if a.screen is not None
        }
        prompt = p.PORTFOLIO_VERDICT_PROMPT.format(
            candidates=format_candidates_block(candidate_assessments),
            book=format_book_block(self.portfolio, self.portfolio.equity(), assessments),
            caps=format_caps_block(envelopes),
            extra=f"(as-of date: {as_of})",
        )

        response = None
        if self.base_url_a and self.model_name_a:
            response = llm_json_with_retry(
                self.base_url_a, self.model_name_a,
                prompt,
                system_prompt=p.PORTFOLIO_VERDICT_SYSTEM,
                max_retries=2,
                temperature=0.1,
            )
        else:
            logger.warning("Server A not configured — all-HOLD verdict")

        return apply_guards(
            response, envelopes, assessments, self.portfolio.positions,
            equity=self.portfolio.equity(),
        )