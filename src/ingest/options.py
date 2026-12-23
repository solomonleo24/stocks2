"""Options-chain ingestion and vertical-spread analysis via yfinance.

Fetches listed option chains (calls/puts with IV, bid/ask, OI) from Yahoo
Finance, persists snapshots to SQLite for auditability, and provides a
small analyzer for defined-risk vertical spreads (bear call / bull put).

This module is **advisory only** — it computes payoffs and suggests
structures from live market data but never places or simulates broker
orders (see AGENTS.md: no auto-trading).

Usage::

    # Fetch + store chains for tickers (default: next ~4 expiries)
    python -m src.ingest options --tickers CHWY,CPNG

    # Analyze a bear call spread (short vertical) on a ticker
    python -m src.ingest options-spread CHWY --type bear_call --short-delta 0.30

Data model: one row per (ticker, expiration, option_type, strike, snapshot_ts).
"""

from __future__ import annotations

import logging
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

DB_NAME = "stocks.db"

# Option types we persist.
OPTION_TYPES = ("call", "put")


class OptionsStorage:
    """Persist option-chain snapshots to SQLite.

    Args:
        sqlite_path: Path to the SQLite database file. Defaults to data/stocks.db.
    """

    def __init__(self, sqlite_path: Optional[str] = None) -> None:
        self._sqlite_path = (
            Path(sqlite_path) if sqlite_path else self._default_sqlite_path()
        )
        self._init_sqlite()

    @staticmethod
    def _default_sqlite_path() -> Path:
        return Path("data") / DB_NAME

    def _init_sqlite(self) -> None:
        """Create the options table if it doesn't exist."""
        self._sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(str(self._sqlite_path)) as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS option_chains (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ticker TEXT NOT NULL,
                    expiration TEXT NOT NULL,
                    option_type TEXT NOT NULL,
                    strike REAL NOT NULL,
                    last_price REAL,
                    bid REAL,
                    ask REAL,
                    volume INTEGER,
                    open_interest INTEGER,
                    implied_volatility REAL,
                    in_the_money INTEGER,
                    spot REAL,
                    snapshot_ts TEXT NOT NULL,
                    UNIQUE (ticker, expiration, option_type, strike, snapshot_ts)
                );
                CREATE INDEX IF NOT EXISTS idx_options_lookup
                    ON option_chains (ticker, expiration, option_type);
                """
            )
            conn.commit()

    def store_chain(
        self,
        ticker: str,
        expiration: str,
        option_type: str,
        df: pd.DataFrame,
        spot: Optional[float],
        snapshot_ts: str,
    ) -> int:
        """Insert one option-type leg of a chain snapshot.

        Args:
            ticker: Underlying ticker.
            expiration: Expiration date (YYYY-MM-DD).
            option_type: "call" or "put".
            df: DataFrame with strike/lastPrice/bid/ask/volume/openInterest/
                impliedVolatility/inTheMoney columns.
            spot: Underlying spot price at snapshot time.
            snapshot_ts: ISO timestamp for this snapshot.

        Returns:
            Number of rows inserted.
        """
        rows = []
        for _, r in df.iterrows():
            strike = r.get("strike")
            if strike is None or pd.isna(strike):
                continue
            rows.append(
                (
                    ticker.upper(),
                    expiration,
                    option_type,
                    float(strike),
                    _num(r.get("lastPrice")),
                    _num(r.get("bid")),
                    _num(r.get("ask")),
                    _int(r.get("volume")),
                    _int(r.get("openInterest")),
                    _num(r.get("impliedVolatility")),
                    1 if bool(r.get("inTheMoney")) else 0,
                    spot,
                    snapshot_ts,
                )
            )
        if not rows:
            return 0
        with sqlite3.connect(str(self._sqlite_path)) as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO option_chains
                    (ticker, expiration, option_type, strike, last_price, bid, ask,
                     volume, open_interest, implied_volatility, in_the_money, spot, snapshot_ts)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            conn.commit()
        return len(rows)


    def load_latest_snapshot(self, ticker: str) -> Optional[pd.DataFrame]:
        """Load the most recent stored chain snapshot for a ticker.

        Finds the latest ``snapshot_ts`` for the ticker and returns all
        rows stored at that timestamp (calls and puts, all expirations).

        Args:
            ticker: Underlying ticker symbol.

        Returns:
            DataFrame of chain rows (columns: expiration, option_type,
            strike, last_price, bid, ask, volume, open_interest,
            implied_volatility, in_the_money, spot, snapshot_ts), or
            None if the ticker has no stored chains.
        """
        with sqlite3.connect(str(self._sqlite_path)) as conn:
            conn.row_factory = sqlite3.Row
            latest = conn.execute(
                "SELECT MAX(snapshot_ts) AS ts FROM option_chains WHERE ticker = ?",
                (ticker.upper(),),
            ).fetchone()["ts"]
            if latest is None:
                return None
            rows = conn.execute(
                "SELECT * FROM option_chains WHERE ticker = ? AND snapshot_ts = ?",
                (ticker.upper(), latest),
            ).fetchall()
        if not rows:
            return None
        return pd.DataFrame([dict(r) for r in rows])


def _num(v) -> Optional[float]:
    """Coerce a value to float, returning None for NaN/None."""
    try:
        if v is None or pd.isna(v):
            return None
        return float(v)
    except (TypeError, ValueError):
        return None


def _int(v) -> Optional[int]:
    """Coerce a value to int, returning None for NaN/None."""
    f = _num(v)
    return int(f) if f is not None else None


def select_expirations(
    ticker: str,
    target_dtes: list[float],
    tolerance: float = 7.0,
) -> list[str]:
    """Pick listed expirations nearest to target DTEs (cheap: list only).

    Fetches just the expiration date list from Yahoo (no chain data) and
    selects, per target DTE, the listed expiration within ``tolerance``
    calendar days. Needed because liquid ETFs list daily/weekly expiries
    first — "first N" never reaches 30-45 DTE monthlies.

    Args:
        ticker: Underlying ticker symbol.
        target_dtes: Desired calendar days-to-expiry values.
        tolerance: Max calendar-day distance from a target to qualify.

    Returns:
        Selected expiration dates (YYYY-MM-DD), deduplicated, in target
        order. May be empty if nothing is listed within tolerance.
    """
    from datetime import date as date_type

    import yfinance as yf

    tk = yf.Ticker(ticker.upper())
    listed = list(tk.options)
    today = date_type.today()
    selected: list[str] = []
    for target in target_dtes:
        best: Optional[str] = None
        best_dist = float(tolerance)
        for exp in listed:
            try:
                dte = (datetime.strptime(exp, "%Y-%m-%d").date() - today).days
            except ValueError:
                continue
            if dte < 0:
                continue
            dist = abs(dte - target)
            if dist <= best_dist:
                best_dist = dist
                best = exp
        if best is not None and best not in selected:
            selected.append(best)
    return selected


def fetch_chains(
    ticker: str,
    max_expirations: int = 4,
    storage: Optional[OptionsStorage] = None,
    sqlite_path: Optional[str] = None,
    expirations: Optional[list[str]] = None,
) -> dict:
    """Fetch and store option chains for a ticker.

    Args:
        ticker: Underlying ticker symbol.
        max_expirations: How many nearest expirations to fetch (ignored
            when ``expirations`` is given).
        storage: Optional pre-built OptionsStorage.
        sqlite_path: Path to SQLite db (used if storage is None).
        expirations: Explicit expiration dates to fetch (e.g. from
            :func:`select_expirations`); overrides ``max_expirations``.

    Returns:
        Summary dict with spot, expirations fetched, and row counts.
    """
    import yfinance as yf

    storage = storage or OptionsStorage(sqlite_path)
    tk = yf.Ticker(ticker.upper())
    if expirations is not None:
        expirations = expirations[:max_expirations] if max_expirations else expirations
    else:
        expirations = list(tk.options)[:max_expirations]
    spot = _num(tk.info.get("currentPrice"))
    snapshot_ts = datetime.now(timezone.utc).isoformat()

    result = {"ticker": ticker.upper(), "spot": spot, "expirations": [], "rows": 0}
    for exp in expirations:
        try:
            chain = tk.option_chain(exp)
        except Exception as e:  # pragma: no cover - network dependent
            logger.warning("option_chain failed %s %s: %s", ticker, exp, e)
            continue
        n = 0
        for otype, frame in (("call", chain.calls), ("put", chain.puts)):
            n += storage.store_chain(ticker, exp, otype, frame, spot, snapshot_ts)
        result["expirations"].append({"expiration": exp, "rows": n})
        result["rows"] += n
    return result


@dataclass
class Leg:
    """One leg of a vertical spread."""

    strike: float
    option_type: str  # "call" or "put"
    action: str  # "sell" or "buy"
    price: float  # per-share premium (mid or limit)
    oi: Optional[int]


@dataclass
class SpreadAnalysis:
    """Defined-risk vertical spread analysis."""

    ticker: str
    structure: str
    expiration: str
    spot: float
    days_to_expiry: float
    short_leg: Leg
    long_leg: Leg
    credit_debit: float  # positive = net credit received
    max_profit: float
    max_loss: float
    breakeven: float
    pop_note: str
    liquidity_note: str


def _mid(bid: Optional[float], ask: Optional[float], last: Optional[float]) -> Optional[float]:
    """Best-effort mid price."""
    if bid is not None and ask is not None and bid > 0 and ask > 0:
        return round((bid + ask) / 2, 2)
    return last


def analyze_bear_call_spread(
    ticker: str,
    expiration: str,
    short_strike: float,
    long_strike: float,
    storage: Optional[OptionsStorage] = None,
    sqlite_path: Optional[str] = None,
) -> SpreadAnalysis:
    """Analyze a bear call spread (short vertical) from stored chain data.

    A bear call spread sells a call at ``short_strike`` and buys a higher
    ``long_strike`` call, same expiration — a defined-risk bet that the
    underlying stays *below* the short strike into expiry.

    Args:
        ticker: Underlying ticker.
        expiration: Expiration date (YYYY-MM-DD).
        short_strike: Strike of the sold (lower) call.
        long_strike: Strike of the bought (higher) call.
        storage: Optional pre-built OptionsStorage.
        sqlite_path: Path to SQLite db (used if storage is None).

    Returns:
        A :class:`SpreadAnalysis` with payoff metrics.

    Raises:
        ValueError: If long_strike <= short_strike or legs missing.
    """
    if long_strike <= short_strike:
        raise ValueError("bear call spread requires long_strike > short_strike")

    storage = storage or OptionsStorage(sqlite_path)
    rows = _load_legs(storage, ticker, expiration, "call", [short_strike, long_strike])
    if short_strike not in rows or long_strike not in rows:
        missing = [s for s in (short_strike, long_strike) if s not in rows]
        raise ValueError(f"missing call legs at strikes {missing} for {ticker} {expiration}")

    short_r, long_r = rows[short_strike], rows[long_strike]
    spot = short_r.get("spot") or long_r.get("spot")
    short_mid = _mid(short_r["bid"], short_r["ask"], short_r["last_price"])
    long_mid = _mid(long_r["bid"], long_r["ask"], long_r["last_price"])
    if short_mid is None or long_mid is None:
        raise ValueError("missing bid/ask/last for one or both legs")

    credit = round(short_mid - long_mid, 2)  # net credit (sell high, buy lower)
    width = round(long_strike - short_strike, 2)
    max_profit = credit
    max_loss = round(width - credit, 2)
    breakeven = round(short_strike + credit, 2)
    dte = _days_to_expiry(expiration)

    short_leg = Leg(short_strike, "call", "sell", short_mid, short_r["open_interest"])
    long_leg = Leg(long_strike, "call", "buy", long_mid, long_r["open_interest"])

    liquidity = _liquidity_note(short_r, long_r)
    pop = _pop_note(spot, short_strike, dte, short_r["implied_volatility"])

    return SpreadAnalysis(
        ticker=ticker.upper(),
        structure="bear_call_spread",
        expiration=expiration,
        spot=spot,
        days_to_expiry=dte,
        short_leg=short_leg,
        long_leg=long_leg,
        credit_debit=credit,
        max_profit=max_profit,
        max_loss=max_loss,
        breakeven=breakeven,
        pop_note=pop,
        liquidity_note=liquidity,
    )


def _load_legs(storage: OptionsStorage, ticker: str, expiration: str, otype: str, strikes):
    """Load stored rows for the given strikes into a {strike: row} map."""
    with sqlite3.connect(str(storage._sqlite_path)) as conn:
        conn.row_factory = sqlite3.Row
        qmarks = ",".join("?" for _ in strikes)
        rows = conn.execute(
            f"""
            SELECT * FROM option_chains
            WHERE ticker = ? AND expiration = ? AND option_type = ?
              AND strike IN ({qmarks})
            ORDER BY snapshot_ts DESC
            """,
            [ticker.upper(), expiration, otype, *strikes],
        ).fetchall()
    # Keep the most recent snapshot per strike.
    out = {}
    for r in rows:
        if r["strike"] not in out:
            out[r["strike"]] = dict(r)
    return out


def _days_to_expiry(expiration: str) -> float:
    """Calendar days from now to expiration."""
    try:
        exp = datetime.strptime(expiration, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        return round((exp - datetime.now(timezone.utc)).total_seconds() / 86400, 1)
    except ValueError:
        return -1.0


def _liquidity_note(short_r: dict, long_r: dict) -> str:
    """Human-readable liquidity assessment for the two legs."""
    def leg_liq(r):
        oi = r["open_interest"] or 0
        vol = r["volume"] or 0
        bid, ask = r["bid"], r["ask"]
        spread = (ask - bid) if (bid is not None and ask is not None) else None
        return oi, vol, spread
    s_oi, s_vol, s_spread = leg_liq(short_r)
    l_oi, l_vol, l_spread = leg_liq(long_r)
    thin = (s_oi < 50 and l_oi < 50)
    wide = any(sp is not None and sp > 0.30 for sp in (s_spread, l_spread))
    notes = []
    notes.append(f"short OI={s_oi} vol={s_vol} spread={s_spread}")
    notes.append(f"long OI={l_oi} vol={l_vol} spread={l_spread}")
    if thin:
        notes.append("THIN open interest on both legs")
    if wide:
        notes.append("WIDE bid/ask (> $0.30)")
    return "; ".join(notes)


def _pop_note(spot, short_strike, dte, iv) -> str:
    """Rough probability-of-profit note from spot vs short strike and IV.

    Uses a simple normal approximation of the distance to the short strike
    in standard deviations (lognormal-ish), good enough for a guide — not
    a pricing model.
    """
    if not spot or not iv or iv <= 0:
        return "IV/spot unavailable — cannot estimate probability of profit"
    import math
    if dte <= 0:
        return "expired"
    sigma_total = iv * math.sqrt(dte / 365.0)
    if sigma_total <= 0:
        return "n/a"
    # z = how many sigmas the short strike is above spot (for a call credit spread)
    z = math.log(short_strike / spot) / sigma_total
    # P(S_T < K) approx Phi(z)
    pop = 0.5 * (1 + math.erf(z / math.sqrt(2)))
    return f"~{pop*100:.0f}% prob underlying stays below short strike (normal approx, IV={iv:.0%}, {dte:.0f}d)"