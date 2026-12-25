"""Robinhood MCP client for the turtle watchdog — programmatic MCP over
streamable HTTP (plan W1).

The watchdog needs Robinhood bars without Pi in the loop, so it speaks the
MCP protocol directly to ``https://agent.robinhood.com/mcp/trading`` using
the ``mcp`` Python SDK. Authentication reuses Pi's OAuth flow: the access
/ refresh tokens Pi stored in ``~/.pi/agent/mcp-auth.json`` are read
**read-only** — this module never writes the auth file. Token handling:

- use the stored access token while it is valid;
- near expiry (or on a 401), refresh the token in memory via the
  authorization server's token endpoint (public client, refresh_token
  grant);
- on a 401, first re-read the auth file (Pi may have refreshed it itself)
  before falling back to an in-memory refresh;
- if both fail, raise :class:`RhAuthError` — the watchdog stops cleanly
  and writes the ``daemon_error`` marker (plan W10).

Usage::

    client = RhMcpClient()
    async with client:
        bars = await client.historicals("SPY", start, end,
                                        interval="5minute")

Advisory only — read-only tools; never places orders (AGENTS.md).
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx2
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.shared.exceptions import MCPError

logger = logging.getLogger(__name__)

#: Default Robinhood trading MCP endpoint (matches ~/.pi/agent/mcp.json).
RH_MCP_URL = "https://agent.robinhood.com/mcp/trading"

#: Pi's OAuth token store (read-only — never written by this module).
DEFAULT_AUTH_PATH = Path.home() / ".pi" / "agent" / "mcp-auth.json"

#: Refresh the access token this many seconds before it expires.
REFRESH_SKEW_SECONDS = 120

#: Retry once after a token refresh / auth-file reload on 401.
_MAX_AUTH_RETRIES = 1


class RhAuthError(RuntimeError):
    """Robinhood MCP authentication is unusable (dead token, no refresh).

    Raised when neither the stored token nor an in-memory refresh yields
    a working credential — the watchdog treats this as fatal and stops
    with the ``daemon_error`` marker (plan W10).
    """


@dataclass(frozen=True)
class RhCredentials:
    """One read of Pi's OAuth token store for the RH trading server.

    Attributes:
        access_token: Current bearer token.
        refresh_token: Refresh token for in-memory renewal (may be None).
        token_endpoint: Authorization server token endpoint URL.
        client_id: OAuth client id Pi registered with.
        expires_at: Epoch seconds the access token expires (0 = unknown).
    """

    access_token: str
    refresh_token: str | None
    token_endpoint: str | None
    client_id: str | None
    expires_at: float


def load_credentials(auth_path: Path | str = DEFAULT_AUTH_PATH,
                     server_url: str = RH_MCP_URL) -> RhCredentials:
    """Read the RH OAuth credentials from Pi's token store (read-only).

    Args:
        auth_path: Pi's ``mcp-auth.json`` location.
        server_url: The RH trading MCP URL to match against.

    Returns:
        :class:`RhCredentials` for the matching server entry.

    Raises:
        RhAuthError: If the file is missing/unparseable or holds no entry
            for ``server_url``.
    """
    path = Path(auth_path)
    try:
        blob = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise RhAuthError(f"cannot read RH auth store {path}: {exc}") from exc

    entry = None
    for key, value in blob.items():
        if isinstance(value, dict) and value.get("serverUrl") == server_url:
            entry = value
            break
    if entry is None:
        raise RhAuthError(
            f"no entry for {server_url!r} in {path} — sign in to the "
            f"Robinhood MCP in Pi first (pi mcp login)"
        )

    tokens = entry.get("tokens") or {}
    access = tokens.get("access_token")
    if not access:
        raise RhAuthError(f"{path}: entry for RH has no access_token")

    expires_at = 0.0
    raw_expiry = entry.get("tokensExpireAt")
    if isinstance(raw_expiry, (int, float)) and raw_expiry > 0:
        # Pi stores epoch millis; tolerate epoch seconds too.
        expires_at = float(raw_expiry) / 1000.0 if raw_expiry > 1e12 else float(raw_expiry)

    discovery = entry.get("discovery") or {}
    meta = (discovery.get("authorizationServerMetadata") or {})
    client = entry.get("clientInformation") or {}
    return RhCredentials(
        access_token=str(access),
        refresh_token=tokens.get("refresh_token"),
        token_endpoint=meta.get("token_endpoint"),
        client_id=client.get("client_id"),
        expires_at=expires_at,
    )


def _refresh_in_memory(creds: RhCredentials) -> RhCredentials:
    """Exchange the refresh token for a new access token (in memory only).

    Posts ``grant_type=refresh_token`` to the authorization server's token
    endpoint. The result is never written back to Pi's auth file (W1).

    Args:
        creds: Credentials holding the refresh token.

    Returns:
        Updated :class:`RhCredentials` with the new access token.

    Raises:
        RhAuthError: If refresh is impossible or the server rejects it.
    """
    if not creds.refresh_token or not creds.token_endpoint or not creds.client_id:
        raise RhAuthError("no refresh_token/token_endpoint/client_id — cannot renew")
    resp = httpx2.post(
        creds.token_endpoint,
        data={
            "grant_type": "refresh_token",
            "refresh_token": creds.refresh_token,
            "client_id": creds.client_id,
        },
        timeout=15.0,
    )
    if resp.status_code != 200:
        raise RhAuthError(
            f"token refresh rejected: HTTP {resp.status_code} {resp.text[:200]}"
        )
    body = resp.json()
    access = body.get("access_token")
    if not access:
        raise RhAuthError("token refresh returned no access_token")
    expires_in = float(body.get("expires_in", 3600))
    return RhCredentials(
        access_token=str(access),
        refresh_token=body.get("refresh_token") or creds.refresh_token,
        token_endpoint=creds.token_endpoint,
        client_id=creds.client_id,
        expires_at=time.time() + expires_in,
    )


def _parse_call_result(result: Any) -> Any:
    """Extract the structured payload from an MCP ``call_tool`` result.

    Prefers ``structuredContent``; falls back to JSON-parsing the first
    text content block.

    Args:
        result: The SDK's ``CallToolResult``.

    Returns:
        The parsed payload dict.

    Raises:
        RuntimeError: If the result is an error or carries no payload.
    """
    if getattr(result, "isError", False):
        text = ""
        for block in getattr(result, "content", []) or []:
            text += getattr(block, "text", "") or ""
        raise RuntimeError(f"RH tool error: {text[:500]}")
    structured = getattr(result, "structuredContent", None)
    if structured is not None:
        return structured
    for block in getattr(result, "content", []) or []:
        text = getattr(block, "text", "") or ""
        if text:
            try:
                return json.loads(text)
            except json.JSONDecodeError:
                continue
    raise RuntimeError("RH tool result carried no parseable payload")


class RhMcpClient:
    """Async streamable-HTTP MCP client for the Robinhood trading server.

    Connects on ``__aenter__`` with Pi's stored bearer token, refreshes
    in memory near expiry, and reloads the auth file (then refreshes) on
    a 401 — without ever writing Pi's token store (plan W1).

    Args:
        url: MCP server URL.
        auth_path: Pi's OAuth token store (read-only).
        server_url: URL key to match in the auth store.

    Example:
        >>> async with RhMcpClient() as client:
        ...     bars = await client.historicals("SPY", "2026-12-24T14:30:00Z")
    """

    def __init__(
        self,
        url: str = RH_MCP_URL,
        auth_path: Path | str = DEFAULT_AUTH_PATH,
        server_url: str = RH_MCP_URL,
    ) -> None:
        self.url = url
        self.auth_path = Path(auth_path)
        self.server_url = server_url
        self._session: ClientSession | None = None
        self._creds: RhCredentials | None = None
        self._cm: Any = None
        self._session_cm: Any = None

    # --- Lifecycle ---------------------------------------------------------

    async def __aenter__(self) -> "RhMcpClient":
        await self._connect()
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self._close()

    async def _connect(self) -> None:
        """(Re)connect the MCP session with fresh credentials."""
        await self._close()
        self._creds = load_credentials(self.auth_path, self.server_url)
        if self._creds.expires_at and time.time() > self._creds.expires_at - REFRESH_SKEW_SECONDS:
            self._creds = _refresh_in_memory(self._creds)
        http_client = httpx2.AsyncClient(
            headers={"Authorization": f"Bearer {self._creds.access_token}"}
        )
        self._cm = streamable_http_client(self.url, http_client=http_client)
        read_stream, write_stream = await self._cm.__aenter__()
        self._session_cm = ClientSession(read_stream, write_stream)
        self._session = await self._session_cm.__aenter__()
        await self._session.initialize()

    async def _close(self) -> None:
        """Tear down the current session (best-effort)."""
        for cm in (self._session_cm, self._cm):
            if cm is not None:
                try:
                    await cm.__aexit__(None, None, None)
                except Exception:  # noqa: BLE001 — teardown is best-effort
                    logger.debug("RH MCP teardown error", exc_info=True)
        self._session = None
        self._session_cm = None
        self._cm = None

    # --- Tool calls ----------------------------------------------------------

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        """Call an RH MCP tool, retrying once on auth failure.

        Args:
            name: RH tool name (e.g. ``get_equity_historicals``).
            arguments: Tool arguments.

        Returns:
            The parsed tool payload (structuredContent or text JSON).

        Raises:
            RhAuthError: If auth fails even after reload + refresh.
            RuntimeError: On a tool-level error or unparsable result.
        """
        if self._session is None:
            raise RuntimeError("RhMcpClient is not connected")
        for attempt in range(_MAX_AUTH_RETRIES + 1):
            try:
                result = await self._session.call_tool(name, arguments)
                return _parse_call_result(result)
            except MCPError as exc:
                message = str(exc)
                auth_failure = "401" in message or "unauthoriz" in message.lower()
                if not auth_failure or attempt >= _MAX_AUTH_RETRIES:
                    raise
                logger.warning("RH MCP 401 — reloading auth / refreshing (attempt %d)",
                               attempt + 1)
                # Re-read Pi's file first (Pi may have refreshed it), then
                # fall back to an in-memory refresh.
                try:
                    self._creds = load_credentials(self.auth_path, self.server_url)
                    await self._connect()
                except RhAuthError:
                    self._creds = _refresh_in_memory(load_credentials(
                        self.auth_path, self.server_url))
                    await self._connect()
        raise RhAuthError("unreachable")

    async def historicals(
        self,
        symbol: str,
        start_time: str,
        end_time: str | None = None,
        interval: str = "5minute",
        bounds: str = "regular",
        adjustment_type: str = "none",
    ) -> list[dict]:
        """Fetch OHLCV bars via ``get_equity_historicals``.

        Maps the RH wire fields (``open_price``/``high_price``/…) to the
        turtle_rev bar record shape (``open``/``high``/…) used by
        :func:`src.strategy.turtle_rev.daily.merge_bars`.

        Args:
            symbol: Uppercase ticker.
            start_time: RFC3339 UTC start (inclusive).
            end_time: RFC3339 UTC end (None → now).
            interval: ``5minute`` or ``day`` (RH fixed intervals).
            bounds: Session bounds (``regular`` = RTH).
            adjustment_type: ``none`` (raw prices — matches the state
                machine's expectations).

        Returns:
            List of bar dicts: ``begins_at``, ``open``, ``high``, ``low``,
            ``close``, ``volume`` (+ ``interpolated`` when present).
        """
        payload = await self.call_tool(
            "get_equity_historicals",
            {
                "symbols": [symbol],
                "start_time": start_time,
                **({"end_time": end_time} if end_time else {}),
                "interval": interval,
                "bounds": bounds,
                "adjustment_type": adjustment_type,
            },
        )
        results = ((payload.get("data") or {}).get("results")) or []
        bars: list[dict] = []
        for entry in results:
            for bar in entry.get("bars") or []:
                if bar is None:
                    continue
                mapped: dict = {
                    "begins_at": bar["begins_at"],
                    "open": float(bar["open_price"]),
                    "high": float(bar["high_price"]),
                    "low": float(bar["low_price"]),
                    "close": float(bar["close_price"]),
                    "volume": float(bar.get("volume") or 0),
                }
                if bar.get("interpolated") is not None:
                    mapped["interpolated"] = bool(bar["interpolated"])
                bars.append(mapped)
        return bars