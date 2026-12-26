"""BrokerClient adapter over the RH trading MCP server.

Bridges the synchronous :class:`BrokerClient` protocol used by the
promotion Executor/orchestrator to the async
:class:`~src.strategy.turtle_rev.rh_client.RhMcpClient` (streamable-HTTP
MCP, Pi's OAuth token store, read-only). A dedicated thread runs one
event loop holding a single MCP session; sync methods submit coroutines
via ``run_coroutine_threadsafe``.

Every method returns ``structuredContent.data`` (the promotion layer's
expected shape), stripping ``None`` arguments so optional params are
simply omitted on the wire.

Usage (CLI)::

    python -m src.sandbox.promote --tickers SPY --strategy drift \\
        --client-module src.sandbox.promotion.broker_adapter:create_broker_client

Auth errors (``RhAuthError``) propagate — sign in via ``pi mcp login``
first. This adapter is the only place that places orders; the Executor
still guards/dry-runs around it.
"""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path
from typing import Any

from src.strategy.turtle_rev.rh_client import RhMcpClient


def _clean(args: dict[str, Any]) -> dict[str, Any]:
    """Drop None values so optional params are omitted on the wire."""
    return {k: v for k, v in args.items() if v is not None}


def _unwrap(payload: Any) -> dict[str, Any]:
    """Return the ``data`` payload of an MCP structuredContent result."""
    if isinstance(payload, dict):
        data = payload.get("data")
        if isinstance(data, dict):
            return data
    return payload if isinstance(payload, dict) else {}


class McpBrokerClient:
    """Synchronous BrokerClient backed by one persistent RH MCP session.

    Args:
        url: MCP server URL.
        auth_path: Pi's OAuth token store (read-only).
        client_factory: Test seam — callable returning an async client
            with ``call_tool`` / async context-manager protocol
            (default: :class:`RhMcpClient`).
    """

    def __init__(self, url: str = "https://agent.robinhood.com/mcp/trading",
                 auth_path: Path | str | None = None,
                 client_factory: Any | None = None) -> None:
        self._url = url
        self._auth_path = Path(auth_path) if auth_path else None
        self._factory = client_factory or (lambda: RhMcpClient(url=url, auth_path=self._auth_path) if self._auth_path else RhMcpClient(url=url))
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()
        self._client: Any = None
        self._error: BaseException | None = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def __enter__(self) -> "McpBrokerClient":
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def start(self) -> None:
        """Open the MCP session on a background event-loop thread."""
        if self._thread and self._thread.is_alive():
            return
        self._ready.clear()
        self._error = None
        self._thread = threading.Thread(target=self._run_loop, daemon=True, name="rh-mcp-loop")
        self._thread.start()
        if not self._ready.wait(timeout=60):
            raise RuntimeError("RH MCP client did not start within 60s")
        if self._error is not None:
            raise self._error

    def close(self) -> None:
        """Close the session and stop the event loop."""
        if self._loop is not None and self._thread and self._thread.is_alive():
            try:
                fut = asyncio.run_coroutine_threadsafe(self._shutdown(), self._loop)
                fut.result(timeout=30)
            except Exception:  # noqa: BLE001 — teardown best-effort
                pass
        if self._thread:
            self._thread.join(timeout=30)
        self._thread = None
        self._loop = None

    async def _shutdown(self) -> None:
        if self._client is not None:
            await self._client.__aexit__(None, None, None)
            self._client = None
        self._loop.call_soon_threadsafe(self._loop.stop)

    def _run_loop(self) -> None:
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(self._open())
        except BaseException as exc:  # noqa: BLE001 — surfaced via start()
            self._error = exc
        finally:
            self._ready.set()
        if self._error is None:
            self._loop.run_forever()
        self._loop.close()

    async def _open(self) -> None:
        self._client = await self._factory().__aenter__()

    # ------------------------------------------------------------------
    # Core call
    # ------------------------------------------------------------------
    def _call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Call one RH tool and return its ``data`` payload."""
        if not self._loop or not self._thread or not self._thread.is_alive():
            self.start()
        fut = asyncio.run_coroutine_threadsafe(
            self._client.call_tool(name, _clean(arguments)), self._loop)
        return _unwrap(fut.result())

    # ------------------------------------------------------------------
    # BrokerClient protocol
    # ------------------------------------------------------------------
    def get_accounts(self) -> dict:
        return self._call("get_accounts", {})

    def get_trade_approval_setting(self, account_number: str) -> dict:
        return self._call("get_trade_approval_setting", {"account_number": account_number})

    def get_option_instruments(self, **kwargs: Any) -> dict:
        return self._call("get_option_instruments", kwargs)

    def get_option_quotes(self, instrument_ids: list[str]) -> dict:
        return self._call("get_option_quotes", {"instrument_ids": instrument_ids})

    def get_equity_quotes(self, symbols: list[str]) -> dict:
        return self._call("get_equity_quotes", {"symbols": symbols})

    def get_option_positions(self, account_number: str, **kwargs: Any) -> dict:
        return self._call("get_option_positions", {"account_number": account_number, **kwargs})

    def get_equity_positions(self, account_number: str, **kwargs: Any) -> dict:
        return self._call("get_equity_positions", {"account_number": account_number, **kwargs})

    def review_option_order(self, **kwargs: Any) -> dict:
        return self._call("review_option_order", kwargs)

    def review_equity_order(self, **kwargs: Any) -> dict:
        return self._call("review_equity_order", kwargs)

    def place_option_order(self, **kwargs: Any) -> dict:
        return self._call("place_option_order", kwargs)

    def place_equity_order(self, **kwargs: Any) -> dict:
        return self._call("place_equity_order", kwargs)

    def get_trade_approvals(self, **kwargs: Any) -> dict:
        return self._call("get_trade_approvals", kwargs)

    def get_option_orders(self, **kwargs: Any) -> dict:
        return self._call("get_option_orders", kwargs)

    def get_equity_orders(self, **kwargs: Any) -> dict:
        return self._call("get_equity_orders", kwargs)


def create_broker_client(url: str = "https://agent.robinhood.com/mcp/trading",
                         auth_path: Path | str | None = None) -> McpBrokerClient:
    """CLI factory: build + start an McpBrokerClient.

    Args:
        url: MCP server URL.
        auth_path: Pi OAuth token store (default: RhMcpClient default).

    Returns:
        Started client (call ``close()`` when done).
    """
    client = McpBrokerClient(url=url, auth_path=auth_path)
    client.start()
    return client
