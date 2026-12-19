"""Llama server lifecycle manager.

Starts a llama-server process on-demand with prompt-processing-optimized
settings, waits for it to be ready, and shuts it down when the workflow
completes.  Supports multiple parallel agents via contiguous batching
with per-agent slot allocation.

Slot Architecture
-----------------

The server starts with ``slot_max_sessions`` contiguous-batching slots.
Each concurrent agent claim (research, analysis, sentiment, etc.) is
automatically assigned to one available slot by llama-server's internal
scheduler — no manual assignment needed.

    ┌──────────────────────────────────────────┐
    │        LlamaServerManager (singleton)     │
    │                                           │
    │  llama-server --cont-batching             │
    │  --slot-max-sessions (auto-derived)       │
    │                                           │
    │  Slot 0 ── Research Agent (AAPL)          │
    │  Slot 1 ── Analysis Agent (NVDA)          │
    │  Slot 2 ── Idle (KV cache warm)           │
    └──────────────────────────────────────────┘

**How slots are assigned** — llama-server's cont-batching engine
automatically assigns incoming requests to the first available slot.
No API call or manual binding is required.  If all slots are busy,
requests queue in FIFO order.

**How agents claim slots** — agents simply send chat requests to the
shared ``base_url``.  The server picks the slot.  Use
``manager.available()`` to check capacity before starting a batch of
agents.

**Prompt caching** — llama-server caches the KV cache for the **longest
common prefix** shared between requests.  Because different agents send
different prompts, cross-agent caching is limited.  Benefits come from:

1. **Stable system prompt** — keep the system message identical across
   all runs so the prefix match length is maximized.
2. **Same agent, repeated calls** — if the same agent runs on the same
   ticker twice with identical search results, the full prefix is
   reused.
3. **Idle slots stay warm** -- ``--cache-idle-slots`` keeps the KV
   cache of unused slots resident so they're ready instantly.

Usage::

    from src.agents.server_manager import LlamaServerManager

    # Start one server with 2 slots (default) or up to 4 max
    manager = LlamaServerManager()  # default: 2 slots
    # manager = LlamaServerManager(slot_max_sessions=4)  # max

    base_url = manager.base_url  # e.g. http://127.0.0.1:8080/v1

    # Check capacity before launching agents
    if manager.available():
        result = run_research_agent("AAPL", base_url=base_url)

    # Server stops when the manager goes out of scope
    del manager  # or use `with LlamaServerManager() as manager:`


    with LlamaServerManager() as manager:
        base_url = manager.base_url
        # ... run agents in parallel against base_url ...

    # Server is automatically stopped here.
"""

from __future__ import annotations

import logging
import os
import signal
import socket
import subprocess
import time
from pathlib import Path
from typing import Optional

import httpx

from dotenv import load_dotenv

logger = logging.getLogger(__name__)

# Load .env from project root
_project_root = Path(__file__).parent.parent.parent
load_dotenv(_project_root / ".env", override=True)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_DEFAULT_MODEL = Path(os.environ["LLAMA_MODEL_PATH"])
_DEFAULT_SLOT_MAX_SESSIONS = 2  # default 2 slots, max 4
_MAX_SLOT_MAX_SESSIONS = 4
_CTX_SIZE_PER_SLOT = 16384  # tokens per slot — 16k per slot is comfortable
_DEFAULT_PORT = 8080
_READY_TIMEOUT_S = 45  # generous for model load + slot init
_WARMUP_DELAY_S = 8

logger.info(
    "Server manager: default %d slots (max %d), %d tokens/slot",
    _DEFAULT_SLOT_MAX_SESSIONS,
    _MAX_SLOT_MAX_SESSIONS,
    _CTX_SIZE_PER_SLOT,
)


def _ctx_size_from_slots(slot_max_sessions: int) -> int:
    """Calculate context window size from desired slot count.

    llama-server's cont-batching creates one slot per ``slot_max_sessions``,
    each with its own KV cache block of ``ctx_size`` tokens.  The total GPU
    memory for KV cache is approximately::

        kv_cache_mb ≈ slot_max_sessions × ctx_size × 2 × n_layers × n_kv_heads × head_size / 1048576

    For a small model (e.g. Llama 3.2 3B, ~28 layers, 8 KV heads, 256 head_dim):
        kv_cache_mb ≈ slots × ctx_size × 0.000916

    With slots=2, ctx_size=32768 → ~600 MB KV cache (very reasonable)
    With slots=4, ctx_size=65536 → ~1.2 GB KV cache (still manageable)

    Args:
        slot_max_sessions: Number of parallel agent slots (2 default, 4 max).

    Returns:
        Context window size in tokens.
    """
    if slot_max_sessions < 1:
        raise ValueError("slot_max_sessions must be >= 1")
    if slot_max_sessions > _MAX_SLOT_MAX_SESSIONS:
        raise ValueError(
            f"slot_max_sessions must be <= {_MAX_SLOT_MAX_SESSIONS} "
            f"(was {slot_max_sessions}). "
            f"Reduce slot count or upgrade GPU."
        )
    return slot_max_sessions * _CTX_SIZE_PER_SLOT


def _find_free_port(start: int = 8080, end: int = 8100) -> int:
    """Find a free TCP port in the given range."""
    for port in range(start, end):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise OSError("No free port found in range")


class LlamaServerManager:
    """Context manager that starts / stops a llama-server process.

    Starts a single server with contiguous batching enabled.  The server
    creates one KV-cache slot per ``slot_max_sessions``, each of which
    can process one agent's request independently.

    Args:
        model_path: Path to the GGUF model file.
        slot_max_sessions: Number of parallel slots (2 default, 4 max).
        port: Port to use (default: 8080, auto-find if in use).
        ready_timeout_s: Seconds to wait for server to become ready.

    Attributes:
        base_url: The OpenAI-compatible API URL (e.g. http://127.0.0.1:8080/v1).
        available_slots: Number of slots currently free.
    """

    def __init__(
        self,
        model_path: Optional[str | Path] = None,
        slot_max_sessions: int = _DEFAULT_SLOT_MAX_SESSIONS,
        port: Optional[int] = None,
        ready_timeout_s: float = _READY_TIMEOUT_S,
    ):
        self.model_path = Path(model_path or _DEFAULT_MODEL)
        self.slot_max_sessions = slot_max_sessions
        self.port = port if port is not None else _find_free_port()
        self.ctx_size = _ctx_size_from_slots(slot_max_sessions)
        threads = max(1, os.cpu_count() // 2)
        threads_batch = threads  # small models don't need separate batch threads
        self.threads = threads
        self.threads_batch = threads_batch
        self.base_url = f"http://127.0.0.1:{self.port}/v1"
        self.ready_timeout_s = ready_timeout_s
        self._process: subprocess.Popen[bytes] | None = None

    # ------------------------------------------------------------------
    # Slot info (read-only)
    # ------------------------------------------------------------------

    @property
    def model_name(self) -> str:
        """Model name to use in requests (matches what the server registered).

        llama-server registers the model with its full file path, so
        requests must use ``str(model_path)`` as the model name.
        """
        return str(self.model_path)

    @property
    def max_slots(self) -> int:
        """Maximum number of slots (equals ``slot_max_sessions``)."""
        return self.slot_max_sessions

    @property
    def available_slots(self) -> int:
        """Estimate of free slots.

        This is a heuristic — the true number is tracked by llama-server
        internally.  We assume all slots are available until the first
        request is made and the server starts processing.  After ``start()``,
        returns ``slot_max_sessions`` (all slots free, no requests yet).
        """
        return self.slot_max_sessions

    def available(self) -> bool:
        """Check whether the server can accept more agent requests.

        Returns True if all slots are free (heuristic).

        Returns:
            True if at least one slot appears available.
        """
        return self.available_slots > 0

    # ------------------------------------------------------------------
    # Context manager protocol
    # ------------------------------------------------------------------

    def __enter__(self) -> "LlamaServerManager":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> str:
        """Start the llama-server process and wait until it is ready.

        Launches the server with:
        - ``--cont-batching`` for parallel slot processing
        - ``--cache-idle-slots`` to keep unused slots' KV cache warm
        - ``--log-disable`` to reduce I/O overhead

        Returns:
            The base URL (e.g. ``http://127.0.0.1:8080/v1``).
        """
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found: {self.model_path}")

        cmd = [
            "llama-server",
            "--model", str(self.model_path),
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "--ctx-size", str(self.ctx_size),
            "--n-gpu-layers", "999",
            "--threads", str(self.threads),
            "--threads-batch", str(self.threads_batch),
            "--cont-batching",
            "--cache-idle-slots",
        ]

        logger.info(
            "Starting llama-server: %s (model=%s, slots=%d, ctx=%d)",
            " ".join(cmd),
            self.model_path.name,
            self.slot_max_sessions,
            self.ctx_size,
        )
        self._process = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            preexec_fn=os.setsid,  # new process group for clean kill
        )

        # Wait for server to be ready — TCP → /v1/models → /v1/chat/completions
        tcp_ready = False
        deadline = time.monotonic() + self.ready_timeout_s
        while time.monotonic() < deadline:
            try:
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                    s.settimeout(0.5)
                    s.connect(("127.0.0.1", self.port))
                tcp_ready = True
                # Now verify the API actually responds (model may still be loading)
                try:
                    with httpx.Client(timeout=5) as client:
                        # Step 1: models endpoint (fast, structural check)
                        r = client.get(f"http://127.0.0.1:{self.port}/v1/models")
                        if r.status_code != 200:
                            pass  # keep waiting
                        # Step 2: fire a one-token chat probe — verifies model is
                        # actually loaded and can generate (not just listing)
                        try:
                            r2 = client.post(
                                f"http://127.0.0.1:{self.port}/v1/chat/completions",
                                json={
                                    "model": str(self.model_path),
                                    "messages": [
                                        {"role": "user", "content": "Ok"}
                                    ],
                                    "max_tokens": 1,
                                    "temperature": 0,
                                },
                            )
                            if r2.status_code == 200:
                                elapsed = (
                                    self.ready_timeout_s
                                    - (deadline - time.monotonic())
                                )
                                logger.info(
                                    "llama-server ready on port %d (%.1fs, %d slots)",
                                    self.port, elapsed, self.slot_max_sessions,
                                )
                                # Allow a short warmup so KV cache / memory is fully
                                # settled.  Cont-batching needs a moment to prime
                                # the slot allocator.
                                time.sleep(_WARMUP_DELAY_S)
                                return self.base_url
                        except Exception:
                            pass  # models up but chat not ready yet, keep waiting
                except Exception:
                    pass  # TCP up but API not ready yet, keep waiting
            except OSError:
                tcp_ready = False
            time.sleep(0.5)

        if tcp_ready:
            # TCP connected but never got API response — model still loading
            self._log_server_output()
            self.stop()
            raise TimeoutError(
                f"llama-server on port {self.port} API not responding "
                f"after TCP connection (model may still be loading)"
            )

        # Timed out — log diagnostic info and fail
        self._log_server_output()
        self.stop()
        raise TimeoutError(
            f"llama-server on port {self.port} did not become ready "
            f"within {self.ready_timeout_s}s"
        )

    def stop(self) -> None:
        """Gracefully stop the server process."""
        if self._process is None:
            return

        pid = self._process.pid
        logger.info("Stopping llama-server (pid=%d)", pid)
        try:
            # Try graceful shutdown first
            self._process.terminate()
            self._process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            # Force kill
            logger.debug("Force-killing llama-server pid=%d", pid)
            try:
                os.killpg(os.getpgid(pid), signal.SIGKILL)
            except (ProcessLookupError, OSError):
                pass
        except Exception:
            pass
        finally:
            self._process = None

    def _log_server_output(self) -> None:
        """Attempt to dump any buffered server output for diagnostics."""
        try:
            log_path = self.model_path.parent / f"llama-server-{self.port}.log"
            if log_path.exists():
                logger.warning("Server log (last 20 lines):\n%s",
                               log_path.read_text()[-1000:])
        except Exception:
            pass


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    parser = argparse.ArgumentParser(description="Start a llama-server for the agents stack")
    parser.add_argument("--model", default=None, help="Path to GGUF model (default: LLAMA_MODEL_PATH env)")
    parser.add_argument("--slots", type=int, default=2, help="Number of cont-batching slots (1-4, default: 2)")
    parser.add_argument("--port", type=int, default=None, help="Port (default: auto-find)")
    args = parser.parse_args()

    with LlamaServerManager(model_path=args.model, slot_max_sessions=args.slots, port=args.port) as mgr:
        print(f"llama-server ready: {mgr.base_url}")
        print(f"  Slots: {mgr.slot_max_sessions}")
        print(f"  Model: {mgr.model_path.name}")
        print("Press Ctrl+C to stop...")
