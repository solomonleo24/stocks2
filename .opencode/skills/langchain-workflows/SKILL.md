---
name: langchain-workflows
description: Build LangChain/LangGraph agents in this project — patterns, server management, and common pitfalls
---

# Building LangChain/LangGraph Workflows

Use this skill when creating new agent workflows that use LangGraph `StateGraph`
with a local llama-server (managed by `LlamaServerManager`).

## Server Management

Always start the local LLM server via `LlamaServerManager`. It handles
startup, port allocation, readiness checks, and graceful shutdown:

```python
from src.agents.server_manager import LlamaServerManager

with LlamaServerManager() as manager:
    base_url = manager.base_url          # e.g. http://127.0.0.1:8081/v1
    model_name = manager.model_name      # full GGUF file path
    # ... run agents ...
# Server stops automatically
```

### Server arguments

```python
# Custom port or slot count
manager = LlamaServerManager(
    model_path="/path/to/model.gguf",
    slot_max_sessions=2,    # 2-4 slots (each = 16384 tokens ctx)
    port=8080,              # auto-finds free port in 8080-8100 if unspecified
)
```

### Key server details

| Setting | Value | Why |
|---------|-------|-----|
| `--n-gpu-layers` | `999` | Offload everything to GPU (Metal on Apple Silicon) |
| `--cont-batching` | on | Enables per-slot parallel request processing |
| `--cache-idle-slots` | on | Keeps KV cache of unused slots resident |
| Threads | `cpu_count // 2` | Balance between parallelism and overhead |

## LangGraph State Pattern

### DO: Put everything in `ResearchState` (or your custom state TypedDict)

```python
from typing import TypedDict

class ResearchState(TypedDict, total=False):
    ticker: str
    news_results: str
    analysis_results: str
    news_summary: str
    base_url: str       # server URL — part of state, not kwargs
    model_name: str     # model name — part of state, not kwargs
```

### DO NOT: Pass extra args through `.invoke()` kwargs

LangGraph **does not forward** extra kwargs from `.invoke()` to node functions.
This was a hard-to-diagnose bug — `kwargs` arrived **empty** even though
`_graph.invoke(state, {"base_url": ..., "model_name": ...})` was called.

**Wrong:**
```python
def compile_summary(state: ResearchState, base_url: str, model_name: str):
    ...

# Calling with kwargs — DOES NOT WORK
_graph.invoke(state, {"base_url": "...", "model_name": "..."})
```

**Correct:**
```python
def compile_summary(state: ResearchState, **kwargs) -> ResearchState:
    base_url = state.get("base_url", settings.llama_cpp.base_url)
    model_name = state.get("model_name", settings.llama_cpp.model)
    ...

# Put values in initial state
initial_state = {
    "ticker": "AMD",
    "base_url": manager.base_url,
    "model_name": manager.model_name,
    ...
}
_graph.invoke(initial_state)  # no extra kwargs needed
```

## LLM Call Pattern

Use `ChatOpenAI` with the shared server's URL. Always pass `base_url` and
`model_name` from state:

```python
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from src.config import settings

llm = ChatOpenAI(
    model=model_name,
    base_url=base_url,
    api_key=settings.llama_cpp.api_key,
    temperature=0.2,
    max_tokens=2048,
)

response = llm.invoke([
    SystemMessage(content=SYSTEM_PROMPT),
    HumanMessage(content=user_prompt),
])
```

### Gotchas

1. **Model name mismatch** — the config default is `"qwen3.6-35b-a3b"` but
   the server registers the model by its **full file path**. Use
   `manager.model_name` (the GGUF path), not `settings.llama_cpp.model`.

2. **System proxy interference** — LangChain detects system proxy and may
   override the transport. If requests go to the wrong port, verify the
   ChatOpenAI `base_url` by adding a temporary `print()` before the call.

3. **Empty LLM output** — a 3B model may return `""` on
   complex prompts or if it times out. Always check `len(response.content)`
   and fall back to a retry with simpler prompts.

## Agent Output Pattern

Save results to markdown in `src/agents/ticker_news/` with a brief stdout
message and a `--debug` flag:

```python
def run_and_save(ticker: str, debug: bool = False) -> str:
    result = _graph.invoke(initial_state)

    # Build markdown
    lines = [
        f"# Research Report — {ticker.upper()}",
        f"",
        f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"",
        "## Executive Summary",
        f"",
        result["news_summary"],
    ]

    # Save
    output_path = Path(__file__).parent / "ticker_news" / f"{ticker}_research.md"
    output_path.write_text("\n".join(lines))

    # Brief stdout
    print(f"[{ticker}] Summary: {len(result['news_summary'].split())} words → {output_path}")

    if debug:
        # Print full search results
        ...

    return str(output_path)
```

## CLI Entry Point Pattern

```python
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Research Agent")
    parser.add_argument("ticker", nargs="?", default="NFLX")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )

    with LlamaServerManager() as manager:
        run_and_save(args.ticker.upper(), debug=args.debug)
```

## Common Pitfalls Checklist

- [ ] **State, not kwargs** — all node inputs must be in the state TypedDict
- [ ] **Model name** — use `manager.model_name` (full path), not config default
- [ ] **Empty LLM output** — 3B models may return `""` on complex prompts
- [ ] **Logging level** — WARNING by default, DEBUG only with `--debug`
- [ ] **Output saved** — markdown file in `src/agents/ticker_news/`
- [ ] **Server lifecycle** — use `with LlamaServerManager()` for auto-cleanup

## Existing Reference Agents

| Agent | File | Description |
|-------|------|-------------|
| Research | `src/agents/research_agent.py` | News scraping + LLM summary |
| Server Manager | `src/agents/server_manager.py` | Llama server lifecycle |
| Prompts | `src/agents/prompts.py` | Reusable prompt templates |
