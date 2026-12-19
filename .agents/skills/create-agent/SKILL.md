---
name: create-agent
description: Build LangGraph agent workflows in this project. Use this skill to create new agents following established patterns and avoiding known pitfalls.
---

# Create-Agent Skill — LangGraph Workflow Builder

Use this when building new LangGraph `StateGraph` agents with the local llama server.

## Server Management

Always use `LlamaServerManager` — it handles startup, port allocation, and cleanup:

```python
from src.agents.server_manager import LlamaServerManager

with LlamaServerManager() as manager:
    base_url = manager.base_url   # http://127.0.0.1:8081/v1
    model_name = manager.model_name  # full GGUF file path
    ...
```

## Pitfalls (Learned the Hard Way)

### 1. State, NOT kwargs
LangGraph **does not forward** `.invoke()` kwargs to node functions. Put everything in the state TypedDict:

```python
# WRONG — kwargs arrive empty
def node(state: ResearchState, base_url: str): ...
_graph.invoke(state, {"base_url": "..."})

# CORRECT — everything in state
def node(state: ResearchState, **kwargs) -> ResearchState:
    base_url = state.get("base_url")
_graph.invoke({"base_url": "...", ...})
```

### 2. Model name = full GGUF path
Use `manager.model_name`, not `settings.llama_cpp.model`. The server registers the model by its file path.

### 3. Empty LLM output
Small models (3B) may return `""` on complex prompts. Always check response length and fall back to a retry with simpler prompts.

### 4. System proxy interference
LangChain may detect your system proxy and override `base_url`. If calls go to the wrong port, add a temporary `print()` to verify the URL.

## Patterns

### State TypedDict
Put everything nodes need in the state:

```python
class ResearchState(TypedDict, total=False):
    ticker: str
    results: str
    base_url: str
    model_name: str
```

### Output Pattern
Save results to markdown in `src/agents/ticker_news/` with brief stdout:

```python
output_path = Path(__file__).parent / "ticker_news" / f"{ticker}_report.md"
output_path.write_text(markdown_content)
```

### CLI Entry Point
Standard `argparse` with `--debug` flag and `LlamaServerManager` context:

```python
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("ticker", nargs="?", default="NFLX")
    parser.add_argument("--debug", action="store_true")
    with LlamaServerManager() as manager:
        run(args.ticker, args.debug)
```

## Checklist Before Shipping

- [ ] All node inputs in state TypedDict (no kwargs)
- [ ] Model name from `manager.model_name`
- [ ] Empty LLM output handling
- [ ] Logging: WARNING default, DEBUG only with `--debug`
- [ ] Output saved to markdown in `src/agents/ticker_news/`
- [ ] Server wrapped in `with LlamaServerManager()`
