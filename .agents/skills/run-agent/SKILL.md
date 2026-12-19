---
name: run-agent
description: Start the local llama-server, verify it's running Llama 3.2 3B, and execute an agent workflow from src/agents/. Use this skill to run research or fundamental analysis agents locally.
---

# Run Agent Skill — Local Agent Workflows

Starts the local Llama server, verifies the model, and runs an agent.

## Workflow

### 1. Start the Server

Start the server via `~/models/start.sh` — runs **Qwen 3.6-35B-A3B** on **port 8080** with 2 slots.

```bash
~/models/start.sh
```

Or import in Python (uses config defaults → port 8080, Qwen model):

```python
from src.agents.server_manager import LlamaServerManager

with LlamaServerManager() as manager:
    print(f"Server ready: {manager.base_url}")
    print(f"Model: {manager.model_name}")
    print(f"Slots: {manager.available_slots}")
    # ... run agents against manager.base_url ...
```

### 2. Verify Qwen 3.6-35B-A3B

Confirm the server is running the correct model:

```bash
# Check the model endpoint
curl -s http://127.0.0.1:8080/v1/models | python -m json.tool

# Quick test — should complete with Qwen 3.6-35B-A3B
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "/Users/sully/models/qwen3.6-35b-a3b/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",
    "messages": [{"role": "user", "content": "Hi"}],
    "max_tokens": 5
  }' | python -c "import sys,json; print(json.load(sys.stdin)['choices'][0]['message']['content'])"
```

### 3. Run an Agent

Choose an agent from `src/agents/` and execute it:

#### Research Agent (recent news & market activity)

```bash
# CLI — auto-starts server, runs, and shuts down
python -m src.agents.research_agent NFLX

# CLI with debug output
python -m src.agents.research_agent NFLX --debug
```

Output: Markdown report at `src/agents/ticker_news/NFLX_research.md`

#### Fundamental Analysis Agent (10-K extraction, valuation, recommendation)

```bash
# Server should already be running on port 8080
python -m src.agents.analysis_cli NFLX
# or with custom model/base-url
python -m src.agents.analysis_cli NFLX --base-url http://127.0.0.1:8080/v1
```

Output: Markdown + JSON reports at `src/agents/ticker_news/`

#### Programmatic Usage (uses config defaults → port 8080, Qwen model)

```python
from src.agents.research_agent import run_research_agent
from src.agents.analysis_graph import run_fundamental_analysis

base_url = "http://127.0.0.1:8080/v1"
model_name = "/Users/sully/models/qwen3.6-35b-a3b/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf"

# Research agent
result = run_research_agent(ticker="AAPL", base_url=base_url, model_name=model_name)
print(result["news_summary"])

# Fundamental analysis
result2 = run_fundamental_analysis(ticker="NVDA", base_url=base_url, model_name=model_name)
print(f"Action: {result2.action}, Confidence: {result2.confidence:.0%}")
```

## Available Agents

| Agent | File | Entry Point | What it does |
|-------|------|-------------|-------------|
| Research | `research_agent.py` | `python -m src.agents.research_agent <TICKER>` | News aggregation + LLM summary |
| Fundamental Analysis | `analysis_graph.py` | `python -m src.agents.analysis_cli <TICKER>` | 10-K extraction, valuation, peer comparison, recommendation |

## Troubleshooting

- **Server won't start** — Check that `~/models/start.sh` runs and the GGUF file exists
- **Model not responding** — Server may still be loading; `llama-server` needs ~30-60s on first start for 35B models
- **Port conflict** — Server runs on **8080**; check with `lsof -i :8080`
- **Kill stale server** — `kill $(lsof -t -i :8080)` or `pkill -f llama-server`

## Rules
- **NEVER kill the llama-server process** — It serves your coding agent sessions; use `pkill` only as absolute last resort
- Always verify the model before running agents — wrong model = wrong results
- Use `--debug` flag to inspect raw search results and LLM output
- Output reports are saved to `src/agents/ticker_news/<TICKER>_*.md`
- Server uses contiguous batching with 2 slots — no manual slot management needed
