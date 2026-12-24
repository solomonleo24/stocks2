"""MCP servers for the stocks trading agent.

Currently: ``turtle_server`` — the turtle-revol daily state machine
(FastMCP, stdio), wrapping ``src.strategy.turtle_rev`` so the daily
flow (ingest → run → propose → decide → manage) stays in MCP/codemode.
"""