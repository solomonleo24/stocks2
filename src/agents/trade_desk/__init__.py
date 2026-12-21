"""Trade Desk Agent — signal-consuming decision workflow.

Consumes a screened universe, classifies dips via fundamentals, runs
strategy sensors, quantifies upside/probability/EV deterministically,
then reasons to a BUY/HOLD/SELL verdict on the local Qwen4-35B (Server A).
Every run is journaled to SQLite + markdown for human review.

No auto-trading (AGENTS.md rule) — decisions are advisory only.
"""