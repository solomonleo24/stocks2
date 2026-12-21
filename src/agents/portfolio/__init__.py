"""Portfolio-owning backtest agent package.

One orchestrator owns the portfolio: per-ticker fast work (PIT
fundamentals, news, sensors, quant) feeds ONE portfolio-level verdict
call per trigger day. Reuses trade_desk building blocks (sensors, quant
case, decline-cause classifier) without rewriting them.

Modules:
    - :mod:`state` — dataclasses for the daily step
    - :mod:`allocator` — hard-cap sizing envelopes (pure Python)
    - :mod:`prompts` — portfolio verdict prompt (Server A)
    - :mod:`orchestrator` — the daily agent loop
    - :mod:`cli` — single-day live/replay run
"""