"""Screener modules — one file per screener.

Each module defines ``NAME`` and ``screen(candidates, **options)``;
``src.screening.base`` auto-discovers them.

NOTE — group related screeners into a single run:
    The universe fetch (Nasdaq API pull + bulk price download) is the
    expensive part of a screener run and currently happens once per
    ``python -m src.screening`` invocation, for a single screener.
    When screeners share the same universe filters (e.g. several strategies
    applied to mega-cap tech stocks), run them **together against one
    fetched universe** instead of invoking the CLI once per screener —
    the universe pull is identical, only the screen logic differs.

    Until multi-screener batching is implemented (CLI accepting several
    ``--screener`` names sharing one universe fetch), group manually:
    pick the broadest universe (sector + marketcap + top-n) that covers
    all the screeners you care about, and note in the run log which
    screeners the batch is intended for. Planned improvement:
    ``--screeners drawdown_3m,rsi_oversold`` fetches the universe once
    and runs each screener over the same candidates, writing one
    ``screened_universe`` batch per screener.
"""