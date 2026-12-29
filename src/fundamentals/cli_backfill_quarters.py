"""CLI shim: ``python -m src.fundamentals.cli_backfill_quarters TICKERS ...``.

Thin wrapper so the 10-Q backfill follows the repo's cli_* naming convention;
implementation lives in :mod:`src.fundamentals.quarterly`.
"""
from .quarterly import main

if __name__ == "__main__":
    main()
