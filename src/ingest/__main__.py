"""CLI entry point for the stocks ingestion pipeline.

Usage::

    python -m src.ingest fundamentals --tickers AAPL,MSFT
    python -m src.ingest fundamentals --tickers AAPL --year 2023
    python -m src.ingest technical --tickers AAPL,MSFT
    python -m src.ingest query --ticker AAPL --limit 10
    python -m src.ingest metadata

"""

from src.ingest.cli import main

if __name__ == "__main__":
    main()
