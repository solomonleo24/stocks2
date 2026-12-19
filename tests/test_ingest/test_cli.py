"""Tests for the ingestion CLI argument parsing."""

import json
import sys
from unittest.mock import patch, MagicMock

import pytest

from src.ingest.cli import build_parser, _cmd_fundamentals, _cmd_query, _cmd_metadata


@pytest.fixture
def parser():
    return build_parser()


def test_parser_no_command_exits(parser):
    """No command prints help and exits via main()."""
    with patch.object(sys, "argv", ["ingest"]):
        from src.ingest.cli import main
        with pytest.raises(SystemExit) as exc_info:
            main()
    assert exc_info.value.code == 1


def test_parser_fundamentals(parser):
    """Fundamentals subcommand parses tickers."""
    args = parser.parse_args(["fundamentals", "--tickers", "AAPL,MSFT"])
    assert args.command == "fundamentals"
    assert args.tickers == "AAPL,MSFT"
    assert args.year is None
    assert args.max_workers == 3
    assert args.dry_run is False


def test_parser_fundamentals_with_year(parser):
    """Fundamentals subcommand with --year extracts specific year."""
    args = parser.parse_args(["fundamentals", "--tickers", "AAPL", "--year", "2023"])
    assert args.year == 2023


def test_parser_fundamentals_dry_run(parser):
    """Dry run flag is parsed."""
    args = parser.parse_args(["fundamentals", "--tickers", "AAPL", "--dry-run"])
    assert args.dry_run is True


def test_parser_fundamentals_max_workers(parser):
    """Custom max_workers is parsed."""
    args = parser.parse_args(["fundamentals", "--tickers", "AAPL", "--max-workers", "5"])
    assert args.max_workers == 5


def test_parser_query(parser):
    """Query subcommand parses."""
    args = parser.parse_args(["query", "--ticker", "AAPL", "--limit", "10"])
    assert args.command == "query"
    assert args.ticker == "AAPL"
    assert args.limit == 10


def test_parser_metadata(parser):
    """Metadata subcommand parses."""
    args = parser.parse_args(["metadata"])
    assert args.command == "metadata"


def test_parser_custom_sqlite_path(parser):
    """Custom sqlite path is parsed."""
    args = parser.parse_args(["fundamentals", "--tickers", "AAPL", "--sqlite-path", "/tmp/test.db"])
    assert args.sqlite_path == "/tmp/test.db"


def test_cmd_fundamentals_empty_tickers(parser):
    """Empty tickers list exits with error."""
    args = parser.parse_args(["fundamentals", "--tickers", ""])
    with pytest.raises(SystemExit) as exc_info:
        _cmd_fundamentals(args)
    assert exc_info.value.code == 1


def test_cmd_fundamentals_dry_run(parser, cli_storage):
    """Dry run outputs plan without writing."""
    args = parser.parse_args(["fundamentals", "--tickers", "AAPL,MSFT", "--dry-run",
                              "--sqlite-path", str(cli_storage._sqlite_path)])
    _cmd_fundamentals(args)
    # No tickers should be inserted during dry run
    assert cli_storage.get_total_count() == 0


def test_cmd_query(parser, cli_storage):
    """Query command returns results."""
    from src.ingest.cli import _cmd_query
    from src.fundamentals.dataclass import (
        Fundamental, FinancialRaw, Profitability, Solvency, Efficiency, CashFlowQuality,
    )
    raw = FinancialRaw(
        revenue=1000.0, net_income=154.0, operating_income=200.0,
        total_assets=2000.0, stockholders_equity=1200.0, total_debt=500.0,
        cash_and_cash_equivalents=200.0, current_liabilities=300.0,
        total_liabilities=800.0, operating_cash_flow=200.0,
        capital_expenditures=50.0, free_cash_flow=150.0, eps_diluted=1.54,
        cost_of_revenue=600.0, gross_profit=400.0, operating_expenses=200.0,
    )
    fund = Fundamental(
        ticker="AAPL", company_name="Apple Inc.", cik="0000320193",
        fiscal_year_end="2024", filing_date="2024-10-31",
        period_end_date="2024-09-28",
        financials=raw,
        profitability=Profitability.from_raw(raw),
        solvency=Solvency.from_raw(raw),
        efficiency=Efficiency.from_raw(raw),
        cash_flow_quality=CashFlowQuality.from_raw(raw),
    )
    cli_storage.upsert_fundamental(fund)

    args = parser.parse_args(["query", "--ticker", "AAPL",
                              "--sqlite-path", str(cli_storage._sqlite_path)])
    _cmd_query(args)


def test_cmd_metadata(parser, cli_storage):
    """Metadata command returns counts."""
    from src.ingest.cli import _cmd_metadata

    cli_storage.update_metadata("last_update", "2024-01-01")
    args = parser.parse_args(["metadata", "--sqlite-path", str(cli_storage._sqlite_path)])
    _cmd_metadata(args)


@pytest.fixture
def cli_storage(tmp_path):
    """Create a temporary SQLite database for CLI tests."""
    from src.ingest.db import FundamentalsStorage
    db_path = tmp_path / "test.db"
    db = FundamentalsStorage(str(db_path))
    yield db
    db_path.unlink(missing_ok=True)
