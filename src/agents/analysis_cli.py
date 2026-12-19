"""CLI entry point for the fundamental analysis agent.

Usage:
    python -m src.agents.analysis_cli NFLX
    python -m src.agents.analysis_cli NFLX --debug
    python -m src.agents.analysis_cli NFLX --base-url http://localhost:8080/v1

Outputs:
    - Formatted markdown report at src/agents/ticker_news/<TICKER>_fundamental_analysis.md
    - JSON sidecar at src/agents/ticker_news/<TICKER>_fundamental_analysis.json
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from src.config import settings

from .analysis_graph import run_fundamental_analysis, save_analysis_report


def main() -> None:
    """Parse CLI arguments and run fundamental analysis for the given ticker."""
    parser = argparse.ArgumentParser(
        description="Fundamental Analysis Agent — 10-K extraction, valuation, peer comparison, recommendation",
    )
    parser.add_argument(
        "ticker",
        nargs="?",
        default="NFLX",
        help="Ticker symbol (default: NFLX)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug logging",
    )
    parser.add_argument(
        "--base-url",
        default=settings.llama_cpp.base_url,
        help=f"LLM server base URL (default: {settings.llama_cpp.base_url})",
    )
    parser.add_argument(
        "--model",
        default=settings.llama_cpp.model,
        help=f"LLM model name (default: {settings.llama_cpp.model})",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output directory for reports (default: src/agents/ticker_news/)",
    )
    parser.add_argument(
        "--peers",
        default=None,
        help="Comma-separated peer tickers (skips auto-discovery). E.g. DIS,WBD,CMCSA",
    )

    args = parser.parse_args()
    ticker = args.ticker.upper()

    # Configure logging
    if args.debug:
        logging.basicConfig(
            level=logging.DEBUG,
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        )
    else:
        logging.basicConfig(
            level=logging.INFO,
            format="%(levelname)s %(name)s: %(message)s",
        )

    logger = logging.getLogger(__name__)
    logger.info("Starting fundamental analysis for '%s'", ticker)
    logger.info("LLM endpoint: %s (model: %s)", args.base_url, args.model)

    # Parse peer list from --peers flag
    peer_list = [p.strip().upper() for p in args.peers.split(",") if p.strip()] if args.peers else []

    try:
        # Run the full analysis pipeline
        result = run_fundamental_analysis(
            ticker=ticker,
            base_url=args.base_url,
            model_name=args.model,
            peer_list=peer_list,
        )

        # Save reports
        output_dir = Path(args.output_dir) if args.output_dir else None
        md_path, json_path = save_analysis_report(result, output_dir=output_dir)

        # Print summary to stdout
        print(f"\n{'='*60}")
        print(f"  FUNDAMENTAL ANALYSIS — {ticker}")
        print(f"{'='*60}")
        print(f"  Company:      {result.company_name}")
        print(f"  Action:       {result.action}")
        print(f"  Confidence:   {result.confidence:.0%}")
        print(f"  Target Value: ${result.target_fair_value:,.2f}")
        print(f"  Upside:       {result.upside_pct:+.1f}%")
        print(f"\n  Reports saved to:")
        print(f"    Markdown: {md_path}")
        print(f"    JSON:     {json_path}")
        print(f"{'='*60}\n")

    except KeyboardInterrupt:
        logger.info("Analysis interrupted by user")
        sys.exit(130)
    except Exception as e:
        logger.error("Fundamental analysis failed: %s", e, exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
