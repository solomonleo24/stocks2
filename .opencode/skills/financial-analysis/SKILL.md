---
name: financial-analysis
description: Run DCF/FCF and P/E valuation on a ticker with 10-K refresh and yfinance data
---

# Financial Analysis (DCF/FCF/P/E Valuation)

Run comprehensive valuation analysis on a stock ticker using discounted cash flow, free cash flow multiple, and P/E multiple methods. Refreshes 10-K data from EDGAR, pulls current market data from yfinance, and computes fair value under base and bull scenarios.

## CRITICAL: Use the CLI — Do Not Write Custom Code

**Always invoke the existing CLI** (`python -m src.fundamentals.cli_valuation`) to perform valuations. Never write custom Python code to pull market data, compute valuations, or screen tickers. The CLI already handles:

- 10-K fetching from EDGAR (`--refresh`)
- Fundamentals storage in `data/stocks.db` (SQLite)
- Market data retrieval from yfinance (price, beta, P/E, market cap)
- All valuation logic (DCF, FCF multiple, P/E multiple) under base/bull scenarios
- JSON output (`--json`) for structured, machine-readable results

To run the CLI, execute it as a **shell command** from the project root (`/Users/sully/Documents/projects/stocks`):

```bash
cd /Users/sully/Documents/projects/stocks
python -m src.fundamentals.cli_valuation --ticker NVDA --pe-only --json
```

For comparing multiple tickers, run the CLI **in parallel** for each ticker (use separate shell calls or `&` to background). Parse the JSON output to build comparison tables.

### Workflow for Multi-Ticker Comparison

1. Run the CLI with `--pe-only --json` (or without `--pe-only` for DCF/FCF) for each ticker in parallel
2. Use `--refresh` for any ticker not yet in `data/stocks.db`
3. Parse the JSON output to extract: `current_price`, `market_data.forward_pe`, `market_data.trailing_pe`, `valuations` results
4. Additionally, use `yfinance` via the CLI's built-in market data fetching — the CLI already pulls beta, market cap, P/E ratios, and 5y history internally
5. For market timing metrics (3-month low, volatility), fetch those separately using the CLI's JSON output combined with yfinance history data

**Do NOT** write your own valuation functions, EDGAR parsers, or yfinance wrappers. Reuse the CLI.

## Trigger

Use this skill when the user asks to:
- Value a stock using DCF, FCF multiple, or P/E multiple
- Run a valuation with base/bull scenarios
- Refresh 10-K data then value a company
- Compare multiple valuation methodologies for a ticker

## Inputs

| Parameter | Required | Description | Example |
|-----------|----------|-------------|---------|
| `--ticker` | Yes | Stock ticker symbol | `NVDA`, `AAPL`, `MSFT` |
| `--refresh` | No | Fetch latest 10-K from EDGAR before valuing | Flag |
| `--horizons` | No | Projection horizons in years (default: 2 5) | `--horizons 3 5` |
| `--base-multiple` | No | Target P/E or FCF multiple for base case (default: 8) | `--base-multiple 8` |
| `--bull-multiple` | No | Target P/E or FCF multiple for bull case (default: 15) | `--bull-multiple 17` |
| `--pe-only` | No | Use P/E multiple valuation instead of DCF/FCF | Flag |
| `--base-growth` | No | Comma-separated revenue growth rates for base case | `--base-growth 0.25,0.22,0.18` |
| `--bull-growth` | No | Comma-separated revenue growth rates for bull case | `--bull-growth 0.35,0.30,0.25` |
| `--json` | No | Output results as JSON to stdout | Flag |
| `--sqlite-path` | No | Path to SQLite database (default: data/stocks.db) | `--sqlite-path data/custom.db` |
| `--verbose` | No | Enable debug logging | Flag |

## Output

### Formatted Output (default)

Prints to stdout:
- Current market data (price, beta, market cap, forward/trailing P/E)
- Key fundamentals (revenue, net income, FCF, EPS, margins, debt, shares)
- Valuation results per horizon and scenario:
  - **P/E mode**: Fair value per share, upside/downside %, EPS CAGR, year-by-year projections
  - **DCF mode**: WACC, enterprise value, fair value, upside, EPS CAGR
  - **FCF Multiple mode**: WACC, enterprise value, fair value, implied multiple, upside, EPS CAGR

### JSON Output (`--json`)

Structured JSON with:
- `ticker`, `company_name`, `current_price`, `beta`
- `market_data`: forward_pe, trailing_pe, market_cap
- `fundamentals`: full Fundamental dataclass (financials, profitability, solvency, efficiency, cash_flow_quality)
- `valuations`: nested by horizon (e.g., `2yr`, `5yr`) then by scenario key (`base_dcf`, `base_fcf`, `bull_dcf`, `bull_fcf`, or `base`/`bull` in PE mode), each containing:
  - `fair_value_per_share`, `upside_percent`, `eps_cagr`
  - `projections`: list of year-by-year dicts with revenue, net_income, eps, shares_outstanding
  - For DCF/FCF: `wacc`, `enterprise_value`, `implied_multiple`

## Workflow

1. User provides ticker (and optional flags)
2. If `--refresh` is set, call the 10-K extraction CLI (`cli_10k.py`) to fetch and parse the latest filing, storing fundamentals in SQLite
3. If not refreshing, load existing fundamentals from `data/stocks.db`
4. Fetch current market data (price, beta, market cap, P/E ratios) from yfinance
5. Build base and bull scenarios with growth, margin, and share count assumptions
6. Run valuation:
   - **P/E mode** (with `--pe-only`): Project EPS year-by-year, apply target P/E multiple to final year EPS
   - **DCF mode**: Compute WACC, project FCF, discount to present value, apply terminal value, derive equity value per share
   - **FCF Multiple mode**: Same FCF projections, but apply target FCF multiple to final year FCF for enterprise value
7. Output results in formatted text or JSON format

### Default Scenario Assumptions

| Parameter | Base Case | Bull Case |
|-----------|-----------|-----------|
| Revenue Growth | 25%, 22%, 18%, 15%, 12% | 35%, 30%, 25%, 20%, 15% |
| Net Margin | Current margin (flat) | Current + 3pp (over 3 years) |
| Buybacks | 0% | -4% annual (share count reduction) |
| WACC Inputs | Rf: 4.5%, MRP: 5.5%, CoD: 5.0% | Rf: 4.0%, MRP: 5.0%, CoD: 4.5% |
| Terminal Growth | 2.5% | 3.5% |
| FCF Conversion | Current rate | Current x 1.15 (capped at 125%) |

### Example Commands

```bash
# Quick PE valuation with user-specified multiples
python -m src.fundamentals.cli_valuation --ticker NVDA --pe-only --base-multiple 8 --bull-multiple 15

# Full DCF/FCF analysis with custom growth
python -m src.fundamentals.cli_valuation --ticker MSFT --horizons 3 5 --base-growth 0.15,0.12,0.10 --bull-growth 0.25,0.20,0.15

# Refresh data then value
python -m src.fundamentals.cli_valuation --ticker AAPL --refresh

# Export results to JSON
python -m src.fundamentals.cli_valuation --ticker GOOGL --json > gooogle_val.json
```

## Notes

- Fundamentals are stored in `data/stocks.db` (SQLite) after extraction or refresh
- The CLI reuses the `src/fundamentals/` modules (`dcf.py`, `scenarios.py`, `dataclass.py`) for all valuation logic
- yfinance is used for current market data; EDGAR (`edgar` library) is used for 10-K data when `--refresh` is set
- P/E mode is useful for quick relative valuation; DCF/FCF mode provides intrinsic value estimates
- The `--bull-multiple` defaults to 15x but can be adjusted (e.g., 17x for high-growth tech)
- All dollar values are in USD; share counts are in absolute numbers (not per-share)
