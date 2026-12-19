# Fundamentals 10K Extraction Skill

## Purpose

This skill provides a standardized way to extract fundamental analysis from SEC 10-K filings. It leverages the `src/fundamentals` library to parse XBRL financial data from EDGAR filings, calculate derived financial metrics, and optionally extract NLP-based strategy insights from filing text sections.

## When to Use

- **Company research**: Get a comprehensive snapshot of a company's financial health from its latest or a specific year's 10-K filing
- **Year-over-year comparison**: Extract fundamentals for multiple years to track performance trends
- **Investment analysis**: Feed fundamental metrics into the strategy engine for trade recommendations
- **Due diligence**: Obtain a structured summary of financial performance, margins, leverage, efficiency, and cash flow quality

## When NOT to Use

- **Real-time data**: 10-K filings are annual; use yfinance for intraday or quarterly data
- **Peer comparison**: This skill extracts data for a single company; run it multiple times to compare
- **Market sentiment**: Use the sentiment analysis skill for news/social signals
- **Technical analysis**: Use the technical analysis modules for price-based indicators

## Architecture

```
CLI Entry Point ──→ FundamentalExtractor ──→ edgar (SEC EDGAR API)
                       ↓
              Fundamental dataclass
                       ↓
              to_dict() ──→ Standardized JSON
```

## Output Structure

The JSON output follows a fixed schema with these top-level sections:

1. **identifiers** — Company and filing metadata
2. **financials** — Key raw financial values (revenue, net income, cash, debt, etc.)
3. **profitability** — Margin and return metrics
4. **solvency** — Liquidity and leverage ratios
5. **efficiency** — Activity ratios and cash conversion metrics
6. **cash_flow_quality** — Free cash flow and capital expenditure metrics
7. **strategy** — NLP-extracted insights (only when `--nlp` is enabled)

All numeric values are `null` (JSON null) when the corresponding data is not available in the filing.

## Error Handling

| Error | Behavior |
|-------|----------|
| Invalid ticker | Logs error, exits with code 1 |
| No 10-K for requested year | Lists available years for that ticker |
| NLP extraction fails | Logs warning, proceeds without strategy section |
| Network/EDGAR errors | Propagates with context to stderr |

## Dependencies

- `edgartools` — SEC EDGAR filing parsing
- `groq` — NLP strategy extraction (optional, only when `--nlp` is set)
- `pydantic` — Configuration management
- `python-dotenv` — Environment variable loading

## Configuration

The skill reads configuration from `.env`:

| Variable | Purpose | Required |
|----------|---------|----------|
| `EDGAR_USER` | EDGAR User-Agent identity | Yes |
| `GROQ_API_KEY` | Groq API key for NLP | Only when `--nlp` |
