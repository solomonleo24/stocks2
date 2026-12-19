---
name: fundamentals-10k
description: Extract fundamentals from SEC 10-K filings
---

# Fundamentals 10K Extraction

Extract comprehensive fundamental analysis from a single SEC 10-K filing.

## Trigger
Use this skill when the user asks to:
- Extract fundamentals from a 10-K
- Analyze company financials from annual filing
- Get a standardized summary of a company's performance
- Compare fundamentals across years

## Inputs

| Parameter | Required | Description | Example |
|-----------|----------|-------------|---------|
| `--ticker` | Yes | Stock ticker symbol | `AAPL`, `MSFT`, `GOOGL` |
| `--year` | No | Fiscal year (defaults to latest) | `2020` |
| `--nlp` | No | Enable NLP strategy extraction from 10-K text | Flag |
| `--output` | No | File path for JSON output | `report.json` |
| `--print` | No | Print JSON to stdout | Flag |

## Output

Standardized JSON dict with sections:

### Identifiers
- `ticker`, `company_name`, `cik`, `fiscal_year_end`, `filing_date`, `period_end_date`

### Financials (key raw values)
- `revenue`, `net_income`, `operating_income`, `free_cash_flow`
- `total_debt`, `cash_and_equivalents`, `total_assets`, `stockholders_equity`, `eps_diluted`

### Profitability
- `gross_margin`, `operating_margin`, `net_margin`, `roa`, `roe`, `roic`

### Solvency
- `current_ratio`, `quick_ratio`, `debt_to_equity`, `debt_to_assets`

### Efficiency
- `asset_turnover`, `inventory_turnover`, `receivables_turnover`
- `dso`, `dio`, `dpo`, `cash_conversion_cycle`

### Cash Flow Quality
- `fcf_margin`, `fcf_conversion`, `capex_pct_revenue`

### Strategy (NLP only, when `--nlp` is set)
- `business_highlights`, `key_risks`, `capex_outlook`
- `capital_allocation`, `segment_highlights`

## Workflow

1. User provides ticker (and optionally year and NLP flag)
2. Call the CLI script with the appropriate arguments
3. **Data validation checkpoint** — after extraction, the CLI checks for None values:
   - If all critical fields (`revenue`, `net_income`, `operating_income`, `total_assets`, `stockholders_equity`) are populated, proceed and insert into DB
   - If any critical field is missing, the CLI logs the missing fields and exits with code 1 when `--validate` is set
   - When fields are missing, add fallback keywords to `_from_statement` calls in `src/fundamentals/dataclass.py` (lines 255-258), then re-run
4. Parse the JSON output for the standardized summary
5. Use the extracted data for analysis, comparison, or strategy generation

### Adding missing keywords

When validation reports missing fields, inspect the XBRL income statement to find the correct label:

```bash
python -c "
from edgar import set_identity, Company
set_identity('your name your@email.com')
c = Company('TICKER')
f = c.get_financials()
df = f.income_statement().to_dataframe()
# Print all rows to find the label for the missing field
print(df[['label', '2024-12-31 (FY)']].to_string())
"
```

Then add a fallback keyword in `src/fundamentals/dataclass.py` at the appropriate `_from_statement` call:

```python
# Before (keyword only matches exact label):
revenue=_from_statement(income_stmt, "Revenue")

# After (falls back to alternative label if primary doesn't match):
revenue=_from_statement(income_stmt, "Revenue", ["Sales", "Total Revenue"])
```

## Notes

- The `--year` flag filters by the year the 10-K was filed, not necessarily the fiscal year end
- NLP extraction requires a working Groq API key (configured via `GROQ_API_KEY` env var)
- All metric values are null if not available in the filing
- The skill uses the `src/fundamentals` library for all data extraction and calculation
