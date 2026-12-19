# Skill Plan: Fundamentals 10K Extraction

## Overview
Build a skill that extracts fundamentals from a single 10-K filing using the `@src/fundamentals/` library. The skill provides agents with a standardized JSON summary of company performance based on 10-K filing data.

## Requirements

### Inputs
1. **Ticker / company name** (required) — e.g., "AAPL", "Apple Inc."
2. **Date / FY year** (optional) — e.g., 2020 for FY2020. Defaults to latest 10-K.
3. **NLP flag** (T/F) — Enable/disable NLP strategy extraction from 10-K text sections.

### Output
A standardized JSON dict containing a curated summary of key fundamental metrics extracted from the 10-K filing.

## Architecture

```
User/Agent → Skill → CLI Script → FundamentalExtractor.from_year() → edgar API
                                             ↓
                              Fundamental.to_dict() → JSON output
```

## Files to Create

### 1. `.opencode/skills/fundamentals-10k/SKILL.md`
Skill definition file following the project's skill anatomy:
- Name: `fundamentals-10k`
- Trigger phrases: "extract fundamentals", "10K analysis", "fundamental extraction"
- Input parameters: ticker (required), year (optional), nlp (boolean flag)
- Workflow: call CLI entry point, parse JSON output
- Output format: standardized JSON dict

### 2. `.opencode/skills/fundamentals-10k/DESCRIPTION.md`
Detailed description including:
- Purpose and use cases
- Input/output specification
- When to use vs. when not to use
- Example usage scenarios

### 3. `.opencode/skills/fundamentals-10k/scripts/cli_10k.py`
CLI entry point that:
- Parses CLI arguments (ticker, year, nlp, output file, print flag)
- Calls `FundamentalExtractor.from_year()` (specific year) or `.from_company()` (latest)
- Optionally enables NLP extraction via `--nlp` flag
- Outputs `Fundamental.to_dict()` as JSON
- Writes to file via `--output` flag and/or prints to stdout via `--print`

### 4. `.opencode/skills/fundamentals-10k/resources/`
Placeholder directory for additional reference materials:
- SEC filing structure reference
- Metric glossary
- Example outputs

## Files to Modify

### `src/fundamentals/dataclass.py`
Add `to_dict()` method to `Fundamental` dataclass that returns a curated summary dict with these sections:

**Identifiers:**
- ticker, company_name, cik, fiscal_year_end, filing_date, period_end_date

**Key Raw Financials:**
- revenue, net_income, operating_income, free_cash_flow
- total_debt, cash_and_equivalents, total_assets, stockholders_equity, eps_diluted

**Profitability:**
- gross_margin, operating_margin, net_margin, roa, roe, roic

**Solvency:**
- current_ratio, quick_ratio, debt_to_equity, debt_to_assets

**Efficiency:**
- asset_turnover, inventory_turnover, receivables_turnover
- dso, dio, dpo, cash_conversion_cycle

**Cash Flow Quality:**
- fcf_margin, fcf_conversion, capex_pct_revenue

**Strategy (optional, NLP only):**
- business_highlights, key_risks, capex_outlook, capital_allocation, segment_highlights

### `src/fundamentals/extraction.py`
Add `from_year()` classmethod to `FundamentalExtractor`:

```python
@classmethod
def from_year(cls, ticker: str, year: int) -> Fundamental:
    """Fetch 10-K for a specific fiscal year from edgartools.
    
    Uses company.get_filings(form='10-K', year=year) to locate the
    appropriate filing, extracts its XBRL financials, and builds a
    Fundamental dataclass with all derived metrics.
    
    Args:
        ticker: Stock ticker symbol (e.g., "AAPL")
        year: Fiscal year to extract (e.g., 2020)
    
    Returns:
        Fundamental object with all raw financials, derived metrics,
        and optional NLP strategy extraction
    
    Raises:
        ValueError: If no 10-K filing found for the specified year
    """
```

Implementation approach:
1. Use `company.get_filings(form='10-K', year=year)` to find 10-Ks filed in that year
2. Get the `.latest()` filing object
3. Access `filing.financials` (edgar's Financials property on TenK objects)
4. Build Fundamental using existing `from_financials()` factory method

## Implementation Details

### CLI Argument Specification
```
cli_10k.py \
  --ticker AAPL \              # Required: stock ticker
  [--year 2020] \              # Optional: fiscal year (latest if omitted)
  [--nlp] \                    # Optional: enable NLP strategy extraction
  [--output report.json] \     # Optional: write JSON to file
  [--print]                    # Optional: print to stdout
```

### JSON Output Structure
The output is a flat, sectioned dict suitable for programmatic consumption:
- Always includes: identifiers, key raw financials, all derived metrics
- Conditionally includes: strategy section (only when NLP is enabled and extraction succeeds)
- All values are either the metric value or null (None) if unavailable

### Error Handling
- Missing ticker → clear error message
- No 10-K for specified year → list available years for that ticker
- NLP extraction failure → log warning, proceed without strategy section
- Network/EDGAR errors → propagate with context

### Dataclass Serialization
The `to_dict()` method uses a `_opt()` helper to convert `None` values to JSON-compatible nulls. Each section is independently optional — if the Fundamental object has missing data, those fields simply appear as null in the output.

## Testing Strategy
- Unit tests for `to_dict()` covering all sections and null handling
- Integration test for `from_year()` with a known ticker/year (e.g., AAPL 2020)
- CLI test verifying argument parsing and output format
- Edge cases: missing year, invalid ticker, NLP disabled

## Success Criteria
1. Skill is invokable via opencode agent without writing code
2. Output JSON is deterministic and standardized
3. Both year-specific and latest 10-K extraction work
4. NLP flag correctly enables/disables strategy extraction
5. All existing tests continue to pass after modifications
