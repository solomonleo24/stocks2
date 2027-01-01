# 10-K / 10-Q Shared-Row Alignment (2027-01)

## Problem

The annual `fundamentals` table and quarterly `quarterly_fundamentals` table each
stored DIFFERENT subsets of the same underlying data: quarterly rows carried raw
components (`current_liabilities`, debt legs, capex) that annual didn't expose as
columns, while annual stored derived ratios (`operating_margin`, `roe`, …) that
quarterly lacked entirely. Models consuming PIT data had to know which filing
type to ask for what — fragile and lossy.

## Decision

Make BOTH tables expose ONE shared column contract so consumers can read common
rows from whichever filing type is fresher:

1. **Quarterly schema gains** (raw + derived, migration via additive ALTERs in
   `FundamentalsStorage.__init__`): gross_profit, cost_of_revenue, inventories,
   accounts_receivable_net, current_assets/liabilities twins already existed for
   some, lease/debt detail columns, plus 8 ratio columns DERIVED AT WRITE TIME
   from the row's own values (`_fill_derived_ratios` in src/ingest/db.py).
2. **Annual schema gains** the shared RAW rows the extractor already computed but
   never persisted (gross_profit, cost_of_revenue, inventories, AR, CA/CL, debt
   legs) — upsert path extended; old DBs self-heal on init.
3. **PIT union surface** (`pit.PIT_UNION_COLUMNS`) now carries raw + derived
   columns with one key set for both forms; annual rows missing a value serve it
   NULL and `_normalize_union_row` recomputes derivable ratios at READ time from
   whatever raw values exist (legacy pre-alignment rows included).
4. **Consumer helper** `experiments.fund_features._pick_common(annual_rows,
   quarterly_rows)` merges per-field FRESHEST-WINS across filing types: newer
   filing_date wins ties-free; equal dates prefer the ANNUAL basis (fuller-year
   figures beat stub-quarter noise); any field only one side has falls back to it.

## Deliberate exclusions

- Operating-lease liabilities are OFF the shared contract: GAAP tags them
  inconsistently across filers (many bundle into "other liabilities"); half-
  populated would mislead D/E comparability. Funded-debt legs only.
- q/ytd-basis twins and text blobs stay OFF the union surface (read via
  query_quarterly directly).
- Ratios derive from THIS row's own revenue/income — never cross-row joins — so
  PIT safety is untouched.

## Known caveats

- Banks (JPM et al.) often don't tag us-gaap OperatingIncomeLoss → operating_margin
  stays None for financial-sector annuals even post-alignment. Trees/median
  imputation tolerate this; do NOT fabricate an operating-income proxy for banks.
- Foreign private issuers (ASML) file 20-F + 6-K, no 10-Qs — quarterly coverage
  is structurally impossible for them; signal reads fall back to annual rows.
- Quarterly derived ratios apply going forward from this change; historical 10-Q
  rows pre-dating migration were re-derived automatically? NO — they weren't
  re-run through upsert. Re-run `cli_backfill_quarters --force` per ticker if you
  need legacy rows carrying ratio columns; read-time derivation covers most needs.
