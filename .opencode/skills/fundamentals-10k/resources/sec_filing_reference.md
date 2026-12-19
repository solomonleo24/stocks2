# SEC 10-K Filing Structure Reference

This document provides context on the structure of SEC 10-K filings, which is useful for understanding what data the fundamentals extraction skill accesses.

## Key 10-K Sections Used

### Item 1 — Business Description
Describes the company's business, products/services, competitive conditions, and regulatory environment. Used by NLP extraction for **business_highlights**.

### Item 1A — Risk Factors
Enumerates material risks facing the company. Used by NLP extraction for **key_risks**.

### Item 7 — Management's Discussion & Analysis (MD&A)
Management's narrative explanation of financial condition, results of operations, and forward-looking outlook. Used by NLP extraction for **capex_outlook**, **capital_allocation**, and **segment_highlights**.

## XBRL Financial Data

The 10-K filing includes inline XBRL (iXBRL) data that maps financial statement line items to standardized SEC taxonomy concepts. The `src/fundamentals` library extracts these values using the `edgartools` Financials accessor methods.

### Income Statement Concepts
| Field | SEC Taxonomy Concept |
|-------|---------------------|
| Revenue | `revenue` |
| Cost of Revenue | `costOfRevenue` |
| Gross Profit | `grossProfit` |
| Operating Income | `operatingIncome` |
| Net Income | `netIncome` |
| EPS (Diluted) | `earningsPerShareDiluted` |

### Balance Sheet Concepts
| Field | SEC Taxonomy Concept |
|-------|---------------------|
| Total Assets | `assets` |
| Cash & Equivalents | `cashAndCashEquivalentsWorkingCapital` |
| Total Debt | `longTermDebt` + `longTermDebtDueWithinOneYear` |
| Stockholders' Equity | `stockholdersEquity` |

### Cash Flow Statement Concepts
| Field | SEC Taxonomy Concept |
|-------|---------------------|
| Operating Cash Flow | `netCashProvidedByUsedInOperatingActivitiesContinuingOperations` |
| Capital Expenditures | `paymentsForProceedsFromAcquisitionOfPropertyPlantAndEquipmentNet` |
| Free Cash Flow | Calculated: Operating CF - CapEx |

## Metric Definitions

### Profitability Metrics
- **Gross Margin** = Gross Profit / Revenue
- **Operating Margin** = Operating Income / Revenue
- **Net Margin** = Net Income / Revenue
- **ROA** = Net Income / Total Assets
- **ROE** = Net Income / Stockholders' Equity
- **ROIC** = NOPAT / Invested Capital
  - NOPAT = Operating Income × (1 - Tax Rate)
  - Invested Capital = Stockholders' Equity + Total Debt - Cash

### Solvency Metrics
- **Current Ratio** = Current Assets / Current Liabilities
- **Quick Ratio** = (Current Assets - Inventory) / Current Liabilities
- **Debt-to-Equity** = Total Debt / Stockholders' Equity
- **Debt-to-Assets** = Total Debt / Total Assets

### Efficiency Metrics
- **Asset Turnover** = Revenue / Total Assets
- **Inventory Turnover** = COGS / Inventory
- **Receivables Turnover** = Revenue / Accounts Receivable
- **DSO** = 365 / Receivables Turnover (Days Sales Outstanding)
- **DIO** = 365 / Inventory Turnover (Days Inventory Outstanding)
- **DPO** = 365 / (COGS / Accounts Payable) (Days Payable Outstanding)
- **Cash Conversion Cycle** = DSO + DIO - DPO

### Cash Flow Quality Metrics
- **FCF Margin** = Free Cash Flow / Revenue
- **FCF Conversion** = Free Cash Flow / Net Income
- **CapEx % Revenue** = Capital Expenditures / Revenue
