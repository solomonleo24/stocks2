# Plan: Cache-Aware 10-K Fundamentals Lookup

## Problem Statement

The analysis LangGraph workflow currently calls `FundamentalExtractor.from_company()` and `from_year()` directly, which hit EDGAR on cache misses. We need a time-windowed cache lookup (filing_date within past 12 months) that falls through to EDGAR on miss, caching the result for future calls.

## Unit Operations

| # | Block | Input | Output | Location |
|---|-------|-------|--------|----------|
| 1 | `get_fundamental_cached(ticker)` | `ticker: str` | `dict \| None` | `cache.py` (new) |
| 2 | `get_cached_or_fresh(ticker)` | `ticker: str` | `Fundamental` | `cache.py` (new) |
| 3 | `get_fundamental_1y_by_year(ticker, year)` | `ticker, year` | `dict \| None` | `cache.py` (new) |
| 4 | `get_cached_or_fresh_year(ticker, year)` | `ticker, year` | `Fundamental \| None` | `cache.py` (new) |
| 5 | Update `extract_target_fundamentals()` | — | — | `analysis_nodes.py` |
| 6 | Update `extract_peer_fundamentals()` | — | — | `analysis_nodes.py` |

## Flowchart

```
  Graph Node Calls get_cached_or_fresh(ticker)
       │
       ▼
  ┌──────────────────────────────┐
  │ get_fundamental_cached(ticker)│
  │  SQL: WHERE ticker=?          │
  │    AND filing_date >=         │
  │      date('now','-12 months') │
  │  ORDER BY filing_date DESC    │
  │  LIMIT 1                      │
  └──────┬───────────────┬───────┘
         │ HIT           │ MISS
         ▼               ▼
    _from_cache()   from_company() → EDGAR
                    → cache_filing_data()
         │               │
         └───────┬───────┘
                 ▼
           Fundamental
```

## Key Decisions

- Time window: `filing_date` (not `period_end_date`) — when SEC received the filing
- Integration: New `get_cached_or_fresh()` function replaces `from_company()` calls in graph nodes
- Previous year: Also uses time-windowed lookup (`get_cached_or_fresh_year`)
- Existing `FundamentalExtractor` code unchanged — new functions delegate to it on miss
