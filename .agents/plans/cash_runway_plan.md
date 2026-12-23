# Cash Runway Hard Gate — Plan

## Purpose

Balance-sheet stress flag for the verdict pipeline. Answers: **if growth
stops today, can the company survive the next 2 years on its liquid
assets?** If not, the ticker is **dismissed** — a hard gate that forces a
DISTRESSED verdict deterministically, without consulting the LLM.

This is a flag, not a sizing tool. The runway estimate is intentionally
static (`liquid / burn`); it documents its own simplicity.

## Flowchart

```
fundamental_node (Node 2)
    │  per ticker: multiples + DCF + earnings power (existing)
    ▼
CashRunway.from_fundamental(fund, ttm_fcf, history_fcf)
    │  liquid = cash + short_term_investments
    │  burn   = max(0, -TTM_fcf) [+ dividends if FCF < 0]
    │  runway_years = liquid / burn        (None if burn == 0)
    │  gate_passed  = burn == 0 OR runway_years >= 2.0
    │                (missing data → passes; never blocks on unknowns)
    ▼
FundamentalResult.runway ──► raw_summary line (LLM sees it as context)
    │
    ▼
verdict_node (Node 4)
    │  gate_passed == False?
    │    YES → DISTRESSED (confidence 0.9), NO LLM call, skip prompt
    │    NO  → existing LLM path (runway line included in context)
    ▼
output_node — unchanged (DISTRESSED badge renders automatically)
```

## Component: `src/fundamentals/runway.py`

```python
MIN_RUNWAY_YEARS = 2.0   # hard-gate threshold

@dataclass
class CashRunway:
    ticker: str
    liquid_assets: Optional[float]        # cash + short_term_investments
    annual_burn: Optional[float]          # max(0, -TTM FCF) + dividends when burning
    runway_years: Optional[float]         # liquid / burn (None if not burning)
    burn_trend: str                       # WORSENING | STABLE | IMPROVING | UNKNOWN
    st_debt_coverage: Optional[float]     # liquid / short_term_debt (context only)
    stress_reasons: list[str]             # human-readable gate/stress notes
    gate_passed: bool                     # False only when burn > 0 and runway < 2y

    @classmethod
    def from_fundamental(cls, fundamental, ttm_fcf=None, history_fcf=None,
                         min_runway_years=MIN_RUNWAY_YEARS) -> "CashRunway"

def fetch_ttm_fcf(ticker: str) -> Optional[float]:
    """TTM FCF from yfinance quarterly cashflow (sum last 4 quarters).
    Returns None on any failure — caller falls back to 10-K FCF."""
```

Decisions (from sketch, approved):
- TTM FCF preferred over 10-K FCF (fresher); 10-K is fallback.
- Dividends add to burn only when FCF < 0 (a payer draining cash still burns).
- Burn trend from up to 3 fiscal years of FCF (context only, never gates).
- Missing inputs → `gate_passed=True` with reasons noting the gap.
- Interest coverage dropped from v1: `interest_expense` is hard-set to
  `None` during EDGAR extraction (dataclass.py) — no data to compute it.

## Integration

- `src/fundamentals/__init__.py` — export `CashRunway`.
- `state.py` — `FundamentalResult.runway: Optional[CashRunway] = None`.
- `nodes.py::fundamental_node` — compute runway (try/except per ticker);
  append runway line to `raw_summary`.
- `nodes.py::verdict_node` — **before** the LLM call: if
  `fund.runway and not fund.runway.gate_passed` → emit DISTRESSED
  (confidence 0.9, bear-heavy scenario_probs, gate rationale) and `continue`.
- `tools.py::format_valuation_lines` — runway/stress bullets for the report.

## Tests

- `tests/test_fundamentals/test_runway.py` — gate math (pass/fail/unknown),
  dividends-in-burn, trend classification, st-debt coverage, fetch fallback.
- `tests/test_verdict/test_nodes.py` — gate-fail forces DISTRESSED with no
  LLM call; gate-pass reaches LLM path.
- `tests/test_verdict/test_tools.py` — runway lines render in report.