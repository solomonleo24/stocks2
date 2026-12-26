# Sandbox → Trading-Flow Promotion Plan

**Status:** ready to implement — all open questions answered in-session after codebase review; scope EXPANDED (walk-forward engine moved INTO the kill-list)
**Branch:** `options-sandbox`
**Depends on:** `src/sandbox/` (commits `555a92a`, `d9279cd`, `f9c9a90`)

## Problem statement

A strategy validated in the sandbox dead-ends at a `Result`; promoting it to
live trading today requires re-implementing it in the bespoke `etf_regime`
planner, whose `production.py` facade is stubbed out. This plan makes the
sandbox the single trade-handling engine and adds a promotion bridge so a
sandbox-validated strategy flows directly to the live trading flow — all the
way to `place_*` orders — with strategies swappable and extensible per ticker.

## Locked decisions

1. **Scope** *(revised 2026-12-25, was: preserve)* — the options promotion path
   (etf_regime production responsibilities + sandbox strategies) AND removal of
   the legacy methodology entirely. The walk-forward daily-bar engine
   (`src/backtest/`) is KILLED: we are moving fully to the sandbox
   methodology. The turtle strategy ("doesn't work") goes with it. Verified:
   nothing under `src/sandbox/` imports `src.backtest`, so the sandbox is clean.
   Enumerated fallout lives in "Kill-list addendum" below.
2. **Execution depth** — promotion goes all the way to `place_option_order` /
   `place_equity_order`. The manual approval gate is REMOVED from our flow:
   RH has `human_must_approve_trades` toggled on in-app, so the broker is the
   sole approval gate. (`review_*` is still called first as a sanity check.)
   AGENTS.md Agent Rules must be updated to match.
3. **Legacy fate** — KILL the legacy promotion-path code outright (no adapters):
   `etf_regime/planner.py`, `production.py`, `strategy.py`,
   `strategy_enhanced.py`, `__main__.py`, `regime.py` (already ported to
   `src/sandbox/indicators/regime.py`), plus their tests and script/skill
   references. `SleeveProposal`'s shape moves into the new promotion package.
4. **Multi-ticker** — supported by spinning up one strategy instance per
   ticker after screening (the `screened_universe` table is the input). The
   orchestrator loops; the engine stays single-ticker by design.

## Block diagram

```
                     ┌─────────────────────────────────────┐
                     │    VALIDATED STRATEGY (sandbox)     │
                     │  Strategy cls + params + Result     │
                     └──────────────┬──────────────────────┘
      screened_universe             │ PromotionManifest (per ticker)
      (screen passers)              ▼
            │                 ┌──────────────────────────┐
            │                 │        EngineCore        │
            │                 │ harness·broker·portfolio │
            │                 │ lifecycle·margin         │
            │                 └────────────┬─────────────┘
            │   Live data (RH)             │ Context
            │   historicals/chains/        │
            │   quotes/positions           ▼
            │                 ┌──────────────────────────┐
            ├─ MarketSource ─▶│        Strategy          │ (unmodified,
            │                 │   one instance/ticker    │  e.g. Drift)
            │  QuoteSource    └────────────┬─────────────┘
            ├─ SyntheticQuoteSource (BS)   │ Order[]
            └─ LiveQuoteSource (RH)        │
                  ┌────────────────────────┴────────────────────┐
            BACKTEST mode                                 LIVE mode (new)
                  │                                             │
                  ▼                                             ▼
         ┌─────────────────┐                      ┌────────────────────────┐
         │  Harness fills  │                      │    OrderTranslator     │
         │ (synthetic BS)  │                      │ Order → RH legs        │
         └────────┬────────┘                      │ + option_id UUID map   │
                  │                               │ + open/close from live │
                  │                               │   positions            │
                  │                               └───────────┬────────────┘
                  │                                           │ RHOrder[]
                  │                                           ▼
                  │                               ┌────────────────────────┐
                  │                               │    ProposalBuilder     │
                  │                               │ → PromotionProposal[]  │
                  │                               │  (advisory record +    │
                  │                               │   audit log)           │
                  │                               └───────────┬────────────┘
                  │                                           │  (NO approval
                  │                                           │   gate — RH
                  │                                           │   in-app gate)
                  │                                           ▼
                  │                               ┌────────────────────────┐
                  │                               │       Executor         │
                  │                               │ review_* → place_*     │
                  │                               │ (ref_id idempotency)   │
                  │                               └───────────┬────────────┘
                  │                                           │ order_id + fills
                  │                                           ▼
                  │                               ┌────────────────────────┐
                  │                               │   PositionReconciler   │
                  │                               └───────────┬────────────┘
                  ▼                                           ▼
         ┌────────────────────────────────────────────────────────────┐
         │ Storage (SQLite): manifests · proposal/audit log ·         │
         │ order+fill ledger · reconciled positions                   │
         └──────────────────────────────┬─────────────────────────────┘
                                        ▼
                  Reconciled portfolio + P&L + audit trail
```

## Unit operations

| # | Block | Input | Output |
|---|-------|-------|--------|
| 1 | `PromotionManifest` | Strategy cls + params + sandbox `Result`/sweep + risk limits | frozen `PromotionManifest` (strategy, params, symbol, validated-on window, caps) |
| 2 | `QuoteSource` *(abstract)* | `Instrument` + date | `Quote` (+ UUID when live) |
| 2a | ├ `SyntheticQuoteSource` | BS `ChainBuilder` | synthetic `Quote` |
| 2b | └ `LiveQuoteSource` | `get_option_instruments` → `get_option_quotes` | live `Quote` + `Option`→`option_id` map |
| 3 | `MarketSource` *(abstract)* | symbol + date range | bars/history/spot/RV (synthetic=yfinance `MarketData`; live=RH `get_equity_historicals`/`get_equity_quotes` — history may stay yfinance since only current quotes must be live) |
| 4 | `Context` *(seam)* | manifest + `QuoteSource` + `MarketSource` | strategy-facing `Context` (same interface as today) |
| 5 | `EngineCore` | `Strategy` + `Context` | `Order[]`, `Fill[]`, positions, `Result` (unchanged) |
| 6 | `OrderTranslator` | `Order` + live positions + UUID map | `RHOrder[]` (legs: `option_id`, side, position_effect, ratio_quantity; direction; type=limit; price=net premium; `ref_id`) |
| 7 | `ProposalBuilder` | `RHOrder` + live quote | `PromotionProposal[]` (SleeveProposal-shaped advisory record; written to audit log) |
| 8 | `Executor` | approved `RHOrder` | `order_id` + fills via `review_option_order`→`place_option_order` / `review_equity_order`→`place_equity_order` |
| 9 | `PositionReconciler` | fills + `get_option_positions`/`get_equity_positions` | reconciled portfolio (drift detection vs engine state) |
| 10 | `PromotionOrchestrator` | `screened_universe` passers + manifest registry | per-ticker spin-up → run → promote → reconcile loop |

## Legacy kill-list (decision 3)

Delete (no adapters):

- `src/strategy/etf_regime/planner.py` (SleevePlanner, RegimeConfig)
- `src/strategy/etf_regime/production.py` (EtfRegimeProduction stubs)
- `src/strategy/etf_regime/strategy.py`, `strategy_enhanced.py`
- `src/strategy/etf_regime/__main__.py` (CLI — replaced by sandbox promotion CLI)
- `src/strategy/etf_regime/regime.py` (ported to `src/sandbox/indicators/regime.py`)
- Tests: `tests/test_strategy/test_planner.py`, `test_regime.py`,
  `test_etf_regime_strategy.py` (replaced by sandbox tests)
- Scripts: `scripts/run_etf_regime_permutation.py`,
  `scripts/run_etf_regime_shuffle_permutation.py` (import
  `etf_regime.strategy.EtfRegimeStrategy`)

Repoint (must not break):

- `.agents/skills/etf-regime-unified/SKILL.md` (+ README), `etf-regime/SKILL.md`,
  `etf-regime-multi-ticker/SKILL.md` — reference
  `src.strategy.etf_regime.regime` / the old CLI; rewrite against the sandbox
  promotion flow.
- `src/sandbox/tests/test_indicators.py:26` — parity test imports the legacy
  `RegimeEngine`; drop the parity assertion when the legacy module is deleted
  (parity is already proven and recorded).
- `src/sandbox/indicators/regime.py:3` docstring + `src/backtest/bs.py:4`
  docstring reference the legacy planner — update comments.
- `AGENTS.md` — Agent Rules (per-trade in-session approval → RH in-app gate is
  the sole gate) and the Daily Trading Workflow step 3 (promotion CLI replaces
  the bespoke planner path).

(No longer preserved — see decision 1 revision.)

## Kill-list addendum (2026-12-25: walk-forward engine + turtle)

Verified importers before writing this — delete or port each during step 8.
Note `src/sandbox` itself has ZERO imports of `src.backtest`; it carries its own
pricing (`sandbox/pricing/black_scholes.py`) and market data layers.

Delete (imports confirmed by grep):

- **Entire `src/backtest/` package** (`engine.py`, `portfolio.py`, `data.py`,
  `bs.py`, `report.py`). Importers to remove with it:
  - `src/validation/annual.py`, `forward.py`, `permutation.py`
    (→ likely kill all of `src/validation/`; strategy-creator skill flow dies too)
  - `scripts/run_etf_regime_permutation.py`, `run_etf_regime_shuffle_permutation.py`
    (already on the original kill-list via etf_regime.strategy)
  - `tests/test_backtest/` (all), plus legacy tests already listed above
- **Turtle modules** ("doesn't work, can go"):
  - `src/strategy/turtle/` (+ planner, rv_floor, rvol_gate, earnings_gate,
    indicators) and `src/strategy/improved_turtle.py`
  - `src/strategy/swing_*` lab modules are adjacent — flagged, confirm at
    enumeration time rather than assumed
- **Flagged, NOT yet decided** (list for confirmation before deleting in step 8):
  - `src/mcp/turtle_server.py` — the osc-breakout watchdog MCP server; killing
    the backtest engine takes its turtle_rev pipeline down, but this is a live
    background service + the whole `osc-breakout` skill. Decide: kill alongside,
    or keep as standalone daily-bar tool?
  - `src/signals/turtle_ema_gate.py` (only real signal importing turtle code;
    rest of `src/signals/` may survive if validation harness stays)
  - `src/technical/options_stats.py` imports `src.backtest` — port or delete
  - Skills to repoint/remove in AGENTS.md + `.agents/skills/`: `stock-screen`,
    `osc-breakout`, `strategy-creator` (references walk-forward flow), and the
    three etf-regime skills per the original list

## Build steps (proposed order)

1. **QuoteSource/MarketSource seams** — extract the abstract interfaces from
   `ChainBuilder`/`MarketData`; wrap today's behavior as
   `SyntheticQuoteSource`/`SyntheticMarketSource`. No behavior change; all 87
   sandbox tests must pass.
2. **`LiveQuoteSource` + UUID resolution** — RH-backed quotes via MCP
   (`get_option_instruments`, `get_option_quotes`), `Option`→`option_id` map,
   live spot. Offline-testable with a recorded-chain fixture.
3. **`OrderTranslator`** — Order → RHOrder (side/position_effect from signed
   qty + live positions, limit = net premium, `ref_id` idempotency key).
   Pure function; unit-testable without network.
4. **`ProposalBuilder` + audit log** — PromotionProposal (SleeveProposal shape)
   written to SQLite before every placement.
5. **`Executor`** — review → place (options + equity; equity legs are IN scope
   as a proof-of-concept). DRY-RUN BY DEFAULT: review-only unless `--execute`
   passed; later allow per-strategy on/off toggles for strategies that still
   need tuning (decision Q3). Pre-flight guard: fail closed if
   `get_trade_approval_setting(human_must_approve_trades)` reads false or the
   account is not `agentic_allowed`. Multi-leg enforcement: OrderTranslator must
   reject spreads until the account reaches option_level_3 (Q9) — v1 places
   single-leg options orders only.
6. **`PositionReconciler`** — reconcile engine portfolio vs RH positions AND the
   approval lifecycle. Because `place_*` under `human_must_approve_trades=true`
   returns an APPROVAL (state `APPROVAL_STATE_PENDING` + `approval_url`) instead
   of placing immediately, the Executor stores three ids per trade — our
   `ref_id`, the broker-returned `approval_id`, and the final order id — and the
   run POLLS (`get_trade_approvals` / `get_option_orders` / `get_equity_orders`)
   to terminal states so problems surface gracefully in-run (decision Q8).
   Never resubmit while an approval is pending; never mint a new ref_id for it.
7. **`PromotionOrchestrator` + CLI** — read `screened_universe`, spin up one
   strategy instance per ticker, run the live pipeline;
   `python -m src.sandbox.promote --tickers ... --strategy drift [--execute]`.
8. **Legacy kill + skill/AGENTS.md repoint** — delete per kill-list, update
   skills, update AGENTS.md Agent Rules, fix the parity test.

## Resolved decisions (answered 2026-12-25 post-review)

All seven original open questions plus two review findings are settled:

1. **Walk-forward engine → KILL.** Moving fully to sandbox methodology.
   Walk-forward engine removed from preservation and moved into the kill-list
   (see decision 1 revision + addendum). Turtle strategy goes with it.
2. **History source → yfinance for historical bars; RH only for CURRENT
   quotes/positions/chains.** Keep cached `MarketData` for regime/ATR/RV math;
   revisit if we ever want zero external data deps.
3. **Dry-run default → YES.** CLI defaults to review-only (no `place_*`);
   `--execute` opts in per run. Future: per-strategy dry-run toggles for
   strategies still being tuned. Add fail-closed guard reading
   `get_trade_approval_setting` before any placement (belt-and-suspenders,
   since our own approval gate is removed per decision 2).
4. **Cadence → manual after screening**, wired into night/morning check-in
   later once v1 proves out. Given the approvals-pending flow, promotion is
   naturally two-phase anyway (submit → approve in app → reconcile).
5. **`ref_id` scheme → confirmed** (`sandbox-{manifest_hash}-{order_tag}-{bar_date}`;
   RH accepts ≤256 bytes, unique per logical order, re-sent on transport-failure
   retries). Position_effect/open-close detection → FRESH live-position read per
   order, engine view as fallback. Ledger must store THREE ids per trade:
   ours-ref_id + broker-approval_id + final-order-id (when Trade Approvals is
   on, the placed order carries the approval's id as its ref_id — expected).
6. **Equity legs → IN scope** as at least a proof-of-concept
   (`review_equity_order`/`place_equity_order` exist and are designed for);
   not options-only.
7. **Failure policy → skip + log to audit table + continue; never abort the
   batch.** Rejected/cancelled orders are marked terminal — no auto-retry of
   placement; only transient TRANSPORT failures retry with the SAME ref_id.
8. **(NEW) Approval lifecycle → POLL IN-RUN** until orders reach terminal
   states (approved+filled / declined / expired / rejected), handling issues
   gracefully rather than fire-and-forget. Executor flow becomes:
   review → place → capture approval → poll to terminal → reconcile.
9. **(NEW) Account capability: `agentic_allowed=true` but NOT option_level_3
   yet → PCS / multi-leg spreads OFF for now.** v1 places single-leg options
   orders only (RH rule: multi-leg opening requires L3). OrderTranslator must
   hard-enforce this (reject spread-shaped orders with a clear message) so the
   DriftRevEngine's PCS sleeve is gated off via manifest config, not left to
   fail at placement. Re-enable when the account reaches L3.