# SPYM Bear Accumulation Plan — SMA/EMA-Cross Bear Gate + Dip Share Accumulation

**Date:** 2026-12-22
**Status:** Approved design, pending implementation in
`src/strategy/notebooks/spym_exploration.ipynb` (sandbox; `docs/spym_strategy_tree.md`
updated after validation).

## Problem Statement

The live IBS-ladder strategy took a **−50% max drawdown** in the 2022 bear: the
bear sleeve (regime z ≤ −1.5) fired IBS < 0.10 dip entries as naked 30-DTE
0.85Δ calls that expired worthless in a string of consecutive dips. The bear
definition itself (z-only) also lags dislocations that precede trend breaks.
We need a better bear gate and, while in bear, a mechanism that **consistently
lowers cost basis** instead of buying decaying options exposure.

## Decisions (agreed)

| # | Question | Decision |
|---|----------|----------|
| 1 | Bear-market definition | **`(EMA30 < EMA200) OR (regime z ≤ −1.5)`** — EMA cross is the primary trend gate; z is an OR'd early-warning leg. EMA30 replaces EMA50 in the cross (EMA50 kept as an indicator only). Replaces `bear = z ≤ −1.5` for all sleeve gating. |
| 2 | Naked calls (IBS < 0.10) | **Keep as-is** — both sleeves (normal + bear), 30-DTE ~0.85Δ, 10% stake, hold to expiry. Evaluated via the notebook's new "naked-call sleeve" analysis cell before final sign-off; kept per human decision 2026-12-22. |
| 3 | Bear share accumulation | On **every bear dip day** (Close < EMA200 while BEAR): **BUY shares, 5% of equity per add**. No IBS filter. Replaces the old bear stock step (IBS 0.1–0.2 + CC overlay). |
| 4 | Bear exits | **Nothing sells while BEAR holds** — no −15% trail, no CC overlay, no recovery exit on accumulation shares. When BEAR ends (EMA30 ≥ EMA200 **and** z > −1.5), shares revert to normal stock-step rules (recovery exit > EMA200, CC overlay re-enabled). |
| 5 | CSP program | **Keep**, re-gated on the new BEAR definition (was z ≤ −1.5 only). Simulation logic unchanged (−2.0σ strike, DTE 25/10, 50% TP, assignment → shares, exit z ≥ 0). |
| 6 | Vertical spreads | **Rejected** — not using option structures to fight the drawdown (human decision). |

### Behavioral consequences (watch during validation)

- The widened bear gate moves some days from "normal" to "bear": dips there
  become 5% accumulation adds instead of 20% stock steps, and CSP eligibility
  widens. Expect **more, smaller** bear entries.
- The z-only bear in 2022 was already active Jan–May; the EMA-cross leg mainly
  adds bear days *around* z spikes (e.g. late-2022 chop, 2023 early recovery
  whipsaw). Verify the EMA30/EMA200 cross doesn't reclassify extended bull
  pullbacks (e.g. 2023–2024) as bear.

## Unit Operations

| Block | Where | Input | Output | Transform |
|-------|-------|-------|--------|-----------|
| `bear_mask` | notebook signal section | `ema_30`, `ema_200`, `regime_z` | `bear: Series[bool]` | `(ema_30 < ema_200) \| (regime_z <= -1.5)`. **Edit**: replaces current `bear` definition. |
| `simulate_accumulation_position()` | notebook sim section (new fn, reuses `bs` adapters) | entry date | leg frame (`net_value` = Close; no overlay, no stop) + exit scan | Hold through bear; after BEAR ends, apply normal stock-step exit (first Close > EMA200 after bear end, −15% trail from peak re-armed at bear end). |
| `build_accumulation_trades()` | notebook signal section (new fn) | bear dip-day dates | trade dicts: `kind="accum"`, size 5%, premium = entry Close | One trade per bear dip day; sequential (each add independent). |
| `build_dip_trades()` | notebook | signal dates | trade dicts | **Edit**: stock step only for `~bear` (`ema_stock`); bear stock step (`sig_stock`) removed → replaced by accumulation. Call mode unchanged. |
| `simulate_csp()` / `build_csp_trades()` | notebook | — | CSP trade dicts | **Edit**: entry gate uses new `bear_mask`. Internals unchanged. |
| `run_portfolio()` | notebook | trade list | equity curve, trade log, stats | **Unchanged** (ledger already generic over trade dicts). |
| Analysis cell "Naked-call sleeve" | notebook (already added) | `trade_log` | contribution + share counterfactual | Done — keeps Decision 2 auditable. |
| Doc sync | `docs/spym_strategy_tree.md` | validated results | updated entry/exit trees, params, change log | After re-run. |

## Flowchart

```mermaid
flowchart TD
    A["Daily bar: Close, EMA30, EMA200, IBS, regime z"] --> B{"BEAR?<br/>EMA30 < EMA200  OR  z <= -1.5"}

    %% ---------------- bear sleeve ----------------
    B -->|"yes — BEAR"| C{"Dip day?<br/>Close < EMA200"}
    C -->|"no"| Z1["No action"]
    C -->|"yes"| D["EXEC: BUY SHARES (accumulation)<br/>stake = 5% of equity per add<br/>NO CC overlay, NO stop, NO exits in bear"]
    D --> D2{"IBS < 0.10?<br/>(calls kept per Decision 2)"}
    D2 -->|"yes"| D3["EXEC: BUY 30-DTE ~0.85d call<br/>stake 10%, hold to expiry<br/>(unchanged)"]
    D2 -->|"no"| D4["Hold accumulated shares"]

    D --> E{"Bear ends?<br/>EMA30 >= EMA200 AND z > -1.5"}
    E -->|"no"| D
    E -->|"yes"| F["Accumulation shares revert to<br/>normal rules: recovery exit > EMA200<br/>-15% trail + CC overlay re-armed"]

    B -->|"no — NORMAL"| G{"IBS ladder (unchanged)"}
    G -->|"0.10 <= IBS < 0.20"| H["EXEC: BUY SHARES 20%<br/>+ CC overlay, recovery exit > EMA200"]
    G -->|"IBS < 0.10"| I["EXEC: BUY 30-DTE ~0.85d call<br/>stake 10%, hold to expiry"]
    G -->|"IBS >= 0.20"| Z2["No action"]

    %% ---------------- CSP program ----------------
    B -->|"yes — BEAR"| E2{"CSP program:<br/>no CSP currently open?"}
    E2 -->|"yes"| P["EXEC: SELL CSP @ -2.0d sigma band<br/>DTE 10 (z <= -2.0) / 25, stake 15%<br/>(gating re-based on new BEAR def)"]
    E2 -->|"no"| Z3["No action — re-check next bar"]
```

## Validation checklist (before doc sync)

- [ ] Re-run full $10k ledger; report final equity, **max DD vs −50% baseline**, per-sleeve P&L
- [ ] 2022 re-check: accumulation adds vs old call cluster — DD contribution by sleeve
- [ ] Bear-day census: how many days flip normal→bear vs the old z-only gate (esp. 2023–2024)
- [ ] Naked-call analysis cell output reviewed (Decision 2 audit trail)
- [ ] Update `docs/spym_strategy_tree.md` (entry tree, exit tree, params, change log)