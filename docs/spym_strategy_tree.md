# SPYM Strategy Tree — Bear Accumulation Proposal

**Status:** **PROPOSAL** — design approved in sandbox, pending sign-off before
forward use. Reference implementation: `src/strategy/notebooks/spym_exploration.ipynb`
(tracked 1:1; when a cell changes, update the tree). Production port:
`src/strategy/drift/` — the **drift-strategy** advisory engine (node-per-class
acyclic tree, JSON-stored positions with per-position stops/TPs, CLI:
`python -m src.strategy.drift advise|apply|replay|show`).

- **Universe:** SPYM (SPDR Portfolio S&P 500 ETF), daily bars, $10k sandbox
- **Regime classifier:** production `RegimeEngine` (`src/strategy/etf_regime/regime.py`) —
  rolling 5y log-regression z-score in residual-σ units, refit daily (no look-ahead)
- **Pricing:** `src.backtest.bs` Black-Scholes, IV = 20d rolling realized vol
  (synthetic — no real chains)

---

## 1. Problem

The previous design took a **−50% max drawdown** in the 2022 bear. Two causes:

1. **The bear gate lagged and misfired.** Bear was defined *only* as
   regression z ≤ −1.5, and the bear sleeve answered deep dips (IBS < 0.10)
   with naked 30-DTE calls. In a sustained bear, dips kept dipping: a cluster
   of calls expired ~worthless, ~−100% each at 10% stake.
2. **Nothing was building cost basis.** The bear sleeve bought decaying
   option exposure instead of accumulating cheap shares.

## 2. Proposal (decisions, all agreed 2026-12)

| # | Decision | Choice |
|---|----------|--------|
| 1 | **Bear gate** | **`EMA30 < EMA200` OR `regime z ≤ −1.5`** — EMA cross is the primary trend definition; z is an OR'd early-warning leg for dislocations that precede the cross. (EMA30 replaces EMA50 in the cross.) |
| 2 | **Bear behavior** | Dip-day **share accumulation** (5% of equity per add) to consistently lower cost basis. No stops, no CC overlay, **no exits while the bear persists**. |
| 3 | **Naked calls** | **Kept** (both regimes) — the sandbox showed they are the upside engine (see §5.2). |
| 4 | **CSP program** | Kept, re-gated on the new bear definition. |
| 5 | **Vertical spreads** | Rejected — not using option structures to fight drawdown. |
| 6 | **Execution** | **Options fill at the t+1 OPEN** (chains can't trade at the signal close); shares fill at signal-day close (MOC-style). |

## 3. Unified strategy tree

One flow: the bear gate routes the day, entries execute, and every executed
position carries its own exit logic.

```mermaid
flowchart TD
    A["Daily bar t<br/>Close, Open, High, Low, IBS,<br/>EMA 30 / EMA 200, regime z"] --> B{"BEAR?<br/>EMA30 < EMA200  OR  z <= -1.5"}

    %% ================= ENTRIES — NORMAL regime =================
    B -->|"NORMAL<br/>(EMA30 >= EMA200 and z > -1.5)"| N1{"Dip day?<br/>Close < EMA 200"}
    N1 -->|"no"| Z0["No action"]
    N1 -->|"yes"| N2{"IBS band"}
    N2 -->|"0.10 <= IBS < 0.20<br/>(shallow dip)"| X1["EXEC — t+1 close (MOC):<br/>BUY SHARES, 20% of equity"]
    N2 -->|"IBS < 0.10<br/>(deep exhaustion)"| X2["EXEC — t+1 OPEN:<br/>BUY 30-DTE ~0.85d CALL, 10% of equity"]
    N2 -->|"IBS >= 0.20"| Z0

    %% ================= ENTRIES — BEAR =================
    B -->|"BEAR"| R1{"Dip day?<br/>Close < EMA 200"}
    R1 -->|"yes"| X3["EXEC — t+1 close (MOC):<br/>BUY SHARES, 5% of equity per add<br/>(accumulation — no IBS filter)"]
    R1 -->|"yes"| R3{"IBS < 0.10?"}
    R3 -->|"yes"| X4["EXEC — t+1 OPEN:<br/>BUY 30-DTE ~0.85d CALL, 10% of equity"]
    R3 -->|"no"| R2
    B -->|"BEAR"| R2{"CSP program:<br/>no CSP currently open?"}
    R2 -->|"yes"| X5["EXEC — t+1 OPEN:<br/>SELL CSP @ -2.0d sigma band<br/>DTE 25 (Tier 1) / 10 (z <= -2.0), 15% of equity"]
    R2 -->|"no (one CSP at a time)"| Z0

    %% ================= EXITS — 30-DTE calls (X2, X4) =================
    X2 --> CA1{"Expiry reached?"}
    X4 --> CA1
    CA1 -->|"no"| CA2["Hold to expiry<br/>(no stop, no overlay)"]
    CA1 -->|"yes"| CA3["EXEC: SETTLE at intrinsic<br/>(0 if OTM)"]

    %% ================= EXITS — normal-regime shares (X1) =================
    X1 --> S1{"Close > EMA 200?<br/>(1 day)"}
    S1 -->|"yes"| S2["EXEC: SELL SHARES<br/>'recovered above EMA 200'<br/>+ close CC liability at mark"]
    S1 -->|"no"| S3{"Position value <= 85%<br/>of peak? (-15% trail)"}
    S3 -->|"yes"| S4["EXEC: SELL SHARES —<br/>trailing stop (backup)"]
    S3 -->|"no"| S5["Hold — run CC overlay"]
    S5 --> S6{"2 consecutive days<br/>Close > EMA 200, and no CC open?"}
    S6 -->|"yes"| S7["EXEC — t+1 OPEN: SELL COVERED CALL<br/>~0.15d, 30-DTE"]
    S6 -->|"no"| S5
    S7 --> S8{"CC expired?"}
    S8 -->|"yes"| S9["EXEC: SETTLE at intrinsic;<br/>roll = new CC at t+1 open<br/>if still 2d above EMA 200"]
    S8 -->|"no"| S5

    %% ================= EXITS — accumulation shares (X3) =================
    X3 --> A1{"Bear still on?<br/>EMA30 < EMA200 OR z <= -1.5"}
    A1 -->|"yes"| A2["Hold — NO stop, NO overlay,<br/>NO exits while bear persists"]
    A1 -->|"no — bear ended"| A3{"Close > EMA 200?"}
    A3 -->|"yes"| A4["EXEC: SELL SHARES<br/>'recovered above EMA 200 (post-bear)'"]
    A3 -->|"no"| A5{"Value <= 85% of<br/>post-bear peak?"}
    A5 -->|"yes"| A6["EXEC: SELL SHARES —<br/>-15% trail re-armed at bear end"]
    A5 -->|"no"| A3

    %% ================= EXITS — CSP program (X5) =================
    X5 --> P1{"Put liability <= 50%<br/>of premium?"}
    P1 -->|"yes"| P2["EXEC: BUY BACK PUT<br/>take-profit +50%"]
    P1 -->|"no"| P3{"Expiry reached?"}
    P3 -->|"no"| P4["Hold, mark daily"]
    P3 -->|"OTM"| P5["EXEC: EXPIRE — keep premium"]
    P3 -->|"ITM"| P6["EXEC: ASSIGNMENT<br/>buy shares @ strike K"]
    P6 --> P7["Hold shares + CC overlay<br/>0.15d 30-DTE, sold at t+1 open,<br/>2 consecutive days above EMA 200"]
    P7 --> P8{"z >= 0?<br/>(back on regression line)"}
    P8 -->|"yes"| P9["EXEC: SELL SHARES<br/>'exited at regression line'"]
    P8 -->|"no"| P7
```

Unused variant (kept in code): `simulate_dip_position(use_leap=True)` —
365-DTE LEAP with trailing stop + diagonal CC overlay. The default ladder
does not use it.

## 4. Execution conventions

- **Options (calls, CSPs, CC overlays and rolls): fill at the OPEN of the bar
  after the signal (t+1).** Signals are computed on the close; the chain
  cannot be traded at that close. Strike, premium, DTE, and expiry all anchor
  to the execution bar.
- **Shares / accumulation adds: fill at the signal-day close** (MOC-style —
  ETFs trade in the closing auction).
- Signals on the final bar with no execution bar available are skipped.

## 5. Sandbox findings (notebook, T+1-open run, data 2021 → 2026-12)

### 5.1 Headline

| Metric | Previous design | This proposal |
|--------|-----------------|---------------|
| **Max drawdown** | **−50%** (2022 call cluster) | **−35%** |
| Final equity ($10k start) | — | $38,139 (+281%) |
| 2022 (the DD year) | call cluster ≈ −50% | **net positive**: 43 trades, 86% win, +$1,392 |
| Trades executed / skipped (no cash) | — | 102 / 160 |

### 5.2 Per-sleeve P&L

| Sleeve | Trades | Win % | P&L |
|--------|-------:|------:|------:|
| accum (bear share adds) | 57 | 98% | +$2,506 |
| csp | 17 | 100% | +$182 |
| ema_call (normal-regime calls) | 12 | 83% | +$17,803 |
| ema_stock (normal-regime shares) | 8 | 100% | +$953 |
| sig_call (bear calls) | 8 | 63% | +$6,678 |

### 5.3 Why the naked calls were kept (analysis cell)

Naked 30-DTE calls: **20 trades, 75% win, +68% avg/trade, +$24.5k total**.
Share counterfactual at the same 20 entries: 95% win but only **+4.5% avg**.
The calls are the upside engine (2023+ snap-backs); shares are the basis
grinder. 2022 calls alone: 8 trades, 37% win, roughly flat (+$686) — the
accumulation sleeve underneath absorbed the bear.

### 5.4 Caveats (read before trusting any number above)

- **Cash starvation:** the accumulation sleeve fired ~197 dip-day adds; only
  ~57 executed — ~160 skipped "no cash". "Consistently lower cost basis" is
  currently first-come-first-served until the tank is dry (see §6).
- **Hindsight win rates:** every accumulation add exited into the 2023+
  recovery. In a bear that kept going, those adds would be open losses marked
  at the last bar. Do not extrapolate the 98%.
- **Synthetic pricing:** all option values are BS off RV(20) proxy; the large
  2026 call winners (+229%, +166%) are paper marks on near-dated expiries.
  Real chains will differ — calibrate VRP off the forward chain corpus.
- **Small sample:** 8–17 trades per sleeve over ~6 years.

## 6. Parameter reference (current values)

| Parameter | Value | Where |
|---|---|---|
| **Bear gate** | `EMA30 < EMA200` OR `z ≤ −1.5` | signal section, `bear` |
| Regime window / thresholds | 5y; +1.5 / −1.0 / −2.0 | `RegimeEngine` defaults |
| Dip day | Close < EMA 200 | signal section |
| Normal stock step IBS band | 0.10 ≤ IBS < 0.20 | `stock_mask` |
| Call step IBS trigger | IBS < 0.10 (both regimes) | `call_mask` |
| Stock size / accumulation size | 20% / **5% per add** | `SIZE_STOCK`, `ACCUM_SIZE` |
| Call size / structure | 10%; 30-DTE, 0.85Δ, hold to expiry | `SIZE_CALL`, `build_dip_trades` |
| Share exit (normal) | Close > EMA 200 (recovery) | `exit_above_ema=True` |
| Share backup stop | −15% from price peak | `TRAIL_SHARES` |
| **Accum exits** | none in bear; post-bear recovery > EMA200 + −15% trail re-armed | `simulate_accumulation_position` |
| CC overlay | 0.15Δ, 30-DTE, trigger 2d Close > EMA200, **sold/rolled at t+1 open** | `cc_delta`, `cc_dte`, `above2`, `cc_armed` |
| CSP strike / DTE | −2.0σ band; DTE 25 (Tier 1) / 10 (Extreme); **sold at t+1 open** | `simulate_csp` |
| CSP TP / size | 50% of premium; 15% of equity | `tp_fraction`, `CSP_SIZE` |
| Assignment exit | z ≥ 0 | `simulate_csp` shares phase |
| IV proxy | 20d rolling realized vol | `iv_proxy` |

## 7. Open questions / next steps

- [ ] **Cash starvation fix** — candidate: ring-fence a ~30% equity reserve for
      accumulation adds + trim add size (5% → 3%), so basis-grinding survives
      long bears instead of exhausting on the first dip cluster
- [ ] Locate the −35% DD window in the new run and attribute it by sleeve
- [ ] Production port: `EtfRegimeStrategy` / planner wiring once the sandbox
      design is signed off (permutation gate applies to any parameter change)
- [ ] Stock step 100% win rate (8 trades) — sample artifact risk; watch for the
      first −15% trail hit
- [ ] CSP sleeve is small by nature (~premium yield) — consider sizing off
      reserve or 2 concurrent CSPs
- [ ] Calibrate VRP once the forward chain corpus grows (etf-regime CLI runs)

## Change log

- **2026-12 (this revision):** **PROPOSAL** — bear gate redefined as
  `EMA30 < EMA200 OR z ≤ −1.5`; bear sleeve switched to dip-day share
  accumulation (5%/add, no exits in bear); naked calls kept (evidence §5.3);
  CSP re-gated; **all option fills moved to t+1 open**; unified single-tree
  flowchart; sandbox findings recorded (max DD −50% → −35%).
- **2026-12 (prior):** IBS ladder (stock 0.1–0.2 / 30-DTE calls <0.1) +
  regime-allocated sleeves + CSP program; share exit = recovery above
  EMA 200. Earlier: 30-DTE LEAP experiments → LEAP ride + CC → sigma-band
  gates → underlying shares. See notebook history.