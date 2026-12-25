# Osc-Breakout: Burst Velocity Rationale & Probability Distributions

A reference doc for the `turtle_rev` oscillator strategy
(`src/strategy/turtle_rev/`). Covers why the **burst sleeve** keys off a
velocity *spike* (not a reversal), and the probability distributions
behind every threshold and price.

Sources:
- Skill: `.agents/skills/osc-breakout/SKILL.md`
- Plan: `.agents/plans/turtle_rev_oscillator_plan.md` (empirical findings §3–§6)
- Code: `src/strategy/turtle_rev/features.py`, `backtest.py`, `daily.py`,
  `models.py`, and `src/backtest/bs.py`

---

## Part 1 — Why the burst sleeve uses velocity *increasing*

### The core mechanic

The burst sleeve fires when **velocity spikes** — not when price is
stretched. In code (`features.py`):

```python
v = y.diff()                          # raw velocity of displacement
sig_v = v.rolling(78).std()           # σ of velocity over ~1 trading day
burst = |v| > 2·σ_v                   # velocity more than 2σ above its norm
```

When `v` bursts, the sleeve reads the **sign** of `v` to pick direction
(`backtest.py`):

```python
direction = 1 if v_arr[i] > 0 else -1
typ = "call" if direction > 0 else "put"
```

So an **upward** velocity burst buys calls; a **downward** burst buys
puts. It is a *momentum-continuation* bet dressed in mean-reversion
clothing.

### The rationale — three empirical pillars

**1. Velocity bursts mark "flow events" that continue (plan §4c).**

After `|v| > 2σ`, the probability the move continues is **96–100%** at
1–3h horizons vs a **73–88%** baseline — a +12 to +23 point lift. A 2σ
velocity spike is a rare, information-rich event (a large order-flow
imbalance hitting the tape), and the trend tends to keep going after it.
That's the entire basis for buying in the direction of the burst rather
than fading it.

**2. Velocity is deliberately left trend-inclusive (plan §5.6 / §6b).**

This is the counter-intuitive part. You'd expect a *mean-reversion*
strategy to use the **detrended** oscillation `yo`. But the burst uses raw
`v = y.diff()`, which still contains the trend. A/B test in the backtest:

| Velocity basis | P&L | Win rate |
|---|---|---|
| Raw, trend-inclusive `v` (shipped) | **+$11.6k** | **69%** |
| Fully detrended `yo.diff()` | +$3.5k | 47% |

Detrending velocity **collapses the edge**. The reason: the burst is
really riding the fact that the SMA200 anchor *lags* the EMA30 position —
when `v` bursts, you're capturing momentum **relative to a lagging
anchor**, not pure oscillation. The "mean-reversion" label is somewhat a
misnomer; the burst sleeve is a short-horizon momentum-follow on a lagged
anchor. (Caveat in the plan: a faster/adaptive anchor could change or
remove this edge.)

**3. The burst must fire *within* the band, not outside it (regime
separation).**

The burst gate requires `not outside_arr[i]` — i.e., price is **not** yet
beyond the ±3σ bound (`backtest.py`). This keeps the burst sleeve a
range-tape, continuation-within-noise bet. The *opposite* extreme (closes
beyond the bound, ≥2 consecutive) is the **breakout** sleeve, which only
fires on high ADX. One oscillator, two regime-separated expressions:

- **Burst:** velocity spike, *inside* the band, low ADX → follow the
  short-horizon flow.
- **Breakout:** position *outside* the band, high ADX → join the sustained
  trend.

---

## Part 2 — `outside_arr` and the "reversal" misconception

### `not outside_arr[i]` means "inside the band"

`outside_arr` is just the boolean `outside` column from `features.py`:

```python
outside = (yo.abs() > bound) & bound.notna()
```

So:
- `outside_arr[i] == True` → at bar *i*, the **detrended displacement
  `yo`** is beyond the ±3σ_yo bound.
- `not outside_arr[i]` (what the burst requires) → `yo` is **within** the
  ±3σ band, i.e. price has **not** stretched to an extreme.

It is a statement about **position** (`yo`, how far displacement is from
its local center) — **not** about velocity `v`.

### The burst is NOT a reversal bet

The burst sleeve is **not** expecting a reversal. It is a **continuation**
bet. The actual gate (`backtest.py`):

```python
burst          = |v| > 2·σ_v              # velocity spiked
within_band    = not outside_arr          # yo is INSIDE the ±3σ band
adx_ok         = ADX < 20                 # range regime
direction      = 1 if v > 0 else -1       # follow the sign of the spike
typ            = "call" if v > 0 else "put"
```

Full burst condition:

> **Velocity just spiked (`|v| > 2σ`), price is still inside its normal
> band (not at an extreme), and we're in a low-ADX range regime → bet that
> the move CONTINUES in the direction of the spike.**

### Untangling the common misreading

| Misreading | Actually |
|---|---|
| "\|v\| is increasing" | `\|v\| > 2σ_v` — velocity **spiked** above its own noise level (not "increasing") |
| "at a bound" | **Not** at a bound — the burst requires `not outside_arr`, i.e. **inside** the band, away from the bound |
| "expecting a reversal?" | **No** — it expects **continuation** in the direction of the velocity spike |

### Why "inside the band" matters

The burst deliberately avoids the extremes. The logic is a **two-regime
split of one oscillator**:

- **Inside the band + velocity spike + low ADX** → a flow event happens
  *within* normal range. These continuation events (P(continue) = 96–100%
  at 1–3h per plan §4c) are what the burst trades. The move is
  noise-plus-flow, not a structural break, so it tends to keep going a bit
  then fade — and a short-dated option in the spike's direction captures
  that continuation.

- **Outside the band (≥2 consecutive) + high ADX** → that's the **breakout**
  sleeve. *That* is the extreme-position bet, and it joins the sustained
  trend rather than fading it either.

So **neither** sleeve is a reversal/fade bet. The whole strategy is "join
the move" in both regimes — it just uses different instruments and time
horizons:

```
inside band  + velocity spike  + ADX<20  → burst:    2 DTE option, follow the spike
outside band + 2 consec closes + ADX≥30  → breakout: 30 DTE option / stock / put, join the trend
```

### The one place a "reversal" idea actually lives

The only fade-flavored language in the plan is a **secondary**
observation (§4), not the burst trigger: at oscillator *extremes*,
reversion probability is lifted (0.45 vs 0.37) when **order-flow imbalance
opposes** the move. That's a research note about volume confirmation at
extremes — it is **not** wired into the burst sleeve's entry, which keys
purely off the velocity spike and the inside-band condition.

---

## Part 3 — The probability distributions

### A. Velocity is NOT Gaussian — this is critical (plan §4b)

The `|v| > 2σ` threshold looks like a Gaussian z-score, but the empirical
velocity distribution is heavily non-normal:

| Statistic | Value | Implication |
|---|---|---|
| Skew | **+1.02** | Fat right (upside) tail |
| Excess kurtosis | **+9.7** | Far heavier tails than Gaussian |
| P(\|v\| > 3σ) | **7.1× Gaussian** | 3σ events are common, not rare |
| 99th percentile | +3.0σ vs 1st pct −2.5σ | Upside-driven asymmetry |

The plan explicitly warns: **"Don't threshold v on gaussian assumptions."**
The 2σ burst threshold is therefore *not* a 95%-confidence Gaussian cutoff
— it's an empirically tuned trigger. The upside tail is fatter than the
downside, which is why the sleeve skews toward buying calls on up-bursts.

### B. The oscillator's restoring force is weak (plan §3)

- First-order spring fit `v = −k·y` gives **k ≈ −0.0003, R² ≈ 0** — there
  is essentially **no first-order mean reversion**.
- Second-order fit shows a weak restoring force *plus* a momentum term
  (+0.06·v).
- `y` autocorrelation: **0.9997 (lag 1 bar) → 0.33 (lag 1 day)** — slow
  mean reversion, not a fast oscillator.

This is why the burst rides momentum rather than betting on a snap-back:
the "spring" is too weak to trade against directly.

### C. Breakout bound probability (plan §4)

The ±3σ_yo bound on the *detrended* oscillation is calibrated
probabilistically:

- Raw `y` is 61% local-trend variance → bounds around 0 misfire badly
  (55% of closes "outside" at 2σ).
- Detrended `yo` at c=3.0 → only **1.8%** of closes outside.
- `BREAKOUT_N = 2` consecutive closes outside is derived from a target
  **p ≤ 0.001** false-positive rate: if each close is ~1.8% outside, two
  consecutive ≈ 0.018² ≈ 0.0003, comfortably under the 0.001 target. This
  is why the breakout needs 2 confirmations, not 1.

### D. Reversal probability is order-flow dependent (plan §4)

At oscillator extremes, the probability of reverting within ≤12 bars is
**0.45 when the volume imbalance opposes** the move, vs **0.37
otherwise**. Order-flow confirmation lifts reversion odds. (Proxy: up-vol
vs down-vol tick rule, since yfinance has no bid/ask volume.)

### E. Options pricing distribution — Black-Scholes lognormal (`bs.py`)

All synthetic marks use standard BS. The underlying probability model is
**lognormal**:

```
ln S_T ~ N(ln S + (r − q − σ²/2)τ,  σ²τ)
```

- **Delta** = `N(d1)` (call) / `−N(−d1)` (put), where `N` is the standard
  normal CDF via `math.erf`.
- **Strike solve:** `solve_delta_strike` inverts the delta to find the
  strike with |Δ| ≈ 0.40 (burst) or 0.30 (breakout), rounded to $1.
- **Short-put ITM probability** (`prob_itm_short_put`): risk-neutral
  `P(S_T < K)` under lognormal dynamics — a guide, not a pricing model.

### F. VRP = 0 → synthetic marks are optimistic by construction

Synthetic premiums use **rolling realized vol with VRP=0** (no variance
risk premium) and **$0 commissions/spread**. For 2-DTE options, real
spreads are wide relative to premium, so these marks are systematically
optimistic. This is exactly why the rules mandate: **every human-facing
number must come from live Robinhood chain quotes, never the synthetic BS
numbers.**

---

## Part 4 — Decision tree (with burst velocity + probability logic)

```
                         ┌──────────────────────────────────┐
                         │  5m bar t closes (MOC management)│
                         │  features: y, v, yo, σ_yo, σ_v   │
                         └────────────────┬─────────────────┘
                                          ▼
                         ┌──────────────────────────────────┐
                         │  regime = Wilder ADX(14) daily   │
                         └────────────────┬─────────────────┘
                                          │
             ┌────────────────────────────┴───────────────────────┐
             ▼                                                      ▼
       ADX < 20  (RANGE)                                     ADX ≥ 30  (TREND)
             │                                                      │
             ▼                                                      ▼
   ┌───────────────────────────┐                      ┌───────────────────────────┐
   │  BURST SLEEVE (momentum   │                      │  BREAKOUT SLEEVES         │
   │  on a lagging anchor)     │                      │  (sustained trend join)   │
   ├───────────────────────────┤                      ├───────────────────────────┤
   │ trigger: |v| > 2·σ_v      │                      │ trigger: ≥2 consec closes │
   │   (v = y.diff(), RAW,     │                      │   outside ±3·σ_yo bound   │
   │    trend-inclusive —      │                      │   (p≈0.0003 false-pos;    │
   │    detrending kills edge) │                      │    detrended yo, 1.8% out)│
   │ AND inside band           │                      │                           │
   │   (not outside_arr)       │                      │ instruments:              │
   │ AND no burst slot         │                      │  • 30 DTE options |Δ|≈.30 │
   │ AND cooldown ≥ 12 bars    │                      │  • underlying stock       │
   │                           │                      │    (> 20d high)           │
   │ direction = sign(v):      │                      │  • puts (< 10d low)       │
   │   v>0 → CALL              │                      │                           │
   │   v<0 → PUT               │                      │ exits: TP+70%, trail−15%, │
   │                           │                      │   hard SL−50%, expiry     │
   │ instrument: 2 DTE option  │                      │ (no band-reentry exit —   │
   │   strike |Δ|≈0.40         │                      │  ≥~15d by construction)   │
   │   ($2k budget)            │                      │                           │
   │ exits: TP +70%,           │                      │                           │
   │   hard SL −50%, expiry    │                      │                           │
   └─────────────┬─────────────┘                      └─────────────┬─────────────┘
                 │                                                   │
                 └───────────────────────┬───────────────────────────┘
                                         ▼
                    ┌──────────────────────────────────────────┐
                    │  strike/premium via solve_delta_strike   │
                    │  + bs_price (lognormal BS, VRP=0)        │
                    │  ⚠ SYNTHETIC — optimistic by construction│
                    └────────────────────┬─────────────────────┘
                                         ▼
                    ┌──────────────────────────────────────────┐
                    │  pull LIVE Robinhood chain quotes (MCP)  │
                    │  (never synthetic marks to human)        │
                    └────────────────────┬─────────────────────┘
                                         ▼
                    ┌──────────────────────────────────────────┐
                    │  propose → explicit per-trade approval   │
                    │  → record_decision + RH order            │
                    └──────────────────────────────────────────┘
```

**Pre-screen gates (apply to the whole universe):** RV floor (drop names
below 33rd pct of trailing-1y RV20 — dead tape can't pay the oscillator)
AND RVOL gate (drop names below 33rd pct of RVOL20 — breakouts on dead
volume fade).

---

## Key caveats to carry forward

- Burst sleeve is **simulation-validated only** — no long live track
  record yet.
- Velocity's non-normality (skew +1.02, kurt +9.7) means the 2σ threshold
  is empirical, not a Gaussian confidence bound.
- The "mean-reversion" framing is partly aspirational — the burst is
  empirically a **momentum-continuation** bet on a lagging SMA200 anchor.
- Synthetic BS marks (VRP=0, $0 spread) are optimistic; **live RH quotes
  are mandatory** before anything reaches a human.