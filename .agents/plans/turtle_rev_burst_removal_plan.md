# turtle_rev burst-sleeve removal plan

**Date:** 2026-06-26 · **Status:** implemented (all source, tests, state migration v1→v2, and skill docs updated; full suite green)

## Problem statement

The burst sleeve (range-tape mean-reversion, ~2 DTE credit spreads, ADX < 20
gate) does not make money — realistic-pricing runs flip it negative and the
permutation verdict never cleared p<0.05 (skill "Known gaps"). Remove the
burst sleeve from the `turtle_rev` engine end-to-end; keep the breakout
sleeves (option / underlying / put), the ADX regime classification
(RANGE/TREND + flip events), and the realism knobs.

## Decisions (approved)

1. **Keep** ADX + RANGE/TREND regime class + `regime_flip` events (breakout
   sleeve still gates on ADX >= 30; classification stays as context).
2. **Collapse** the split band: `BOUND_BREAKOUT_MULT` existed only to
   protect the burst band → single `BOUND_MULT` everywhere.
3. **Kill** the `next_trading_day` discovery chain end-to-end (it existed
   only for the burst sleeve's D6 "first expiry strictly after next trading
   day" rule). Cooldown machinery goes with it (burst-only).

## Unit operations

| File | Change |
|---|---|
| `features.py` | Drop `burst` column, `BURST_MULT`, `burst_mult` param, `ADX_RANGE_MAX` const. Keep `sig_v` (informational `v_sigma`). |
| `models.py` | `TurtleConfig`: drop `burst_budget`, `burst_cooldown`, `range_dte`, `range_delta`. Keep `adx_range_max` (regime class). Bump `SCHEMA_VERSION` 1 → 2. |
| `store.py` | Drop `burst` slot + `DEFAULT_COOLDOWNS` + `cooldowns` field. v1 → v2 migration (strip burst slot/cooldowns/config keys; no open burst positions exist — verified). |
| `daily.py` | Drop burst candidate block, cooldown gate + `cooldowns` param, `cooldown_set` event, `range_2dte` expiry rule, `next_trading_day*` chain, `SLEEVE_BUDGETS` (dead), burst fields in oscillator snapshot + run_entry. |
| `backtest.py` | Drop burst sleeve entry/exit, `OPT_TP_BURST`/`RANGE_*`/`BURST_*`/`ADX_RANGE_MAX`/`BOUND_BREAKOUT_MULT`/`BURST_TRIGGER`/`detrend_velocity` kwargs, `consec_inside`, split-band mirror. Single band. |
| `__main__.py` | Drop `--range-dte/--range-delta/--burst-tp/--burst-trigger/--adx-max/--burst-budget/--bound-breakout-mult/--detrend-velocity`; JSON summary drops burst keys. |
| `turtle_server.py` | `SLOT_BY_MODE` drops burst; `run()` drops `next_trading_day` + cooldown plumbing; state view drops cooldowns. |
| `watchdog.py` | `_apply_run` + `tick_ticker` drop cooldown plumbing. |
| `osc_permutation.py` | Drop `--burst-trigger` + `--bound-breakout-mult`. |
| tests | Rework burst tests → breakout equivalents; expiry-resolution tests keep nearest-ge-target only; add v1→v2 migration test; schema guard test expects v2. |
| `SKILL.md` | Remove burst sleeve rows/thesis/rule/known-gaps; update frontmatter description. |

## Flow

```
features (s,rest,y,v,yo,σ,bound,breakout,chan)
   │  ✂ burst col
   ▼
daily.evaluate_ticker ──► SignalCandidate (breakout | underlying | put)
   │  ✂ burst block, cooldowns, range_2dte rule, next_trading_day
   ▼
store (schema v2: slots w/o burst, no cooldowns) ◄── v1→v2 migration
   ▲
watchdog / MCP turtle_server (same RunOutput shape)

backtest.run_osc_backtest ──► trades_df (modes: breakout, underlying_breakout,
   │  ✂ burst sleeve, split band, BURST_TRIGGER, detrend_velocity     put_breakout)
   ▼
__main__ CLI / osc_permutation (knobs: BOUND_MULT single band)
```
