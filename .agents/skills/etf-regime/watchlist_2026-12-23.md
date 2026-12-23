# ETF-Regime Watchlist — Session of 2026-12-23 (morning check)

Prepared: night of 2026-12-22, after the regime CLI run (all three tickers)
and live-chain validation via Robinhood MCP on •••894.

**Rules in force:** real-chain numbers only (AGENTS.md + SKILL.md — never the
CLI's synthetic BS pricing); advisory only — explicit per-trade approval from
the human, chat-side AND app-side (•••894 `human_must_approve_trades=true`).

## Preconditions (blocking)

- [ ] **Fund •••894 (MCP) with $10,000** — currently $0, buying power $0.
- [ ] **Upgrade •••894 to option_level_3:**
      https://applink.robinhood.com/u/upgrade_options?account_number=436191894&source=mcp
      - Verified 2026-12-22: single-leg decomposition of the spread does NOT
        work — standalone SPY 693P sell order reviewed as a CSP →
        `OPTION_NOT_ENOUGH_BP_FOR_COLLATERAL`, $69,300 collateral required.
        Spreads need Level 3 and go in as 2-leg combo orders (both legs fill
        together at one net limit — no leg risk).
      - After approval: fresh `get_accounts` to confirm the level before trading.
- [ ] No trade without explicit per-trade human approval (AGENTS.md).

## Morning sequence

1. Re-run `.venv/bin/python -m src.strategy.etf_regime --tickers SPY,QQQ,SPYM`
   — fresh chains, re-fitted bands. NOTE: tonight's CLI ran on stale cached
   spot (SPY $727.89 vs actual close $728.70; SPYM $86.06 vs $85.73).
2. Compare `state.json` runs for regime flips (all three Normal tonight).
3. Re-quote every proposed leg; re-derive net credit; set limits at/slightly
   below the fresh mid.
4. News pull: `cli_news SPY QQQ SPYM --days 1 --market` + earnings calendar.
5. Present → human approval → `review_option_order` → `place_option_order`
   → in-app approval.

## Proposal set

### 1. SPY — primary entry

Regime: **NORMAL (z −0.81)**, close $728.70 (12/22). Bands (tonight's fit):
−1.5σ $693.16 / −2.0σ $669.15 — will re-fit tomorrow.

Structure: **put credit spread, exp 2027-01-29 (38 DTE), 1 contract to start**
(max 2 = 44% of account in max-loss reserve — aggressive, don't start there).

| Leg | Action | Mark (12/22 close) | Bid/Ask | IV | Δ | POP | OI | Vol |
|-----|--------|--------------------|---------|----|----|-----|----|-----|
| 693P (−1.5σ) | sell to open | $4.55 | 4.51 / 4.58 | 19.3% | −0.18 | 83.1% | 264 | 62 |
| 669P (−2.0σ) | buy to open | $2.56 | 2.54 / 2.58 | 22.4% | −0.10 | 89.7% | 355 | — |

- Net credit: ~$1.93 (realistic cross) – $1.99 (mid) → **combo limit ~$1.90–1.95**
- Max loss: ~$2,205/contract = **22% of $10k** ✓ fits · break-even $691.05
  (5.1% cushion vs spot)
- OTM check: 693 < spot ✓ (re-verify at open)
- Monitor: 50% TP (~$0.97 credit), roll at 21 DTE (~2027-01-08). Never assigns.

### 2. SPYM — secondary entry (kept in the proposal set by human, 2026-12-22)

Regime: **NORMAL (z −0.72)**, close $85.73 (12/22). Bands (tonight's fit):
−1.5σ $81.43 / −2.0σ $78.59.

Structure: **put credit spread, exp 2027-01-29 (38 DTE), 1 contract ONLY**
(thin book — never scale).

| Leg | Action | Mark (12/22 close) | Bid/Ask | IV | Δ | POP | OI | Vol |
|-----|--------|--------------------|---------|----|----|-----|----|-----|
| 81.5P (−1.5σ) | sell to open | $0.53 | 0.25 / 0.80 | 19.2% | −0.18 | 83.2% | 16 | 4 |
| 79P (−2.0σ) | buy to open | $0.38 | 0.05 / 0.70 | 23.2% | −0.12 | 88.1% | 14 | 2 |

- Net credit: **$0.15 at mid only** — crossing both legs pays −$0.45.
  Limit at mid ($0.15; options tick $0.05 below $3.00). Expect partial fills.
- Max loss: $2.35/contract = 2.4% of $10k · spread break-even $81.35 (mid)
- Skew: long-leg IV 23.2% runs 4 pts above short leg 19.2% — the protection
  leg eats a disproportionate share of the credit.
- Re-quote at the open: this book moves 50%+ between sessions.

### 3. QQQ — tracked, no entry proposal

Regime: **NORMAL (z −0.93)**, spot $669.19 (cached 12/22). Bands:
−1.5σ $632.72 / −2.0σ $602.62. RV20 30.4%. No entry discussed with the
human; if one is requested, validate the chain first (same level-3 path).

## News backdrop (night of 12/22)

- **Chip export curbs rattle sentiment** (Reuters, 12/23) — S&P/Nasdaq
  stumbled; futures recovering ahead of PCE data.
- **Consumer confidence dropped sharply in December.**
- Geopolitical noise (Iran/Lebanon/Russia) — no direct equity impact flagged.
- Earnings calendar (7d, high-cap): **empty** — holiday week (quiet, not broken).

## Notes

- All quotes above are 12/22 closing-book (updated ~21:00 UTC). They are the
  plan, not the fill — re-verify every number against the live chain at the
  open before any order is reviewed.
- `state.json` holds the machine record (regime/chains per run); this file is
  the manual session note. Future sessions: write a new
  `watchlist_YYYY-MM-DD.md` rather than editing this one.