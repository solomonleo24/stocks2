# Strategy / Sensor Proposals — Pre-Coding Review

**Date:** 2026-12-20
**Status:** PROPOSAL — no code yet. Awaiting design-owner approval.
**Contract:** each becomes a `SensorProtocol` impl in `src/signals/`, registered
via `@register("<id>")`, emitting `SetupSnapshot`s; validated through the
walk-forward backtest engine + permutation tests before joining
`DEFAULT_SENSORS`.

Existing sensor: `log_regression_bands` (trend-gated σ-dislocation mean
reversion, long-only). Universe: large/mega-cap quality names screened by
`drawdown_3m`.

---

## Long-horizon (days → months)

### L1. Turtle Breakout, long-only ⭐ (design owner requested)

| | |
|---|---|
| **Strategy** | Classic Turtle (Richard Dennis) system rules 1+2, short leg removed. Entry: close breaks above the 20-day Donchian high (or 55-day for the "System 2" slower variant). Exit: close breaks below the 10-day Donchian low, or 2×ATR trailing stop. Sizing: 1 unit = 1% equity per ATR (vol-normalized), max N units. |
| **What it exploits** | Time-series momentum: new information is absorbed slowly (under-reaction); anchoring on prior prices caps breakouts until the anchor breaks; herding accelerates established trends. |
| **Expected edge** | Strongest-documented trend premium in existence (Turtle CTOs averaged ~80%/yr, though era-dependent). Literature (Moskowitz-Ooi-Pedersen TSMOM, 1985+): Sharpe ~0.5–0.8 for trend across asset classes; equities single-name trends fatter-tailed. Expect low win rate (35–45%), fat right tail — profit comes from a few 30%+ runners. |
| **Regimes it works in** | Strong sustained bull trends; high dispersion; post-consolidation breakouts; exactly our current semi-screen environment *if* the sector re-trends. |
| **When it doesn't work** | Choppy/range-bound markets → whipsaw (death by a thousand stop-outs). V-shaped reversals (buys the top of the spike). Also fails when it's already late — breakout entries pay full price. |
| **How it works** | Donchian channel = N-day high/low. No forecast needed; it's a regime detector that pays to be long winners and cuts losers at 2×ATR. Long-only variant: skip all short entries/exits; flat = no position. Fallback exit (10-day low) keeps winners open longer than the 2N stop in trending tape; take the tighter of the two. |

### L2. 52-Week High Proximity (George & Hwang)

| | |
|---|---|
| **Strategy** | Rank by `close / 52w_high`. BUY when ratio crosses above ~0.95 (near highs) with volume confirmation. EXIT when ratio falls below ~0.80 or trend breaks. |
| **What it exploits** | Anchoring & mental accounting (Behrman et al.): investors treat the 52w high as a reference point; above it, "price discovery" mode with no anchoring resistance. Stocks near highs genuinely keep outperforming — one of the most robust equity anomalies. |
| **Expected edge** | G&H (2005, JF): momentum effect concentrated almost entirely in near-high stocks; ~3–5%/yr alpha vs. standard momentum in large caps. Simpler and less crash-prone than 12-1 momentum. |
| **Regimes it works in** | Broadening bull markets; sector rotation with leadership; works alongside L1 (they corroborate). |
| **When it doesn't work** | Bear markets / high-breadth-drawdown regimes (everything near highs is about to fall); momentum crashes after capitulation (V-reversals from oversold — note our `drawdown_3m` screener feeds it *after* dips, which may actually be an edge combo). |
| **How it works** | Pure price ratio, trivially computable from `technical_data`. The interesting wrinkle for us: our screener finds stocks 25–50% off highs; the signal fires when they *reclaim* the high path. Complements regression bands (buys dislocations) by buying recoveries. |

### L3. Post-Earnings-Announcement Drift (PEAD)

| | |
|---|---|
| **Strategy** | Compute standardized earnings surprise (SUE) from finnhub earnings vs. our own consensus proxy (analyst estimates or TTM-vs-seasonal model). BUY when SUE > +1.5σ and price hasn't fully reacted (e.g., <5% pop on the day). HOLD 4–8 weeks; exit on drift exhaustion or stop. |
| **What it exploits** | Under-reaction to earnings news: institutions revise slowly, index/retail flows lag; plus analyst under-forecast conservatism. One of the strongest and most persistent anomalies (decades of literature). |
| **Expected edge** | Classic PEAD: ~5–8% abnormal return drift over 60 days post-positive-surprise in large caps; weaker now than the 1970s but alive. Compplements our fundamentals stack (we already extract 10-K data and run DCFs). |
| **Regimes it works in** | All regimes; strongest when dispersion is high and in earnings-heavy weeks. Works in chop because the edge is event-driven, not beta. |
| **When it doesn't work** | When the "surprise" is already priced (guidance-driven pops); high-frequency arb has compressed the drift; fails badly on negative surprises we're long through (need the exit rule). |
| **How it works** | Data: finnhub `earnings_calendar` + `company_earnings` (actual vs. estimate) — already in our stack via cli_metrics. SUE = (actual − estimate) / σ(surprise history). We keep a local earnings surprise history in SQLite. Sensor emits BUY while drift window is open and SUE holds. |

### L4. Volatility Compression → Expansion (Squeeze Breakout)

| | |
|---|---|
| **Strategy** | Detect multi-month low realized-vol regime (e.g., 20d vol in bottom decile of its 1y range, or Bollinger band-width at N-month low) while price sits above the 200d MA. BUY the resolution: first close outside the compression range on ≥1.5× average volume. Exit: trend break or 2×ATR trail (reuse Turtle exit). |
| **What it exploits** | Volatility clustering + the fact that quiet periods precede information events (earnings, index events, positioning resets). When compressed vol expands *with* the trend, moves tend to continue, not reverse. |
| **Expected edge** | Moderate but complementary: vol-clustering is the most statistically reliable second-moment fact in markets. Edge is conditional-selection — we're not predicting direction, we're selecting *when* to be paid for trend. |
| **Regimes it works in** | Long consolidations within bull markets; pre-earnings coils; exactly the "bimodal window" pattern from the notes (S/R clustering). |
| **When it doesn't work** | False breakouts from squeezes (resolution fails ~40–50% of the time — hence volume confirmation and the Turtle exit); downtrends where compression resolves downward (guarded by the 200d MA filter). |
| **How it works** | BandWidth = (upperBB − lowerBB)/close, ranked vs. trailing year. Range = min(low,20)/max(high,20) during compression. Pure OHLCV. This is the "coiled spring" the notes.md heatmap idea was reaching for — the S/R band detection is a natural extension. |

### L5. Insider & Politician Confluence Buying

| | |
|---|---|
| **Strategy** | BUY when (a) insiders net-bought the stock >$1M in the last 60–90 days (Form 4s, no sales by C-suite), AND/OR (b) tracked politicians net-bought (we already have `src/capitol/`), AND price is not in free-fall (trend gate). Exit on trend break or 12-month horizon. |
| **What it exploits** | Information asymmetry: insiders/politicians trade their own/known names with better information than the market; disclosure is *lagged* (Form 4 = 2 business days; politician trades = weeks–months lag via STOCK Act filings). Cluster buying by multiple insiders is the strongest variant. |
| **Expected edge** | Insider-buying studies: ~5–10% abnormal returns over 12 months post-cluster-buys; politician-trade following has shown similar in backtests (and we built the tracker because Sully wants it wired in). Small absolute edge, but *orthogonal* to price-based sensors — high value in a multi-sensor ensemble. |
| **Regimes it works in** | All regimes (fundamental/event signal). Especially valuable when technicals are silent — gives the ensemble something that isn't price. |
| **When it doesn't work** | Distress situations where insiders buy small option grants (filter: dollar size + open-market purchases only); 10b5-1 pre-scheduled plans (no information content); broad bear markets drag all names down. |
| **How it works** | Data: capitol DB exists; Form 4 ingestion = new EDGAR pipeline (the one genuinely new data dependency in this proposal — medium effort). Sensor emits BUY/HOLD only; SELL delegated to other sensors' trend gates. |

---

## Short-horizon (1 → 10 days)

### S1. RSI(2) Pullback in Uptrend (Connors-style) ⭐ (top short-term pick)

| | |
|---|---|
| **Strategy** | Regime filter: close > 200d MA and > 50d MA. Trigger: RSI(2) < 10 (extreme 2-day oversold). BUY next open. Exit: close > RSI(2) midpoint (~60–65) or 5-day time stop or close < 20d low. |
| **What it exploits** | Liquidity-driven panic selling by forced sellers (margin, risk-parity de-grossing, index rebalancing) in otherwise healthy uptrends — prices dislocate below fair value for 1–3 days, then snap back. Short-horizon mean reversion is the strongest anomaly in liquid large caps. |
| **Expected edge** | Connors/RSI-2 literature + practitioner results: ~55–60% win rate, +0.3–0.6% per trade avg in SPY/Qs; in single large caps with the MA filter, expect similar per-trade with fat left tail if stops are skipped — we won't skip stops. |
| **Regimes it works in** | Uptrending/choppy-but-higher-low markets; vol spikes inside trends (exactly the current semi drawdown environment IF the 200d MA holds). |
| **When it doesn't work** | Established downtrends (oversold gets more oversold — the 200d filter is the whole defense); gap-and-drift declines; earnings-week entries (event risk, not flow). |
| **How it works** | RSI(2) on daily closes; pure OHLCV, trivial to implement and backtest. This is the *fast cousin* of our regression bands: same "buy dislocations in quality names" thesis at a 2-day horizon instead of 2.5σ-over-5-years. The two will disagree often — that's what makes the ensemble work. |

### S2. Capitulation Volume Spike (Vol-Triggered Bottom Fish)

| | |
|---|---|
| **Strategy** | Trigger: volume ≥ 3× 50d average AND daily range ≥ 2.5× ATR AND close in bottom quartile of the day's range→ next day: buy only if price reclaims the spike day's midpoint (confirmation). Long-term trend gate: close > 200d MA. Exit: bounce to 20d MA or +2×ATR, time stop 10 days. |
| **What it exploits** | Climactic exhaustion: forced liquidation + maximum pessimism marks short-term bottoms; the first day after a true capitulation high often starts a 5–15% relief bounce. We are systematically *paid* to be the buyer of last resort in quality names. |
| **Expected edge** | Well-replicated capitulation-bottom behavior in liquid equities; expect ~50–55% win rate but asymmetric payoff (bounce >> stop). Complements S1: S1 catches mild oversold, S2 catches blowoffs. |
| **Regimes it works in** | Vol regimes with forced flows: March-2020-style flushes, semi-sector deleveraging (current environment), quad-witching/index events. |
| **When it doesn't work** | Grinding downtrends with no capitulation event (no trigger — fine, it stays flat); genuine fundamental distress (the decline-cause node + DISTRESS gate already blocks these — good architecture fit). |
| **How it works** | Pure OHLCV thresholds vs. rolling stats. The confirmation rule (reclaim spike-day midpoint) is what separates it from catching falling knives. Our `drawdown_3m` screener + this sensor = "screened quality names at flush lows" — a direct pipeline. |

### S3. News-Sentiment Drift (finnhub + LLM scoring)

| | |
|---|---|
| **Strategy** | Score each day's finnhub headlines per ticker (LLM or BART classifier → sentiment ∈ [−1,+1]). BUY on persistent positive drift (e.g., 3-day avg sentiment > +0.4 with rising volume) *or* sentiment reversal after ≥5 negative days (capitulation-of-narrative). Exit: sentiment normalizes, or 5-day time stop. |
| **What it exploits** | News under-reaction + attention dynamics: retail chases headlines with a 1–3 day lag; sentiment extremes mean-revert. We already ingest and cache finnhub news for every candidate. |
| **Expected edge** | Weakest *a priori* of the proposals — event/sentiment edges in large caps are heavily arbbed. Expected: modest per-trade edge, main value is diversification (non-price signal) and the negative-sentiment-reversal variant (contrarian, less crowded). Treat as research bet, validate hard. |
| **Regimes it works in** | High-attention names/periods (earnings season, M&A waves, policy shocks). |
| **When it doesn't work** | Low-attention periods; when sentiment mirrors price (circular); headline spam from newswires (dedupe needed). |
| **How it works** | `news_articles` cache + daily scoring job. Sensor fits on the sentiment time series, not prices (needs a small extension to `TechnicalRaw` — or a sentiment-side sensor interface). |

### S4. Gap-and-Go Continuation (Overnight Breakout)

| | |
| **Strategy** | Trigger: gap up ≥ 3% on ≥ 2× average volume, above 50d MA, no earnings that day. BUY at/after first-hour strength (daily approximation: close > open on gap day). Exit: next-day open or gap-fill (gap fully retraced) — 1–3 day hold max. |
| **What it exploits** | Overnight repricing on real news + intraday momentum continuation; gap-ups on volume mark institutional accumulation. Short-horizon continuation is the mirror of S1/S2 reversion — both exist because different flows dominate at different horizons. |
| **Expected edge** | Daily gap-continuation studies show positive expectancy for volume-confirmed gaps in trending names; small per-trade (~0.5–1.5%), high turnover. Intraday approximation from daily bars is lossy — this is the most "approximate" proposal here; flag for validation. |
| **Regimes it works in** | Bull/vol-expansion regimes with catalyst flow (earnings season, sector rotation). |
| **When it doesn't work** | Chop: gap-fade regime (gaps fill ~60% of the time in ranges — the volume + trend filters are the defense); also fails right at trend tops (blowoff gaps). |
| **How it works** | OHLC gaps from `technical_data`; needs gap-fill tracking (intraday low vs. prior close) — daily bars give us an approximation via low prices. |

### S5. Sector Lead-Lag (Pair Propagation)

| | |
|---|---|
| **Strategy** | Maintain a lead/lag map within sectors (e.g., SOX/SMH → NVDA, AVGO, AMAT; or the mega-cap leader → laggards). When the leader moves ≥ +3% on volume, BUY the lagging sector-mates that haven't moved yet (same day close or next open). Exit: convergence or 3-day stop. |
| **What it exploits** | Slow information propagation across related names: index/sector ETF rebalancing, passive flows, and slower participants taking hours-to-days to price in sector-wide news. Creative, and directly relevant — our current screen is 100% semis. |
| **Expected edge** | Lead-lag effects are documented (supplier-customer, index-inclusion, ETF-creation flows). Edge decays as it's published — this is a "mine it from our own data first" strategy: measure the actual lead/lag on 19y of `technical_data` before trusting any lag. |
| **Regimes it works in** | Sector-wide news days; ETF-flow-heavy regimes; works in chop when the leader is genuinely informed. |
| **When it doesn't work** | Idiosyncratic moves (leader moves on company news, not sector news — filter by requiring breadth: ≥2 sector members also moving); stale relationships. |
| **How it works** | Cross-sectional sensor: needs sector membership (finnhub/Nasdaq universe data we already pull in screening) + correlation/lead-lag estimation per pair from history. The most complex sensor proposed (cross-ticker state), so it goes last. |

---

## My recommendation (as the driver)

**Build order:**

1. **L1 Turtle (long-only)** — requested, cleanly specified, regime-detects
   instead of forecasting; complements the reversion thesis of
   regression bands. Exit rules (10d Donchian / 2×ATR) reuse the vol-sizing
   we already have.
2. **S1 RSI(2) pullback** — cheapest to implement, strongest-documented
   short-horizon edge, direct synergy with the drawdown screener.
3. **S2 Capitulation spike** — natural pairing with S1; both feed the
   existing DISTRESS gate.
4. **L2 52-week-high** — trivial add once 1–3 exist; corroborates Turtle.
5. Later: L4 squeeze, L3 PEAD (needs earnings-surprise history), S3/S5
   (research bets), L5 (needs Form 4 pipeline).

**Ensemble note:** L1/L2 are trend-following; the existing bands sensor +
S1/S2 are mean-reverting. They lose in *opposite* regimes, which is exactly
what makes a multi-sensor desk better than any single sensor — the
verdict node gets genuinely conflicting evidence to weigh.

**Validation bar (per `strategy-creator` skill):** every sensor ships with
unit tests, a walk-forward backtest, and an annual permutation test before
joining `DEFAULT_SENSORS`. Expected-edge numbers above are literature
priors, **not** validated on our universe — the permutation test is the
arbiter.