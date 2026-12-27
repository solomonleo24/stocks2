# Drift Mean Reversion Strategy: Research and Build Plan

Draft prepared by Claude · December 26, 2026

## Objective and scope

Buy temporary pullbacks in assets with positive long-term drift, using interpretable indicator networks that vote on each trade.

**Assumptions to confirm:** US stocks and ETFs, long only, no leverage, daily bars, decisions after the close and execution next day. Swing holds are 1 to 12 weeks. A separate investing sleeve holds 6 to 12 months.

This is a research plan, not financial advice. All parameters are starting values to test.

## Hypotheses and success criteria

1. Pullbacks in positive-drift names earn more than random entries in the same names.
2. Quality, insider and news filters reduce the large losses.
3. A learned model beats fixed rules with equal voting.

Each must hold out of sample and after costs. Set these thresholds before testing:

| Measure | Proposed bar |
| --- | --- |
| Net Sharpe ratio | At least 0.2 above the rules baseline |
| Maximum drawdown | Smaller than the benchmark’s |
| Consistency | Positive in most test years |
| Cost stress | Still profitable at double the assumed costs |

Also compare against buy and hold, on both total and risk-adjusted return.

## Data

| Data | Use | Point-in-time rule |
| --- | --- | --- |
| Adjusted OHLCV, including delisted names | Price indicators, labels | Handle splits and dividends consistently |
| Historical index membership | Universe | Members as of each date |
| Fundamentals | Quality screen | Date filed, not period end |
| SEC Form 4 | Insider purchases | Filing date |
| Analyst estimates | Revisions | Date published |
| Short interest, VIX, credit spreads, breadth | Sentiment and regime | Release date, original vintage |
| News | Explains the drop | Timestamp of publication |

Start with price, filings and free macro series. Add paid estimates and news only if the baseline justifies it. Free price sources often omit delisted stocks, which flatters dip-buying results.

## Signals and rules baseline

| Family | Inputs | Role |
| --- | --- | --- |
| Drift | 200-day slope, 12-month return skipping the last month | Eligibility |
| Quality | Profitability, cash flow, leverage | Eligibility |
| Stretch | Z-score against 20- or 50-day average, sector-relative return | Entry |
| Trigger | Close above prior day’s high | Entry timing |
| Volume | Relative volume, OBV | Vote |
| Insider and sentiment | Purchase clusters, short interest, put/call | Vote |
| Regime | Credit spreads, VIX term structure, breadth | Position size |

Trial features, added one at a time: mean reversion half-life, variance ratio, Kalman filter gap, overnight versus intraday returns, news-adjusted drop.

The baseline is drift plus a z-score below -1.5 plus the trigger. Exit at the moving average, a volatility stop or a time limit.

## Labels and prediction target

Use the rules to propose trades and the model to accept and size them (meta-labeling).

- **Profit barrier:** about 1 unit of expected holding-period volatility.
- **Stop barrier:** about 1.5 to 2 units.
- **Time barrier:** 20 to 60 trading days.
- **Outputs:** probability of each barrier and expected net return.
- **Ranking:** expected net return divided by expected downside.

If a daily bar touches both barriers, assume the stop came first. Fill gaps at the open. Compare these labels with fixed-horizon and volatility-scaled returns. The investing sleeve predicts 6- to 12-month benchmark-relative return instead.

## Features and labels (X, y)

Each row is one candidate trade: one ticker on one signal date t. X uses only information available at the close of t. y is measured from the next day’s open.

**Which rows:** the name passes drift and quality, its z-score was below -1.5 within the last 5 days, and it closes above the prior day’s high on t. Skip new signals while a trade in that ticker is open.

### X: features

| Feature | Definition at close of t (C = adjusted close) |
| --- | --- |
| mom\_12\_1 | C\[t-21\] / C\[t-252\] - 1 |
| slope\_200 | SMA200\[t\] / SMA200\[t-20\] - 1 |
| z\_20 | (C\[t\] - SMA20) / 20-day standard deviation of C |
| rel\_ret\_5 | 5-day stock return minus beta × 5-day sector return |
| vol\_pct | Percentile of 20-day volatility within the past 252 days |
| rvol | Volume\[t\] / average volume of the prior 20 days |
| gross\_prof | Trailing gross profit / total assets, latest filing |
| fcf\_yield | Trailing free cash flow / market value |
| leverage | Net debt / total assets |
| insider\_buyers\_90 | Distinct insiders buying on the open market, by filings in the past 90 days |
| short\_int | Latest published short interest / float |
| hy\_spread\_chg | 20-day change in the high-yield spread, as published |
| vix\_term | VIX / 3-month VIX |
| breadth | Share of universe above its 200-day average |

The indicator networks can also take the raw price and volume window, such as the last 252 days, scaled using only that window.

### y: labels

Let E be the open on day t+1, σ the daily return volatility known at t, and H = 40 trading days.

```latex
U = E\,(1 + 1.0\,\sigma\sqrt{H}), \qquad L = E\,(1 - 1.5\,\sigma\sqrt{H})
```

| Label | Definition | Use |
| --- | --- | --- |
| y\_barrier | +1 if U is hit first, -1 if L is hit first, 0 if neither within H days | Barrier probabilities |
| y\_ret | Exit price / E - 1, minus round-trip costs | Expected net return |
| y\_meta | 1 if y\_ret > 0, otherwise 0 | Take or skip |
| t\_exit | Date the trade closes | Purging and sample weights |

Start by predicting y\_meta and y\_ret, then add the three-class y\_barrier. Never use y\_ret or t\_exit as features.

### Example row

Illustrative numbers: E = 100, σ = 2%, so U = 112.65 and L = 81.03. If U is reached on day 18 and costs are 0.2%, then y\_barrier = +1, y\_ret = 12.45% and y\_meta = 1.

## Candidate feature library

This is the wide pool for the gradient boosting model to prune. All values are known at the close of signal day t. Numbers in braces are separate features, one per window in days. ($) marks data that usually needs a paid or specialist source.

### Drift and trend

| Feature | Definition |
| --- | --- |
| ret\_{21,63,126,252} | Total return over the window |
| mom\_12\_1, mom\_6\_1 | Momentum skipping the last month |
| sma\_dist\_{50,100,200} | Close / moving average - 1 |
| sma\_slope\_{50,200} | 20-day change in the moving average |
| ma\_cross\_50\_200 | SMA50 / SMA200 - 1 |
| trend\_r2\_{126,252} | R² of log price against time |
| trend\_slope\_{126,252} | Slope of that fit, divided by volatility |
| adx\_14 | Trend strength |
| macd\_norm, macd\_hist | MACD and histogram divided by ATR |
| high\_dist\_252, low\_dist\_252 | Distance from the 52-week high and low |
| up\_month\_frac | Share of positive months in the past 12 |

### Stretch and reversal

| Feature | Definition |
| --- | --- |
| z\_{5,10,20,50} | Price z-score against its average |
| ret\_{1,3,5,10} | Short-term return |
| rsi\_{2,5,14} | Relative strength index |
| stoch\_k\_14, williams\_r\_14 | Position in recent range |
| bb\_pctb\_20, bb\_width\_20 | Bollinger position and width |
| cci\_20 | Commodity channel index |
| keltner\_dist | Distance from average in ATR units |
| drawdown\_{20,63} | Fall from the recent closing high |
| down\_streak | Consecutive down closes |
| gap\_1 | Open / prior close - 1 |
| overnight\_ret\_5, intraday\_ret\_5 | Where the decline occurred |
| close\_loc | (Close - low) / (high - low) |
| anchored\_vwap\_dist | Distance from VWAP since last earnings |

### Mean reversion statistics

| Feature | Definition |
| --- | --- |
| ou\_halflife | Half-life of the detrended price |
| ou\_z | Gap from fitted equilibrium / its deviation |
| var\_ratio\_{5,20} | Variance ratio |
| hurst\_252 | Hurst exponent |
| autocorr\_{1,5} | Return autocorrelation over 126 days |
| kalman\_gap | Standardized gap from a filtered trend |
| past\_dip\_hit, past\_dip\_ret | Results of this ticker’s earlier signals, closed before t |

### Volatility and tail risk

| Feature | Definition |
| --- | --- |
| vol\_{10,20,60} | Realized volatility |
| vol\_ratio | vol\_10 / vol\_60 |
| vol\_pct | Volatility percentile over 252 days |
| atr\_pct | ATR / price |
| parkinson\_vol, gk\_vol | Range-based volatility |
| downside\_vol\_60 | Volatility of negative returns |
| skew\_60, kurt\_60 | Shape of returns |
| max\_loss\_252 | Worst single day |
| beta\_252, downside\_beta | Sensitivity to the market |
| idio\_vol | Volatility left after market and sector |

### Volume and liquidity

| Feature | Definition |
| --- | --- |
| rvol\_{1,5} | Volume against its 20-day average |
| volume\_z | Volume z-score |
| obv\_slope\_20 | On-balance volume trend |
| mfi\_14, cmf\_20 | Money flow |
| up\_down\_vol | Volume on up days / down days |
| dollar\_vol | Average traded value, log |
| amihud | Absolute return per dollar traded |
| spread\_est | Bid-ask spread estimate from daily prices |
| turnover | Volume / float |

### Relative and cross-sectional

| Feature | Definition |
| --- | --- |
| resid\_ret\_{1,5,20} | Return beyond market and sector |
| resid\_z | Z-score of the residual |
| sector\_ret\_{5,63} | Sector return |
| rank\_mom, rank\_rev | Universe percentile of momentum and 5-day loss |
| sector\_rank\_value, sector\_rank\_quality | Rank within sector |
| peer\_gap | Spread against the most correlated peers |
| corr\_market\_60 | Correlation with the index |

### Fundamentals, quality and value

| Feature | Definition |
| --- | --- |
| gross\_prof, roe, roic | Profitability |
| op\_margin, margin\_chg | Margin level and yearly change |
| rev\_growth, eps\_growth | Year-on-year growth |
| accruals | Earnings not backed by cash |
| fcf\_yield, earn\_yield, ev\_ebitda, book\_mkt, sales\_ev | Valuation |
| value\_vs\_history | Valuation percentile against own past |
| leverage, interest\_cover, current\_ratio | Balance sheet strength |
| asset\_growth, share\_chg | Expansion and dilution or buybacks |
| piotroski\_f, altman\_z | Composite health scores |
| log\_mktcap | Size |

### Events, insiders and sentiment

| Feature | Definition |
| --- | --- |
| days\_to\_earnings, days\_since\_earnings | Position in the reporting cycle |
| earn\_surprise, earn\_reaction | Latest surprise ($) and price response |
| eps\_revision\_30, revision\_breadth | Analyst estimate changes ($) |
| target\_chg | Change in price targets ($) |
| insider\_buyers\_{30,90} | Distinct open-market buyers |
| insider\_buy\_value | Purchases / market value |
| insider\_exec\_buy | CEO or CFO bought |
| insider\_net | Purchases less sales, scaled |
| buyback\_flag, offering\_flag, dividend\_cut | Company actions |
| short\_int, days\_to\_cover, short\_chg | Short positioning |
| iv\_rank, iv\_rv, put\_skew, put\_call | Options sentiment ($) |
| news\_count\_z, news\_sent, news\_type | News volume, tone and category ($) |
| inst\_own\_chg | Institutional holding change, by filing date |

### Market regime, macro and calendar

| Feature | Definition |
| --- | --- |
| mkt\_trend, mkt\_drawdown | Index against its 200-day average and high |
| mkt\_ret\_{5,21} | Recent index return |
| vix, vix\_chg\_5, vix\_term | Implied volatility |
| hy\_spread, hy\_spread\_chg | Credit stress |
| curve\_10y\_3m, rate\_chg\_21 | Rates |
| dollar\_chg, oil\_chg | Cross-asset moves |
| breadth\_{50,200} | Share above moving average |
| new\_high\_low | New highs less new lows |
| dispersion, avg\_corr | How differently stocks are moving |
| aaii\_spread | Investor survey sentiment |
| signal\_count | Number of candidates that day |
| month, turn\_of\_month | Calendar effects |

## Feature pruning

A pool this size overfits easily, because many signals come from the same selloffs. Prune inside each training window only.

1. Drop features with broken history, heavy gaps or uncertain publication dates.
2. Group features with rank correlation above about 0.85.
3. Train a shallow, strongly regularized model with purged walk-forward validation.
4. Measure importance by shuffling each whole group on validation data. Built-in gain scores can mislead.
5. Keep groups that help in most windows, then pick one or two members from each.
6. Retrain and compare with the small baseline set. Keep the larger set only if it wins.

Start with free price, filing and macro features. A reasonable target is 20 to 40 survivors, though the data should decide. Missing values can stay missing for boosting models, with a flag where absence has meaning.

## Model architecture

1. Build one small network per signal family, with price networks initialized to the classic formulas.
2. Learn only lookbacks, decay rates and thresholds at first.
3. Train each on the shared label and save its out-of-sample predictions.
4. Combine with equal votes, then test a regularized logistic model trained only on those saved predictions.
5. Calibrate probabilities on data not used for fitting.

Benchmark against logistic regression and gradient-boosted trees on the same features. Keep the network only if it adds something. Leave reinforcement learning until supervised results are stable, and consider it only for sizing and exits.

## Validation

- **Walk-forward:** for example, train on 8 years, test on the next year, then roll.
- **Purging:** remove training samples whose outcome windows overlap the test period.
- **Weighting:** down-weight trades that overlap or cluster in the same selloff.
- **Final holdout:** keep the last 2 to 3 years untouched until the design is frozen.
- **Trial log:** record every variant and use the deflated Sharpe ratio to allow for the number tried.
- **Stress periods:** report 2008, 2020 and 2022 separately where data allows.
- **Ablation:** remove each family and measure what is lost.

Walk-forward results used to choose the design are no longer clean evidence, which is why the holdout matters.

## Portfolio and risk

| Control | Starting value |
| --- | --- |
| Risk per trade, to the stop | 0.5% of equity |
| Maximum position | 5% |
| Maximum sector exposure | 25% |
| Maximum total risk to stops | 6% |
| Earnings | No new entry within 5 days before a report |
| Drawdown review | Halve size at 10%, pause at 15% |

Stops can gap, so actual losses may exceed these figures. When many signals fire together, rank them and respect the caps.

## Forward projection

For each live signal, show barrier probabilities, expected net return and the range of outcomes from similar past signals. Aggregate to the portfolio by resampling blocks of dates, which keeps trades that move together in the same draw. Treat the range as conditional on the past resembling the future.

## Roadmap

The durations are rough estimates for one person working part time.

| Phase | Weeks | Deliverable | Gate to continue |
| --- | --- | --- | --- |
| 1. Data | 1–4 | Point-in-time dataset | Spot checks pass |
| 2. Baseline | 5–7 | Rules backtest with costs | Beats random entries |
| 3. Features and labels | 8–11 | Family-by-family results | At least one family adds value |
| 4. Models | 12–18 | Network and benchmarks | Beats equal voting |
| 5. Holdout | 19–20 | One final test | Meets success criteria |
| 6. Paper trading | At least 6 months | Live signal log | Fills and results within expected range |
| 7. Small capital | After review | Limited live deployment | Scale only after review |

If a gate fails, simplify or stop. If the holdout fails, do not tune against it and retest.

## Monitoring and open decisions

Track slippage, probability calibration, input drift and drawdown monthly. Retrain on a fixed schedule, such as yearly, rather than after bad weeks.

Decisions still needed:

- Universe and benchmark
- Data budget and broker
- Account size and tax treatment
- Maximum drawdown you can accept
- Whether to clear the TIN patent application before any commercial use
