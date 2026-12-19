So far we made 
- fundamental extraction class - needs comparison among peers and projection from 5yr, 10yr for DCF and terminal valuation + fair market stock price
- capitol - works to get ideas and track lagging politician trades. Needs to be wired into the flow for making the report
- technicals - starting from basic features like SMA/EMA, bollinger bands, ADX, ATR, stats on window. Need to feed into some kind of model + define time out, stop loss, take gain to classify prediction trades. Need to also define clear consolidation windows mixed with longer term momentum + market news/sentiment to decide if to enter or exit position.
    Technical extensions:
    - Make heatmap of window min/max + price at highest volume locations -> cluster for S/R bands. 
    - Window min/max act as the moving support over a time period (likley 14-30 days)
    - Looking for windows (14-30 days) where price/volume distriution become bimodal -> both peaks are the S/R band
    - Normalized comparison against peers again


## Out of Scope / Future Work

- **10-K strategy extraction (NLP -> programmatic):** The current codebase has optional NLP-based strategy
  extraction from 10-K filings (using Groq LLM). This should be replaced with a fully programmatic approach
  that parses 10-K text sections (MD&A, Risk Factors, Business Overview) to extract structured insights
  (business highlights, key risks, capex outlook, segment performance, capital allocation priorities) without
  relying on LLM calls. This is currently out of scope but is a higher priority than NLP for reliability
  and cost reduction.

## Strategies:
- Volatility on stocks that have good fundamentals - buy LEAPS at statistically low volatility and sell covered calls when volatility is high. We choose stocks that we believe will reach the target price at expiry
- 