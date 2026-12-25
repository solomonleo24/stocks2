# Graph Report - stocks  (2026-12-24)

## Corpus Check
- 322 files · ~286,476 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 6 file(s) not represented in the graph (top: .ipynb 4, (none) 2)

## Summary
- 4915 nodes · 11868 edges · 188 communities (102 shown, 86 thin omitted)
- Extraction: 90% EXTRACTED · 10% INFERRED · 0% AMBIGUOUS · INFERRED: 1166 edges (avg confidence: 0.9)
- Token cost: 212,193 input · 10,367 output

## Community Hubs (Navigation)
- Backtest Engine Core
- Outcome Scoring & Journal
- Permutation Test Steps
- Strategy Base Framework
- Technical Indicator Calculations
- Permutation Null Library
- Verdict Pipeline Nodes
- Paper Trading Portfolio
- Fundamental Metric Calculations
- 10-K Fundamentals Cache
- Options-Aware Backtester
- Oscillator Breakout Backtest
- Drift Sleeve Gates
- Turtle Advisory Indicators
- Regression Bands Strategy
- Fundamentals Backfill CLI
- Ingest CLI
- OOS Validation Steps
- Turtle Daily State Machine
- Train-Era Backtest Step
- Drift Day Context
- Fundamentals Storage CLI
- Turtle Daily Tests
- Regression Band Levels
- Screener Registry
- Technical Data Extraction
- Drawdown Screen CLI
- News & Congress Nodes
- Regime Classification Engine
- Complete Backtest Runner
- OpenInsider CLI
- Proposal Factory
- Capitol Trades CLI
- Fundamentals Row Storage
- Sleeve Proposal Builder
- IBS & Realized Vol
- Backtest Notebook Completion
- ETF RV Metrics
- High-52 Proximity Strategy
- Ticker Enrichment
- Screening Pipeline Models
- Turtle Daily Evaluation
- Technical Data Fetch
- ETF Regime Strategy
- Turtle MCP Server
- Breakout Volume Screener
- Peer Valuation Analysis
- Technical Snapshot Builder
- Triage Metrics
- Universe Fetch Payload
- Drift Engine Tree
- Insider Cluster Stats
- Backtest Matrix
- RVOL Gate
- MCP Client
- Turtle Watchlist
- Turtle Fundamental Results
- Web Search Models
- Finnhub News Module
- Valuation CLI
- Watchdog Daemon Config
- Cash Runway Stress
- Finnhub News Storage
- Capitol Trades Storage
- HTML Fetcher
- Expected Value Scenarios
- Turtle Watchdog Driver
- Trade Filters
- Politician Trade Models
- Screening Package
- RV20 Regime Compare
- IV Proxy Metrics
- Verdict LLM Node
- Cycle Classification
- Historical Drawdown Candidates
- Trading Hours Utils
- Trading Day Utils
- Config & DB Settings
- Insider Purchase Aggregation
- Sleeve Ledger Rules
- Bar Queue Merge
- FlagFile Daemon Bridge
- Trade Pagination Models
- Bar Timestamp Helpers
- Finnhub News CLI
- Drawdown Options Config
- Osc Breakout Features
- Technical Signal Node
- News Backfill CLI
- Position Deserialization
- NVDA Play EV Staging
- Finnhub Storage Tests
- Extraction Tests
- Trend Signal Derivation
- 10-K Strategy Extraction
- Crash Reversal Strategy
- 10-K Text Collection
- LLM Call Helper
- NLP Prompt Templates
- Ensemble Strategy
- Daemon Bookkeeping
- HTTP Test Doubles
- Technical Test Fixtures
- Verdict Result Model
- Value-Invest Checklist Docs
- Verdict Workflow Package
- Finnhub Metrics CLI
- Rate Provider Protocol
- Donchian Trend Gate Strategy
- Balance Sheet Stress
- Drawdown Metrics
- Rearm Ladder Strategy
- Prompt Template Tests
- D5 Validation Tests
- D10 Lifecycle Tests
- Markdown Fence Stripping
- OHLCV Fetch Helper
- Fundamentals Test Fixtures
- ChatOpenAI Client Factory
- Signal Dataclass
- Line-Cross Test Spy
- SELL Trigger Fixtures
- Fake Backtest Result
- Screener Protocol
- TechnicalRaw Test Helper
- Bands v5 Review Notes
- Finnhub Article Model
- Cache-Fetch Tests
- Year Cache Tests
- FCF Sanity Guards
- Lookback Test Strategy
- Strategy Plan Docs
- Pre-Market Workflow Docs
- SPYM Strategy Notes
- EDGAR Financial Extraction
- Thread Rate Limiter
- Journal Grading Tests
- Solvency Tests
- 10-K LLM Flow Tests
- Lookback Default Strategy
- Fence Strip Tests
- Universe Cache Fixture
- Bear Accumulation Docs
- Decision Tree Docs
- Turtle MCP Config
- Extraction Validation
- Pre-Gate Screener Plan
- Turtle MCP/Watcher Plans
- ETF Regime Skills
- NXT Scorecard
- RDDT Scorecard
- Server Start Script
- TWLO Scorecard
- SPYM Bear Plan
- Strategy Validation Plan
- Turtle Oscillator Plan
- Turtle Skill Plan
- Sketch Skill Plan
- ALKT Scorecard
- CBRS Scorecard
- CHWY Scorecard
- DG Scorecard
- DKS Scorecard
- NVR Scorecard
- Multi-Ticker Workflow Docs
- Stocks Root

## God Nodes (most connected - your core abstractions)
1. `FinancialRaw` - 117 edges
2. `TechnicalRaw` - 117 edges
3. `Action` - 102 edges
4. `run_backtest()` - 70 edges
5. `Fundamental` - 64 edges
6. `BaseStrategy` - 63 edges
7. `Technical` - 60 edges
8. `DriftEngine` - 55 edges
9. `UniverseEntry` - 54 edges
10. `LogRegressionBandsStrategy` - 51 edges

## Surprising Connections (you probably didn't know these)
- `TestVerdictNode` --uses--> `TechnicalResult`  [INFERRED]
  tests/test_verdict/test_nodes.py → src/agents/verdict/state.py
- `TestVerdictNode` --uses--> `FundamentalResult`  [INFERRED]
  tests/test_verdict/test_nodes.py → src/agents/verdict/state.py
- `TestVerdictNode` --uses--> `NewsResult`  [INFERRED]
  tests/test_verdict/test_nodes.py → src/agents/verdict/state.py
- `TestVerdictNode` --uses--> `VerdictResult`  [INFERRED]
  tests/test_verdict/test_nodes.py → src/agents/verdict/state.py
- `test_log_regression_bands_integration()` --uses--> `BacktestResult`  [INFERRED]
  tests/test_backtest/test_engine.py → src/backtest/report.py

## Import Cycles
- 2-file cycle: `src/fundamentals/__init__.py -> src/fundamentals/extraction.py -> src/fundamentals/__init__.py`
- 2-file cycle: `src/fundamentals/calculations.py -> src/fundamentals/dataclass.py -> src/fundamentals/calculations.py`
- 3-file cycle: `src/agents/verdict/__init__.py -> src/agents/verdict/workflow.py -> src/agents/verdict/nodes.py -> src/agents/verdict/__init__.py`

## Hyperedges (group relationships)
- **Regime Analysis Framework** — src_strategy_etf_regime, bear_accumulation_sleeve, ibs_ladder, options_trigger_table, decision_tree [INFERRED 0.90]
- **Regression Strategy Evolution** — agents_plans_regression_bands_signals_plan_regression_bands, agents_plans_strategy_v2_log_bands_plan_strategy_v2, agents_plans_strategy_v3_exits_sizing_plan_strategy_v3, agents_plans_strategy_validation_plan_strategy_validation [INFERRED 1.00]
- **Turtle-Revol System Components** — agents_plans_turtle_rev_oscillator_plan_turtle_rev_oscillator, agents_plans_turtle_rev_mcp_plan_turtle_rev_mcp, agents_plans_turtle_watch_plan_turtle_watch [INFERRED 1.00]
- **Agentic Trading Workflow** — agents_plans_screener_plan_screener, agents_plans_trade_desk_agent_plan_trade_desk, agents_plans_portfolio_agent_backtest_plan_backtest_agent [INFERRED 0.90]
- **Trading Strategy Framework** — agents_skills_osc_breakout_skill, agents_skills_strategy_creator_skill, agents_skills_value_invest_skill [INFERRED 0.85]
- **Value-Invest Analysis Flow** — agents_skills_value_invest_skill, agents_skills_value_invest_checklist, src_agents_verdict [INFERRED 0.95]
- **Value-Invest Reports (2026-12-22)** — nxt_report, rddt_report, twlo_report [INFERRED 1.00]
- **Strategy Development and Validation Flow** — docs_strategy_proposals, docs_strategy_sandbox_findings, docs_spym_strategy_tree [INFERRED 0.90]

## Communities (188 total, 86 thin omitted)

### Community 0 - "Backtest Engine Core"
Cohesion: 0.03
Nodes (53): run_backtest(), close_leg(), entry_fraction(), evaluate(), ladder_levels(), line_level(), realized_vol(), BuyOnceHold (+45 more)

### Community 1 - "Outcome Scoring & Journal"
Cohesion: 0.03
Nodes (30): _benchmark(), _close_series(), grade_journal(), series_for(), _journal_rows(), main(), parse_args(), _realized_return() (+22 more)

### Community 2 - "Permutation Test Steps"
Cohesion: 0.04
Nodes (36): main(), main(), AnnualPermutationResult, build_permutation_frame(), observed_frame(), observed_window_frame(), pool_returns(), pool_returns_before() (+28 more)

### Community 3 - "Strategy Base Framework"
Cohesion: 0.03
Nodes (20): Strategy-Creator Skill, Action, BaseStrategy, SensorProtocol, SetupSnapshot, PullbackInStrengthStrategy, _bands_v5(), get() (+12 more)

### Community 4 - "Technical Indicator Calculations"
Cohesion: 0.04
Nodes (25): calc_adx(), calc_atr(), calc_bollinger_bands(), _calc_camarilla_pivots(), calc_ema(), _calc_fibonacci_pivots(), calc_pivot_points(), calc_sma() (+17 more)

### Community 5 - "Permutation Null Library"
Cohesion: 0.03
Nodes (26): aggregate_null(), block_bootstrap_paths(), daily_vol(), log_returns(), _null_path_worker(), NullPathResult, permutation_pvalue(), prices_from_returns() (+18 more)

### Community 6 - "Verdict Pipeline Nodes"
Cohesion: 0.03
Nodes (36): fundamental_node(), _process(), _get_current_price(), _get_fcf_history(), _get_fundamental_data(), _map_tickers(), calculate_all(), calculate_dcf() (+28 more)

### Community 7 - "Paper Trading Portfolio"
Cohesion: 0.06
Nodes (15): DayBar, _default_sqlite_path(), Fill, Order, PaperPortfolio, Position, _bar(), portfolio() (+7 more)

### Community 8 - "Fundamental Metric Calculations"
Cohesion: 0.05
Nodes (31): calc_asset_turnover(), calc_capex_pct_revenue(), calc_cash_conversion_cycle(), calc_current_ratio(), calc_debt_to_assets(), calc_debt_to_equity(), calc_dilution_rate(), calc_dio() (+23 more)

### Community 9 - "10-K Fundamentals Cache"
Cohesion: 0.05
Nodes (22): get_cached_or_fresh(), get_cached_or_fresh_year(), Fundamental, FundamentalExtractor, _extract_fundamental(), sample_fundamental(), test_cmd_query(), sample_fundamental() (+14 more)

### Community 10 - "Options-Aware Backtester"
Cohesion: 0.04
Nodes (17): _build_options_result(), _OptionsBacktester, OptionsBacktestResult, run_options_backtest(), RegimeConfig, state_ticker(), Regime, RegimeState (+9 more)

### Community 11 - "Oscillator Breakout Backtest"
Cohesion: 0.04
Nodes (39): _proxy_adx(), run_osc_backtest(), opt_mark(), _make_close(), _make_ohlcv(), test_bars_per_day_is_5m_bars_not_minutes(), test_bound_mult_knob_monotonic(), test_channel_levels_present() (+31 more)

### Community 12 - "Drift Sleeve Gates"
Cohesion: 0.04
Nodes (29): Sleeve, AccumRecoveryGate, AccumTrailGate, AssignedZGate, BearAccumGate, BearCallGate, BearGate, BearStillGate (+21 more)

### Community 13 - "Turtle Advisory Indicators"
Cohesion: 0.05
Nodes (42): adx_series(), donchian_channels(), log_slope(), log_slope_series(), wilder_atr(), _wilder_smooth(), BreakoutRecord, classify_regime() (+34 more)

### Community 14 - "Regression Bands Strategy"
Cohesion: 0.06
Nodes (23): LogRegressionBandsStrategy, _downtrend_close(), _noiseless_uptrend_close(), _technical(), test_band_level_returns_price_space_levels(), test_bands_are_price_space_exp_conversions(), test_bands_snapshot_keys(), test_ema_gate_allows_reclaim_entry() (+15 more)

### Community 15 - "Fundamentals Backfill CLI"
Cohesion: 0.05
Nodes (21): cache_filing_data(), backfill_ticker(), _configure_identity(), _fundamental_to_row_dict(), main(), parse_args(), _load_fundamental(), CashFlowQuality (+13 more)

### Community 16 - "Ingest CLI"
Cohesion: 0.04
Nodes (27): build_parser(), _cmd_options(), _cmd_options_spread(), _cmd_quote(), _cmd_technical(), _format_result(), main(), analyze_bear_call_spread() (+19 more)

### Community 17 - "OOS Validation Steps"
Cohesion: 0.05
Nodes (23): main(), fmt_pf(), latest_step1_csv(), load_observed_from_csv(), save_step_csv(), train_metrics_rows(), generalization_verdict(), GeneralizationVerdict (+15 more)

### Community 18 - "Turtle Daily State Machine"
Cohesion: 0.07
Nodes (14): _apply_knobs(), events(), _fresh(), ingest_bars(), _now_iso(), positions(), propose(), record_decision() (+6 more)

### Community 19 - "Train-Era Backtest Step"
Cohesion: 0.05
Nodes (22): main(), is_nan(), portfolio_rows(), _build_result(), _fit_capacity(), _rf_adjusted_sharpe(), refit(), strategy_ticker() (+14 more)

### Community 20 - "Drift Day Context"
Cohesion: 0.06
Nodes (18): Bar, build_context(), DayContext, _ema_last(), _ibs(), _rv20(), DriftEngine, cmd_advise() (+10 more)

### Community 21 - "Fundamentals Storage CLI"
Cohesion: 0.04
Nodes (23): _cmd_fundamentals(), _cmd_metadata(), _cmd_query(), FundamentalsStorage, cli_storage(), parser(), test_cmd_fundamentals_dry_run(), test_cmd_fundamentals_empty_tickers() (+15 more)

### Community 22 - "Turtle Daily Tests"
Cohesion: 0.06
Nodes (15): bars_from_df(), breakout_bar(), burst_bar(), burst_candidate(), daily_ohlc(), _eval(), _find_bar(), ingest_fixture() (+7 more)

### Community 23 - "Regression Band Levels"
Cohesion: 0.06
Nodes (6): RegressionBandsStrategy, _make_technical(), TestBandsSnapshot, TestFit, TestNoLookahead, TestPredict

### Community 24 - "Screener Registry"
Cohesion: 0.06
Nodes (23): Stock Screen Skill, _discover_screener_modules(), get_screener(), list_screeners(), run_screener(), _build_parser(), main(), _print_report() (+15 more)

### Community 25 - "Technical Data Extraction"
Cohesion: 0.06
Nodes (20): _get_metadata_dict(), sync_technical(), TechnicalStorage, bulk_fetch_prices(), _download_and_store(), _download_batch(), _extract_rows(), _fake_frame() (+12 more)

### Community 26 - "Drawdown Screen CLI"
Cohesion: 0.07
Nodes (32): index_drawdown_pct(), main(), _print_dry_triage(), _print_triage(), _print_watchlist(), select_auto_tracks(), _as_float(), _default_sqlite_path() (+24 more)

### Community 27 - "News & Congress Nodes"
Cohesion: 0.07
Nodes (21): news_node(), _process(), build_trades_url(), AssetStats, BuyMomentumResult, MomentumAsset, PartyBreakdown, PartyBuyMomentum (+13 more)

### Community 28 - "Regime Classification Engine"
Cohesion: 0.07
Nodes (8): run_regime_engine(), _parse_date(), RegimeEngine, _dates(), TestFitContract, TestNoLookahead, TestZScore, _uptrend_closes()

### Community 29 - "Complete Backtest Runner"
Cohesion: 0.06
Nodes (15): bs_call(), bs_put(), strike_for_delta(), bs_delta(), bs_price(), _d1_d2(), norm_cdf(), prob_itm_short_put() (+7 more)

### Community 30 - "OpenInsider CLI"
Cohesion: 0.07
Nodes (21): _filter_and_sort(), main(), parse_args(), _print_table(), _to_trades(), _clean(), InsiderTrade, parse_date() (+13 more)

### Community 31 - "Proposal Factory"
Cohesion: 0.08
Nodes (21): propose(), PortfolioState, Proposal, build_entry_tree(), make_ctx(), make_proposer(), propose(), test_accum_no_exits_in_bear() (+13 more)

### Community 32 - "Capitol Trades CLI"
Cohesion: 0.08
Nodes (13): build_parser(), cmd_buy_momentum(), cmd_metadata(), cmd_party_momentum(), cmd_query(), cmd_save_trades(), cmd_scrape(), cmd_stats() (+5 more)

### Community 33 - "Fundamentals Row Storage"
Cohesion: 0.05
Nodes (13): _store_row(), count_cached_filings(), _default_sqlite_path(), ensure_history(), get_fundamental_as_of(), _normalize_date(), pit_db(), TestCliBackfill (+5 more)

### Community 34 - "Sleeve Proposal Builder"
Cohesion: 0.08
Nodes (6): _dte_between(), SleevePlanner, SleeveProposal, OptionsSnapshot, _state(), TestSleevePlanner

### Community 35 - "IBS & Realized Vol"
Cohesion: 0.06
Nodes (7): calc_ibs(), calc_realized_vol(), _rv(), _raw(), TestCalcIBS, TestCalcRealizedVol, TestTechnicalExtension

### Community 36 - "Backtest Notebook Completion"
Cohesion: 0.07
Nodes (18): load_watchlist(), main(), refresh_indicators(), render(), _render_v1_entry(), _render_v2_entry(), _coerce_option(), save_results() (+10 more)

### Community 38 - "High-52 Proximity Strategy"
Cohesion: 0.09
Nodes (9): High52ProximityStrategy, Rsi2PullbackStrategy, TurtleLongOnlyStrategy, _ramp_up(), _tech(), TestContract, TestHigh52, TestRsi2 (+1 more)

### Community 39 - "Ticker Enrichment"
Cohesion: 0.08
Nodes (18): _default_sqlite_path(), enrich_tickers(), EnrichmentCache, EnrichmentMetrics, _fetch_metric(), _first_number(), _get_client(), _is_rate_limit() (+10 more)

### Community 40 - "Screening Pipeline Models"
Cohesion: 0.07
Nodes (15): ScreenResult, BeatenValueOptions, _best_multiple(), CreditStressOptions, _net_debt_ebitda(), InsiderClusterOptions, _default_sqlite_path(), ScreenedUniverseStorage (+7 more)

### Community 41 - "Turtle Daily Evaluation"
Cohesion: 0.08
Nodes (17): _candidate_id(), _daily_adx_mapped(), evaluate_ticker(), _exit_trigger(), _intrinsic(), _iso_utc(), _manage_positions(), _market_snapshot() (+9 more)

### Community 42 - "Technical Data Fetch"
Cohesion: 0.07
Nodes (12): get_technical_or_fetch(), _build_parser(), _load_state(), main(), _print_report(), _proposal_to_json(), run(), _save_state() (+4 more)

### Community 43 - "ETF Regime Strategy"
Cohesion: 0.09
Nodes (4): EtfRegimeStrategy, TestContracts, TestSignals, _uptrend()

### Community 44 - "Turtle MCP Server"
Cohesion: 0.07
Nodes (14): _install_signal_handlers(), _handler(), _lifespan(), main(), shutdown_flush(), state(), _validate_live_quote(), _watchdog_alive() (+6 more)

### Community 45 - "Breakout Volume Screener"
Cohesion: 0.10
Nodes (20): Candidate, BreakoutVolumeOptions, screen(), OversoldRsi2Options, screen(), _wilder_rsi(), screen(), _sma_series() (+12 more)

### Community 46 - "Peer Valuation Analysis"
Cohesion: 0.08
Nodes (11): assess_risk_reward(), compare_valuations(), fetch_price_data(), generate_sleeve_proposals(), main(), pull_news(), run_workflow(), _fetch_5m() (+3 more)

### Community 47 - "Technical Snapshot Builder"
Cohesion: 0.13
Nodes (11): technical_from_bars(), ADX, ATR, BollingerBands, MovingAverages, PivotPoints, RealizedVol, WindowStats (+3 more)

### Community 48 - "Triage Metrics"
Cohesion: 0.12
Nodes (17): common_triage_metrics(), dollar_vol(), pct_off_high(), pct_off_low(), _r2(), ret_pct(), PriceWindow, test_common_triage_metrics() (+9 more)

### Community 49 - "Universe Fetch Payload"
Cohesion: 0.12
Nodes (22): _build_params(), fetch_universe(), _iter_pages_httpx(), parse_payload(), FakeClient, _load_payload(), _no_sleep(), _stub_browser() (+14 more)

### Community 50 - "Drift Engine Tree"
Cohesion: 0.09
Nodes (7): AccumSharePosition, AssignedSharePosition, CcOverlayPosition, CspPosition, NakedCallPosition, NormalSharePosition, Position

### Community 51 - "Insider Cluster Stats"
Cohesion: 0.12
Nodes (28): InsiderClusterStats, screen(), screen(), screen(), _candidate(), _credit_candidate(), _insider_candidate(), test_beaten_value_insufficient_drop() (+20 more)

### Community 52 - "Backtest Matrix"
Cohesion: 0.12
Nodes (11): main(), rnd(), run_variant(), main(), pooled_pf(), main(), parse_args(), load_frames() (+3 more)

### Community 53 - "RVOL Gate"
Cohesion: 0.12
Nodes (9): main(), run(), rvol_series(), _volumes_from_rows(), _mk_volumes(), _seed_db(), TestRun, TestRvolSeries (+1 more)

### Community 54 - "MCP Client"
Cohesion: 0.10
Nodes (6): load_credentials(), _parse_call_result(), _refresh_in_memory(), RhAuthError, RhCredentials, RhMcpClient

### Community 55 - "Turtle Watchlist"
Cohesion: 0.13
Nodes (9): latest_screen_tickers(), load_watchlist(), main(), run_gates(), save_watchlist(), sync_watchlist(), Watchlist, WatchlistEntry (+1 more)

### Community 56 - "Turtle Fundamental Results"
Cohesion: 0.16
Nodes (10): FundamentalResult, NewsResult, TechnicalResult, build_verdict_context(), format_valuation_lines(), _fund(), _news(), _tech() (+2 more)

### Community 57 - "Web Search Models"
Cohesion: 0.12
Nodes (11): SearchHit, SearchMode, SearchResponse, _build_investor_query(), _build_query(), _classify_hit(), _is_investor_comms_url(), search() (+3 more)

### Community 59 - "Finnhub News Module"
Cohesion: 0.14
Nodes (9): fetch_company_news_range(), FinnhubCompanyNews, format_company_news(), format_company_news_for_sentiment(), get_company_news(), _get_finnhub_client(), TestFormatCompanyNews, TestFormatCompanyNewsForSentiment (+1 more)

### Community 60 - "Valuation CLI"
Cohesion: 0.11
Nodes (13): _build_scenario(), _calc_market_fcf_multiple(), _calculate_pe_valuation(), _fetch_market_data(), _format_currency(), _format_pct(), main(), parse_args() (+5 more)

### Community 61 - "Watchdog Daemon Config"
Cohesion: 0.12
Nodes (7): WatchdogConfig, bars_from_df(), daily_ohlc(), FakeRhClient, TestTickTicker, tmp_cfg(), walk_5m()

### Community 62 - "Cash Runway Stress"
Cohesion: 0.15
Nodes (7): _fmt(), _fund(), TestContextMetrics, TestDividendsInBurn, TestGateMath, TestMissingData, TestToDict

### Community 63 - "Finnhub News Storage"
Cohesion: 0.14
Nodes (8): cache_articles(), _default_sqlite_path(), _dt_utc(), get_cached_company_news(), get_cached_news_as_result(), _init_sqlite(), _article(), TestCacheArticles

### Community 65 - "HTML Fetcher"
Cohesion: 0.15
Nodes (8): _detect_content_type(), _fetch_html(), fetch_page(), _fetch_pdf(), _fetch_raw(), tool_fetch_url(), tool_web_search(), FetchedPage

### Community 66 - "Expected Value Scenarios"
Cohesion: 0.16
Nodes (12): _parse_scenario_probs(), EVResult, expected_value(), Scenario, scenarios_from_probs(), test_ev_hand_computed(), test_ev_negative_when_bear_dominates(), test_ev_r_multiples() (+4 more)

### Community 67 - "Turtle Watchdog Driver"
Cohesion: 0.16
Nodes (4): Watchdog, StubCandidate, StubRunOutput, TestTriggerFilter

### Community 68 - "Trade Filters"
Cohesion: 0.13
Nodes (8): _filter_by_days(), get_all_trades_with_filters(), _get_db_path(), _IdCache, _parse_trade_date(), resolve_issuer_from_db(), resolve_issuer_id(), resolve_politician_id()

### Community 69 - "Politician Trade Models"
Cohesion: 0.13
Nodes (10): Issuer, Politician, TradeDates, _extract_date(), _extract_reporting_gap(), _is_valid_trade_row(), _parse_dates(), _parse_issuer_cell() (+2 more)

### Community 70 - "Screening Package"
Cohesion: 0.11
Nodes (15): UniverseEntry, _apply_mcap_band(), screen(), SqueezeStabilizeOptions, test_apply_mcap_band_drops_out_of_band_and_unknown(), _squeeze_candidate(), test_squeeze_falling_knife_fails(), test_squeeze_low_si_fails_and_no_data() (+7 more)

### Community 71 - "RV20 Regime Compare"
Cohesion: 0.18
Nodes (7): _closes_from_rows(), rv_floor_verdict(), rv_series(), _mk_closes(), TestClosesFromRows, TestRvFloorVerdict, TestRvSeries

### Community 72 - "IV Proxy Metrics"
Cohesion: 0.11
Nodes (4): _atm_iv(), _dte_from(), _iv_near_dte(), TestOptionsSnapshot

### Community 73 - "Verdict LLM Node"
Cohesion: 0.19
Nodes (4): verdict_node(), CycleProfile, TestBucketAndChecklistFields, TestVerdictNode

### Community 74 - "Cycle Classification"
Cohesion: 0.19
Nodes (6): classify_cycle(), _runway(), TestCyclicalTrough, TestDistressed, TestStableAndUnknown, TestSummaryLine

### Community 75 - "Historical Drawdown Candidates"
Cohesion: 0.15
Nodes (7): build_candidates(), screen_as_of(), universe_tickers(), _make_db(), TestCli, TestScreenAsOf, TestUniverseTickers

### Community 77 - "Trading Day Utils"
Cohesion: 0.15
Nodes (4): _resolve(), next_trading_day_default(), resolve_target_expiry(), TestExpiryResolution

### Community 78 - "Config & DB Settings"
Cohesion: 0.18
Nodes (6): DatabaseConfig, EdgarConfig, FinnhubConfig, GroqConfig, LlamaCppConfig, Settings

### Community 79 - "Insider Purchase Aggregation"
Cohesion: 0.22
Nodes (10): aggregate_purchases(), _is_exec(), test_aggregate_groups_by_ticker(), test_cluster_flag_at_five_buyers(), test_exec_titles_detected(), test_missing_values_count_as_zero(), test_sales_and_undated_dropped(), test_same_insider_counted_once() (+2 more)

### Community 81 - "Bar Queue Merge"
Cohesion: 0.18
Nodes (3): merge_bars(), _day_bars(), TestMergeBars

### Community 82 - "FlagFile Daemon Bridge"
Cohesion: 0.20
Nodes (10): daemonAlive(), FlagFile, Pidfile, turtleWatch(), escalate(), loadSeen(), paths(), saveSeen() (+2 more)

### Community 83 - "Trade Pagination Models"
Cohesion: 0.14
Nodes (3): PaginatedResult, _parse_page_data(), _parse_trade_stats()

### Community 85 - "Finnhub News CLI"
Cohesion: 0.18
Nodes (6): main(), parse_args(), FinnhubMarketNews, format_market_news(), get_market_news(), TestFormatMarketNews

### Community 86 - "Drawdown Options Config"
Cohesion: 0.25
Nodes (11): Drawdown3MOptions, screen(), _make_candidate(), test_custom_options(), test_drop_pct_math(), test_failed_results_appended_after_passed(), test_high_outside_lookback_ignored(), test_history_gate() (+3 more)

### Community 87 - "Osc Breakout Features"
Cohesion: 0.17
Nodes (4): Osc-Breakout Skill, compute_adx(), compute_oscillator_features(), map_adx_to_index()

### Community 88 - "Technical Signal Node"
Cohesion: 0.16
Nodes (5): output_node(), technical_node(), _process(), _extract_key_levels(), VerdictState

### Community 89 - "News Backfill CLI"
Cohesion: 0.17
Nodes (5): backfill_news_range(), main(), parse_args(), cache_coverage(), TestCoverage

### Community 91 - "NVDA Play EV Staging"
Cohesion: 0.19
Nodes (7): calculate_ev_scenarios(), calculate_risk_management(), calculate_staging_plan(), generate_staging_plan(), main(), print_staging_plan(), save_staging_plan()

### Community 92 - "Finnhub Storage Tests"
Cohesion: 0.13
Nodes (5): news_db(), TestBackfillNewsRange, fake_fetch(), TestGetCachedNewsAsResult, TestGetCompanyNewsAsOf

### Community 94 - "Trend Signal Derivation"
Cohesion: 0.35
Nodes (5): _derive_signal(), TestDeriveSignal, _ADX, _MA, _Tech

### Community 96 - "Crash Reversal Strategy"
Cohesion: 0.29
Nodes (3): CrashReversalStrategy, TestCrashReversal, _uptrend_with_noise()

### Community 99 - "NLP Prompt Templates"
Cohesion: 0.18
Nodes (3): mock_openai_response_factory(), mock_tenk(), mock_tenk_with_code_fences()

### Community 103 - "Technical Test Fixtures"
Cohesion: 0.23
Nodes (5): _generate_ohlcv(), minimal_ohlcv(), sample_extracted_data(), sample_ohlcv(), small_ohlcv()

### Community 104 - "Verdict Result Model"
Cohesion: 0.23
Nodes (4): _merge_errors(), VerdictResult, TestMergeErrors, TestVerdictResult

### Community 105 - "Value-Invest Checklist Docs"
Cohesion: 0.22
Nodes (10): Value-Invest Risk Checklist, ACLS Scorecard, FSLR Scorecard, LUMN Scorecard, Value-Invest Skill, Robinhood MCP, run_multi_ticker_workflow.py, Verdict Agent (+2 more)

### Community 107 - "Finnhub Metrics CLI"
Cohesion: 0.24
Nodes (4): fetch_ticker_data(), main(), parse_args(), _print_json()

### Community 108 - "Rate Provider Protocol"
Cohesion: 0.18
Nodes (3): BaseRateProvider, BaseRateStats, StaticPriorsProvider

### Community 119 - "Fundamentals Test Fixtures"
Cohesion: 0.28
Nodes (3): empty_financials(), partial_financials(), sample_financials()

### Community 120 - "ChatOpenAI Client Factory"
Cohesion: 0.25
Nodes (4): _create_llm(), _derive_bucket(), _llm_with_retry(), _process()

### Community 127 - "Bands v5 Review Notes"
Cohesion: 0.33
Nodes (6): Bands v5, Strategy / Sensor Proposals — Pre-Coding Review, Strategy Sandbox Findings — workflow-dev cycle, 52-Week High Proximity (L2), RSI(2) Pullback (S1), Turtle Breakout (L1)

### Community 133 - "Strategy Plan Docs"
Cohesion: 0.40
Nodes (5): Portfolio Agent Backtest Plan, Regression Bands Signals Plan, Strategy v2 Plan, Strategy v3 Plan, Trade Desk Agent Plan

### Community 134 - "Pre-Market Workflow Docs"
Cohesion: 0.40
Nodes (5): ChromaDB, SQLite, Daily Pre-Market Workflow, Finnhub News, Data Ingest

### Community 135 - "SPYM Strategy Notes"
Cohesion: 0.40
Nodes (5): Development Notes, SPYM Strategy Tree — Bear Accumulation Proposal, RegimeEngine, SPDR Portfolio S&P 500 ETF, Drift Strategy Advisory Engine

### Community 144 - "Bear Accumulation Docs"
Cohesion: 0.67
Nodes (3): Bear Accumulation Sleeve, Multi-Ticker Regime Backtest Summary, IBS Ladder

### Community 145 - "Decision Tree Docs"
Cohesion: 0.67
Nodes (3): Decision Tree, New Presentation Format Quick Reference, Options Trigger Table

## Knowledge Gaps
- **48 isolated node(s):** `.venv/bin/python`, `stocks`, `Turtle Strategy`, `Finnhub News`, `ChromaDB` (+43 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 2184 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **86 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `DriftEngine` connect `Drift Day Context` to `Drift Sleeve Gates`, `Technical Data Extraction`, `Proposal Factory`, `Drift Engine Tree`, `Strike Selection`?**
  _High betweenness centrality (0.035) - this node is a cross-community bridge._
- **Are the 37 inferred relationships involving `FinancialRaw` (e.g. with `calc_asset_turnover()` and `calc_capex_pct_revenue()`) actually correct?**
  _`FinancialRaw` has 37 INFERRED edges - model-reasoned connections that need verification._
- **What connects `.venv/bin/python`, `stocks`, `Turtle Strategy` to the rest of the system?**
  _48 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `Backtest Engine Core` be split into smaller, more focused modules?**
  _Cohesion score 0.029675387596899225 - nodes in this community are weakly interconnected._
- **Why does `StateStore` connect `Turtle Daily State Machine` to `Turtle Daily Tests`, `Turtle Daily Evaluation`, `Technical Data Fetch`, `Turtle MCP Server`, `Watchdog Daemon Config`, `Turtle Watchdog Driver`, `Daemon Bookkeeping`?**
  _High betweenness centrality (0.032) - this node is a cross-community bridge._
- **Are the 22 inferred relationships involving `TechnicalRaw` (e.g. with `load_raw()` and `to_ohlcv_frame()`) actually correct?**
  _`TechnicalRaw` has 22 INFERRED edges - model-reasoned connections that need verification._
- **Should `Outcome Scoring & Journal` be split into smaller, more focused modules?**
  _Cohesion score 0.026371703537057867 - nodes in this community are weakly interconnected._