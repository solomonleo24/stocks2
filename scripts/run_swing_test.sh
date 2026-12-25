#!/usr/bin/env bash
# Quick multi-ticker swing test runner
# Tests the 1h oscillator with classic turtle sizing across multiple tickers

set -e

TICKERS=("SPY" "QQQ" "AAPL" "MSFT" "NVDA")
DAYS=365
EXIT_MODE="donchian_low"

echo "=========================================="
echo "Swing Test — Multi-Ticker Runner"
echo "=========================================="
echo "Tickers: ${TICKERS[*]}"
echo "Days: $DAYS"
echo "Exit mode: $EXIT_MODE"
echo ""

for TICKER in "${TICKERS[@]}"; do
    echo "Testing $TICKER..."
    python -m src.strategy.turtle_rev.swing_test \
        --ticker "$TICKER" \
        --days "$DAYS" \
        --exit-mode "$EXIT_MODE" \
        --json 2>/dev/null | jq -r '
            "\(.ticker): \(.n_trades) trades, $\(.total_pnl | floor) (\(.total_return_pct | floor)%), win rate \(.win_rate * 100 | floor)%",
            "  max_dd: \(.max_drawdown | floor)%",
            "  exit reasons: \(.exit_reasons.count | to_entries | map("\(.key): \(.value)") | join(", "))"
        ' || echo "  ERROR: Failed to process $TICKER"
    echo ""
done

echo "=========================================="
echo "Multi-ticker test complete"
echo "=========================================="