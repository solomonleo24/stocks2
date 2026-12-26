#!/bin/bash
# start_servers.sh — Run Qwen4-35B-A3B llama-server instance
#
# Server A: Qwen4-35B-A3B — your reasoning/analysis agent (coding agent)
#   - 1 slot, 200K context, full Metal offload
#   - Used for: deep reasoning, synthesis, long-context tasks
#   - Port: 8080

set -e

# ─── Pre-flight: check that model exists ───────────────────────────
MODEL_A="$HOME/models/qwen4-35b-a3b/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"

echo "Checking model file..."

if [ ! -f "$MODEL_A" ]; then
    echo "ERROR: Model A not found at $MODEL_A"
    exit 1
fi

# ─── Kill any existing llama-server instance on port 8080 ──────────
kill $(lsof -ti:8080) 2>/dev/null || true
sleep 1

echo ""
echo "═══════════════════════════════════════════════════════════════"
echo " Starting llama-server"
echo "═══════════════════════════════════════════════════════════════"
echo ""

# ─── Server A: Qwen4-35B-A3B ───────────────────────────────────────
echo "[Server A] Qwen4-35B-A3B    →  localhost:8080  (1 slot, 200K ctx)"
echo "           Purpose: synthesis, strategy, long-context analysis"
echo ""

llama-server \
  -m "$MODEL_A" \
  --n-gpu-layers 999 \
  --ctx-size 200000 \
  --flash-attn on \
  --host 127.0.0.1 \
  --port 8080 \
  --parallel 1 \
  --threads 10 \
  --threads-batch 10 \
  --cont-batching \
  --jinja \
  --reasoning-effort low \
  --reasoning-budget 2048 \
  --reasoning-budget-message $'\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n' \
  --repeat-penalty 1.1 \
  --repeat-last-n 256 &

# ─── Wait for server to be ready ───────────────────────────────────
echo "Waiting for server to start..."
echo ""

SERVER_A_READY=false

for i in $(seq 1 30); do
    if curl -s http://localhost:8080/v1/models >/dev/null 2>&1; then
        echo "  ✓ Server A ready (port 8080)"
        SERVER_A_READY=true
        break
    fi
    sleep 1
done

if [ "$SERVER_A_READY" = false ]; then
    echo "ERROR: Server A failed to start"
    exit 1
fi

echo ""
echo "═══════════════════════════════════════════════════════════════"
echo " Server running"
echo "   Server A: http://localhost:8080/v1"
echo "═══════════════════════════════════════════════════════════════"
echo ""
echo "To stop:  kill \$(lsof -ti:8080)"
echo ""

# Keep script alive so Ctrl+C stops the server
wait
