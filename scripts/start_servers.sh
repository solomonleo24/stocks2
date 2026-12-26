#!/bin/bash
# start_servers.sh — Run two llama-server instances simultaneously
#
# Server A: Qwen4-35B-A3B — your reasoning/analysis agent (coding agent)
#   - 1 slot, 264K context, full Metal offload
#   - Used for: deep reasoning, synthesis, long-context tasks
#   - Port: 8080
#
# Server B: Qwen2.5-7B — your fast tool-use agent
#   - 2 slots, 16K context, light dense model
#   - Used for: quick lookups, structured extraction, tool routing,
#     short prompts that don't need 35B-level reasoning
#   - Port: 8081
#
# Memory usage on M1 Max 64GB:
#   Qwen4-35B-A3B Q4_K_M:    ~22 GB + KV cache (~5 GB) = ~27 GB
#   Qwen2.5-7B Q4_K_M:       ~5 GB     + KV cache (~0.5 GB) = ~5.5 GB
#   OS + Python + Chroma + SQLite + buffers: ~15 GB
#   Total: ~48 GB / 64 GB — comfortably fit

set -e

# ─── Pre-flight: check that models exist ───────────────────────────
MODEL_A="$HOME/models/qwen4-35b-a3b/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
MODEL_B="$HOME/models/qwen2.5-7b/Qwen2.5-7B-Instruct-Q4_K_M.gguf"

echo "Checking model files..."

if [ ! -f "$MODEL_A" ]; then
    echo "ERROR: Model A not found at $MODEL_A"
    exit 1
fi

if [ ! -f "$MODEL_B" ]; then
    echo "ERROR: Model B not found at $MODEL_B"
    echo ""
    echo "Download it with:"
    echo "  wget -O $MODEL_B https://huggingface.co/bartowski/Qwen2.5-7B-Instruct-GGUF/resolve/main/Qwen2.5-7B-Instruct-Q4_K_M.gguf"
    echo ""
    exit 1
fi

# ─── Kill any existing llama-server instances on our ports ─────────
kill $(lsof -ti:8080) 2>/dev/null || true
kill $(lsof -ti:8081) 2>/dev/null || true
sleep 1

echo ""
echo "═══════════════════════════════════════════════════════════════"
echo " Starting two llama-server instances"
echo "═══════════════════════════════════════════════════════════════"
echo ""

# ─── Server A: Big model for deep reasoning ────────────────────────
echo "[Server A] Qwen4-35B-A3B    →  localhost:8080  (1 slot, 264K ctx)"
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
  --repeat-last-n 256 \
  &

# ─── Server B: Small model for fast tool-use ───────────────────────
echo "[Server B] Qwen2.5-7B       →  localhost:8081  (2 slots, 16K ctx)"
echo "           Purpose: structured extraction, tool routing, quick checks"
echo ""

llama-server \
  -m "$MODEL_B" \
  --n-gpu-layers 999 \
  --ctx-size 100000 \
  --flash-attn on \
  --host 127.0.0.1 \
  --port 8081 \
  --parallel 4 \
  --threads 4 \
  --threads-batch 4 \
  --cont-batching \
  --jinja \
  &

# ─── Wait for both servers to be ready ─────────────────────────────
echo "Waiting for servers to start..."
echo ""

SERVER_A_READY=false
SERVER_B_READY=false

for i in $(seq 1 30); do
    if [ "$SERVER_A_READY" = false ]; then
        if curl -s http://localhost:8080/v1/models >/dev/null 2>&1; then
            echo "  ✓ Server A ready (port 8080)"
            SERVER_A_READY=true
        fi
    fi
    if [ "$SERVER_B_READY" = false ]; then
        if curl -s http://localhost:8081/v1/models >/dev/null 2>&1; then
            echo "  ✓ Server B ready (port 8081)"
            SERVER_B_READY=true
        fi
    fi
    if [ "$SERVER_A_READY" = true ] && [ "$SERVER_B_READY" = true ]; then
        break
    fi
    sleep 1
done

if [ "$SERVER_A_READY" = false ]; then
    echo "ERROR: Server A failed to start"
    exit 1
fi

if [ "$SERVER_B_READY" = false ]; then
    echo "ERROR: Server B failed to start"
    exit 1
fi

echo ""
echo "═══════════════════════════════════════════════════════════════"
echo " Both servers running"
echo "   Server A: http://localhost:8080/v1 (big model)"
echo "   Server B: http://localhost:8081/v1 (small model)"
echo "═══════════════════════════════════════════════════════════════"
echo ""
echo "To stop:  kill \$(lsof -ti:8080) \$(lsof -ti:8081)"
echo ""

# Keep script alive so Ctrl+C stops both
wait
