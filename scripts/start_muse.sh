#!/bin/bash
# start_servers.sh — Run a single llama-server instance
#
# Muse Glimmer 1.5 30B (Q4_K_M) — reasoning / coding agent
#   - 1 slot, 200K context, full Metal offload
#   - Port: 8080
#
# Weights are ~19.2 GB; KV cache comes on top and grows with --ctx-size.

set -e

# ─── Pre-flight: check that the model exists ───────────────────────
MODEL_DIR="$HOME/models/muse-glimmer-1.5-30b"
MODEL="$MODEL_DIR/Muse-Glimmer-1.5-30B-Q4_K_M.gguf"

# ─── Kill any existing llama-server on our port ────────────────────
kill $(lsof -tiTCP:8080 -sTCP:LISTEN) 2>/dev/null || true
sleep 1

echo ""
echo "[Server] Muse Glimmer 1.5 30B  →  localhost:8080  (1 slot, 200K ctx)"
echo ""

llama-server \
  -m "$MODEL" \
  --n-gpu-layers 999 \
  --ctx-size 500000 \
  --flash-attn on \
  --host 127.0.0.1 \
  --port 8080 \
  --parallel 1 \
  --threads 8 \
  --threads-batch 8 \
  --cont-batching \
  --jinja \
  &
SERVER_PID=$!

# ─── Wait for the server to be ready (up to 3 minutes) ─────────────
echo "Waiting for server to start..."
SERVER_READY=false

for i in $(seq 1 180); do
    # /health returns an error until the model has finished loading
    if curl -sf http://localhost:8080/health >/dev/null 2>&1; then
        SERVER_READY=true
        break
    fi
    # Stop waiting if the process has died
    kill -0 "$SERVER_PID" 2>/dev/null || break
    sleep 1
done

if [ "$SERVER_READY" = false ]; then
    echo "ERROR: Server failed to start"
    kill "$SERVER_PID" 2>/dev/null || true
    exit 1
fi

echo ""
echo "✓ Server running: http://localhost:8080/v1"
echo "To stop:  Ctrl+C, or kill $SERVER_PID"
echo ""

# Keep script alive so Ctrl+C stops the server
wait