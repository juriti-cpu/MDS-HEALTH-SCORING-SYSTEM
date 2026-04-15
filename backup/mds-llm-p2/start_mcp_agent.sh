#!/usr/bin/env bash
# =================================================================
# start_mcp_agent.sh — Launch the MDS MCP Agent (HTTP server mode)
# =================================================================
#
# Starts the MCP Agent HTTP server on port 8091.
# The Qwen 2.5 3B model is started ON DEMAND when the first request
# arrives and shut down automatically after idle (default: 5 minutes).
#
# Usage:
#   ./start_mcp_agent.sh                              # HTTP server (default)
#   ./start_mcp_agent.sh --interactive                # Interactive CLI
#   ./start_mcp_agent.sh -q "search CDETS for ..."   # Single query
#   ./start_mcp_agent.sh --list-tools                 # List all MCP tools
#   ./start_mcp_agent.sh --qwen-idle-timeout 600      # 10-min idle timeout
#   ./start_mcp_agent.sh --qwen-idle-timeout 0        # Never auto-shutdown Qwen
#   ./start_mcp_agent.sh --qwen-stop-after-request    # Stop Qwen right after each request
#   ./start_mcp_agent.sh --server-stop-after-request  # Stop HTTP server after each request
#
# Environment variables:
#   QWEN_PORT   — Qwen llama-server port (default: 8090)
#   AGENT_PORT  — MCP agent HTTP server port (default: 8091)
# =================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="${SCRIPT_DIR}/mcp_venv"
AGENT="${SCRIPT_DIR}/mds_mcp_agent.py"
AGENT_SERVER="${SCRIPT_DIR}/mds_mcp_agent_server.py"
QWEN_PORT="${QWEN_PORT:-8090}"
AGENT_PORT="${AGENT_PORT:-8091}"

# ── Check venv ────────────────────────────────────────────────────
if [[ ! -f "${VENV}/bin/python" ]]; then
    echo "ERROR: Virtual environment not found at ${VENV}"
    echo "Create it with:"
    echo "  /bin/python3.12 -m venv ${VENV}"
    echo "  ${VENV}/bin/pip install 'mcp[cli]' requests"
    exit 1
fi

# ── Determine mode ────────────────────────────────────────────────
MODE="server"
for arg in "$@"; do
    case "$arg" in
        --interactive|-i)  MODE="interactive" ;;
        -q|--query)        MODE="cli" ;;
        --list-tools)      MODE="cli" ;;
    esac
done

export MDS_LLM_URL="http://localhost:${QWEN_PORT}"

echo ""
echo "========================================"
echo "  MDS MCP Agent (Qwen 2.5 + MCP Tools)"
echo "  Mode: ${MODE}"
if [[ "$MODE" == "server" ]]; then
    echo "  HTTP server: port ${AGENT_PORT}"
    echo "  Qwen: starts on demand, stops after idle"
fi
echo "========================================"
echo ""

if [[ "$MODE" == "server" ]]; then
    exec "${VENV}/bin/python" "${AGENT_SERVER}" \
        --port "${AGENT_PORT}" \
        --qwen-port "${QWEN_PORT}" \
        "$@"
else
    # Interactive / single-query CLI — start Qwen manually if needed
    LLAMA_SERVER="/ws/juriti-bgl/mds-llm-p1/llama.cpp/bin/llama-server"
    LLAMA_LIBS="/ws/juriti-bgl/mds-llm-p1/llama.cpp/build/bin"
    QWEN_MODEL="/ws/juriti-bgl/mds-llm-p1/qwen2.5-3b-instruct-q4_k_m.gguf"

    if ! curl -s "http://localhost:${QWEN_PORT}/health" 2>/dev/null | grep -q '"ok"'; then
        echo "Starting Qwen 2.5 3B on port ${QWEN_PORT}..."
        LD_LIBRARY_PATH="${LLAMA_LIBS}" \
        nohup "${LLAMA_SERVER}" \
            -m "${QWEN_MODEL}" \
            --host 0.0.0.0 --port "${QWEN_PORT}" \
            -c 4096 -t 4 \
            > /tmp/qwen_mcp_server.log 2>&1 &
        echo "  PID: $!"
        for i in $(seq 1 30); do
            if curl -s "http://localhost:${QWEN_PORT}/health" 2>/dev/null | grep -q '"ok"'; then
                echo "  Qwen ready!"; break
            fi
            sleep 2
        done
    else
        echo "Qwen already running on port ${QWEN_PORT}"
    fi

    exec "${VENV}/bin/python" "${AGENT}" \
        --llm-url "http://localhost:${QWEN_PORT}" \
        "$@"
fi
