#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

VENV_DIR="$ROOT_DIR/.venv"
API_PORT="${API_PORT:-5000}"
DASHBOARD_PORT="${DASHBOARD_PORT:-8501}"
REQ_HASH_FILE="$VENV_DIR/.requirements.sha1"

port_in_use() {
  python - "$1" <<'PY'
import socket
import sys

port = int(sys.argv[1])
sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
sock.settimeout(0.2)
is_used = sock.connect_ex(("127.0.0.1", port)) == 0
sock.close()
raise SystemExit(0 if is_used else 1)
PY
}

if [[ -d "$VENV_DIR" ]]; then
  # shellcheck disable=SC1091
  source "$VENV_DIR/bin/activate"
else
  echo "[setup] Creating virtual environment..."
  python3 -m venv "$VENV_DIR"
  # shellcheck disable=SC1091
  source "$VENV_DIR/bin/activate"
  echo "[setup] Installing dependencies..."
  pip install --upgrade pip
  pip install -r requirements.txt
fi

REQ_HASH="$(shasum "$ROOT_DIR/requirements.txt" | awk '{print $1}')"
KNOWN_HASH=""
if [[ -f "$REQ_HASH_FILE" ]]; then
  KNOWN_HASH="$(cat "$REQ_HASH_FILE")"
fi
if [[ "$REQ_HASH" != "$KNOWN_HASH" ]]; then
  echo "[setup] Syncing Python dependencies..."
  pip install -r requirements.txt
  echo "$REQ_HASH" > "$REQ_HASH_FILE"
fi

if ! command -v python >/dev/null 2>&1; then
  echo "[error] Python not available in venv."
  exit 1
fi

if port_in_use "$API_PORT"; then
  echo "[error] API port ${API_PORT} is already in use."
  echo "        Override with: API_PORT=5050 ./run_all.sh"
  exit 1
fi

if port_in_use "$DASHBOARD_PORT"; then
  echo "[error] Dashboard port ${DASHBOARD_PORT} is already in use."
  echo "        Override with: DASHBOARD_PORT=8601 ./run_all.sh"
  exit 1
fi

mkdir -p "$ROOT_DIR/artifacts"

cleanup() {
  echo ""
  echo "[shutdown] Stopping services..."
  if [[ -n "${API_PID:-}" ]] && kill -0 "$API_PID" 2>/dev/null; then
    kill "$API_PID" 2>/dev/null || true
  fi
  if [[ -n "${DASH_PID:-}" ]] && kill -0 "$DASH_PID" 2>/dev/null; then
    kill "$DASH_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

echo "[run] Generating fresh artifacts via pipeline..."
python -m surggraph_pipeline.scripts.run_pipeline

echo "[run] Starting Flask API on http://localhost:${API_PORT}"
API_HOST="0.0.0.0" API_PORT="$API_PORT" python -m surggraph_pipeline.api.app > "$ROOT_DIR/artifacts/api.log" 2>&1 &
API_PID=$!

echo "[run] Starting Streamlit dashboard on http://localhost:${DASHBOARD_PORT}"
PYTHONPATH="$ROOT_DIR" STREAMLIT_BROWSER_GATHER_USAGE_STATS=false streamlit run surggraph_pipeline/dashboard/app.py \
  --server.port="$DASHBOARD_PORT" \
  --server.address=0.0.0.0 \
  --server.headless=true \
  > "$ROOT_DIR/artifacts/dashboard.log" 2>&1 &
DASH_PID=$!

echo "[ready] API: http://localhost:${API_PORT}/insights"
echo "[ready] Dashboard: http://localhost:${DASHBOARD_PORT}"
echo "[ready] Logs: artifacts/api.log, artifacts/dashboard.log"
echo "[ready] Press Ctrl+C to stop both services."

wait "$API_PID" "$DASH_PID"
