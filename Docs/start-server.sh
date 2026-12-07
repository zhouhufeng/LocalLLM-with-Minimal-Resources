#!/bin/zsh
# Start the local Bonsai 2.5 27B server: OpenAI-compatible API at http://127.0.0.1:8080/v1
#   Docs/start-server.sh            # thinking off (faster; good for Qwen Code)
#   BONSAI_THINKING=1 Docs/start-server.sh   # thinking on by default
# Extra arguments go to mlx_lm.server, e.g. --port 8081 --max-tokens 16384
# For Qwen Code, pre-read its saved instructions once the server is up (~5 min, in the background):
#   curl -X POST http://127.0.0.1:8080/bonsai/warmup      (`bonsai start` does this for you)
set -euo pipefail
ROOT="${0:A:h:h}"
cd "$ROOT"

if curl -s -m 2 http://127.0.0.1:8080/v1/models >/dev/null 2>&1; then
  echo "A server is already running on port 8080."
  exit 0
fi

THINK=false; SAMPLING=()
if [[ "${BONSAI_THINKING:-0}" == "1" ]]; then THINK=true; SAMPLING=(--temp 1.0 --top-p 0.95); fi

echo "Loading model (about 3 min from the external USB SSD, ~10 s if the file is cached)..."
exec "$ROOT/.venv/bin/python" "$ROOT/Docs/serve_bonsai.py" \
  --chat-template-args "{\"enable_thinking\": $THINK}" "${SAMPLING[@]}" "$@"
