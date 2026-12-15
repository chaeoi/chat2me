#!/bin/sh
set -eu

VOICE_ROLE="${VOICE_ROLE:-chat2me-llm}"

. /entrypoint-lib.sh

json_text_value() {
  key="$1"
  sed -n "s/.*\"$key\"[[:space:]]*:[[:space:]]*\"\\([^\"]*\\)\".*/\\1/p"
}

json_number_value() {
  key="$1"
  sed -n "s/.*\"$key\"[[:space:]]*:[[:space:]]*\\([0-9][0-9]*\\).*/\\1/p"
}

print_progress() {
  label="$1"
  completed="$2"
  total="$3"
  status="$4"

  case "$completed" in ''|*[!0-9]*) completed=0 ;; esac
  case "$total" in ''|*[!0-9]*) total=0 ;; esac

  if [ "$total" -gt 0 ]; then
    awk -v label="$label" -v done="$completed" -v total="$total" -v status="$status" '
      BEGIN {
        width = 24
        pct = int(done * 100 / total)
        if (pct > 100) pct = 100
        filled = int(pct * width / 100)
        bar = ""
        for (i = 0; i < width; i++) bar = bar (i < filled ? "#" : "-")
        printf("[llm] %s [%s] %3d%% %.1f/%.1f MB %s\n", label, bar, pct, done / 1048576, total / 1048576, status)
      }'
  else
    awk -v label="$label" -v done="$completed" -v status="$status" '
      BEGIN {
        printf("[llm] %s %.1f MB %s\n", label, done / 1048576, status)
      }'
  fi
}

pull_model_with_progress() {
  pull_target_model="$1"
  fifo="/tmp/ollama-pull.$$"
  rm -f "$fifo"
  mkfifo "$fifo"

  curl -fsS -N \
    -H "Content-Type: application/json" \
    -d "{\"name\":\"$pull_target_model\",\"stream\":true}" \
    http://127.0.0.1:11434/api/pull >"$fifo" &
  curl_pid="$!"

  api_error=0
  last_key=""
  while IFS= read -r line; do
    error="$(printf '%s\n' "$line" | json_text_value error)"
    if [ -n "$error" ]; then
      echo "[llm] pull error: $error" >&2
      api_error=1
      continue
    fi

    status="$(printf '%s\n' "$line" | json_text_value status)"
    completed="$(printf '%s\n' "$line" | json_number_value completed)"
    total="$(printf '%s\n' "$line" | json_number_value total)"
    digest="$(printf '%s\n' "$line" | json_text_value digest)"

    if [ -n "$completed" ] && [ -n "$total" ] && [ "$total" -gt 0 ] 2>/dev/null; then
      pct=$((completed * 100 / total))
      bucket=$((pct / 5 * 5))
      key="${digest:-blob}:$bucket"
      if [ "$key" != "$last_key" ] || [ "$pct" -eq 100 ]; then
        print_progress "$pull_target_model" "$completed" "$total" "$status"
        last_key="$key"
      fi
    elif [ -n "$status" ]; then
      echo "[llm] $pull_target_model: $status"
    fi
  done <"$fifo"

  curl_status=0
  wait "$curl_pid" || curl_status="$?"
  rm -f "$fifo"

  [ "$curl_status" -eq 0 ] && [ "$api_error" -eq 0 ]
}

print_ollama_log_tail() {
  [ -f "$OLLAMA_LOG_FILE" ] || return 0
  echo "[llm] recent LLM log:" >&2
  tail -n 80 "$OLLAMA_LOG_FILE" >&2 || true
}

prefix_ollama_logs() {
  while IFS= read -r line || [ -n "$line" ]; do
    timestamp="$(date '+%Y-%m-%dT%H:%M:%S%z')"
    printf '%s [info] [%s] [ollama] %s\n' "$timestamp" "$VOICE_ROLE" "$line" >> "$OLLAMA_LOG_FILE" 2>/dev/null || true
  done
}

init_config
load_runtime_env
OLLAMA_LOG_FILE="/app/log/$VOICE_ROLE.log"
mkdir -p "$(dirname "$OLLAMA_LOG_FILE")"
: "${OLLAMA_MODEL:?OLLAMA_MODEL must be set in runtime.env}"

warm_model() {
  python3 - "$1" "$2" <<'PYTHON'
import json
import os
import sys
import urllib.request

payload = {
    "model": sys.argv[1],
    "messages": [{"role": "user", "content": "只回答OK"}],
    "options": {
        "num_ctx": int(sys.argv[2]),
        "num_predict": 3,
        "num_thread": int(os.getenv("OLLAMA_NUM_THREAD", "8")),
    },
    "stream": False,
    "think": False,
    "keep_alive": os.getenv("OLLAMA_KEEP_ALIVE") or "30m",
}
request = urllib.request.Request("http://127.0.0.1:11434/api/chat", json.dumps(payload).encode(),
                                 {"Content-Type": "application/json"})
with urllib.request.urlopen(request, timeout=120) as response:
    if not json.load(response).get("done"):
        raise SystemExit("incomplete warmup")
PYTHON
}

ensure_model_ready() {
  if ! /bin/ollama show "$1" >/dev/null 2>&1; then
    until pull_model_with_progress "$1"; do
      echo "[llm] retrying download of $1"
      sleep 5
    done
  fi
  until warm_model "$1" "$2"; do
    echo "[llm] failed to warm $1, keeping existing weights and retrying" >&2
    sleep 15
  done
  echo "[llm] $1 ready (context $2)"
}

# Bound the server default too, including CLI requests without explicit options.
export OLLAMA_CONTEXT_LENGTH="${OLLAMA_NUM_CTX:-4096}"
export OLLAMA_NUM_PARALLEL="${OLLAMA_NUM_PARALLEL:-1}"

OLLAMA_LOG_PIPE="/tmp/ollama-log.$$"
rm -f "$OLLAMA_LOG_PIPE"
mkfifo "$OLLAMA_LOG_PIPE"
prefix_ollama_logs <"$OLLAMA_LOG_PIPE" &
OLLAMA_LOGGER_PID="$!"

/bin/ollama serve >"$OLLAMA_LOG_PIPE" 2>&1 &
OLLAMA_PID="$!"

until /bin/ollama list >/dev/null 2>&1; do
  if ! kill -0 "$OLLAMA_PID" 2>/dev/null; then
    echo "[llm] Ollama exited before it became ready" >&2
    print_ollama_log_tail
    exit 1
  fi
  sleep 2
done

(
  ensure_model_ready "$OLLAMA_MODEL" "$OLLAMA_CONTEXT_LENGTH"

  if [ -n "${INTENT_MODEL:-}" ]; then
    if [ "$INTENT_MODEL" = "$OLLAMA_MODEL" ]; then
      echo "[llm] local intent model matches local chat model: $INTENT_MODEL"
    else
      ensure_model_ready "$INTENT_MODEL" "${INTENT_NUM_CTX:-$OLLAMA_CONTEXT_LENGTH}"
    fi
  fi
) &

trap 'kill "$OLLAMA_PID" "$OLLAMA_LOGGER_PID" 2>/dev/null || true; rm -f "$OLLAMA_LOG_PIPE"' INT TERM
exec "$@"
