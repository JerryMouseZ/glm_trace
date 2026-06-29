#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  scripts/start_sglang_glm47flash.sh [start|stop|restart|status] --cards 4|8 [options]

Examples:
  scripts/start_sglang_glm47flash.sh start --cards 4 --wait --tail
  scripts/start_sglang_glm47flash.sh restart --cards 8 --wait
  scripts/start_sglang_glm47flash.sh status
  scripts/start_sglang_glm47flash.sh stop

Options:
  --cards N             GPU count: 4 => TP4/PP1, 8 => TP4/PP2.
  --gpus LIST           CUDA_VISIBLE_DEVICES list. Defaults:
                          4 cards: 0,2,4,5
                          8 cards: 0,1,2,3,4,5,6,7
  --model-dir PATH      Model snapshot path.
  --host HOST           Bind host. Default: 127.0.0.1
  --port PORT           Bind port. Default: 30000
  --log FILE            Log file path. Default: /tmp/sglang-glm47flash-${cards}card.log
  --pid-file FILE       PID file path. Default: /tmp/sglang-glm47flash.pid
  --storage-dir DIR     HiCache file storage path.
  --storage-mode MODE   HiCache L3 storage mode: file or none. Default: file.
  --kv-trace FILE       Write SGLang KV/cache trace JSONL to FILE.
  --kv-block-trace FILE Write compact binary KV block access trace to FILE.
  --no-kv-trace         Disable SGLang KV/cache trace even if env is set.
  --no-kv-block-trace   Disable binary KV block access trace even if env is set.
  --foreground          Run in the foreground instead of nohup background mode.
  --tail                Tail the log after starting in background mode.
  --wait[=SECONDS]      Wait for /v1/models to become ready. Default with flag: 900.
  --dry-run             Print the command without starting the server.
  -h, --help            Show this help.

Environment overrides:
  MODEL_DIR, SGLANG_CARDS, SGLANG_CUDA_VISIBLE_DEVICES, HOST, PORT,
  SERVED_MODEL_NAME, ADMIN_API_KEY, CONTEXT_LENGTH, MAX_TOTAL_TOKENS,
  MAX_RUNNING_REQUESTS, MAX_PREFILL_TOKENS, CHUNKED_PREFILL_SIZE,
  MEM_FRACTION_STATIC, HICACHE_SIZE_GB, HICACHE_STORAGE_MAX, HICACHE_STORAGE_MODE,
  FILE_STORAGE_PATH, SGLANG_KV_TRACE_PATH, KV_TRACE_PATH,
  SGLANG_KV_BLOCK_TRACE_PATH, KV_BLOCK_TRACE_PATH, LOG_FILE, PID_FILE,
  LOG_LEVEL.
EOF
}

repo_root() {
  cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd
}

die() {
  echo "error: $*" >&2
  exit 1
}

device_count() {
  awk -F',' '{print NF}' <<<"$1"
}

pid_is_alive() {
  local pid="$1"
  [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null
}

port_is_open() {
  python - "$1" "$2" <<'PY'
import socket
import sys

host, port = sys.argv[1], int(sys.argv[2])
with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
    sock.settimeout(1.0)
    sys.exit(0 if sock.connect_ex((host, port)) == 0 else 1)
PY
}

wait_ready() {
  local url="$1"
  local pid="$2"
  local seconds="$3"

  for _ in $(seq 1 "$seconds"); do
    if curl --noproxy '*' -fsS "$url/v1/models" >/dev/null 2>&1; then
      echo "ready: $url"
      return 0
    fi
    if ! pid_is_alive "$pid"; then
      return 1
    fi
    sleep 1
  done

  return 1
}

ROOT_DIR="$(repo_root)"
DEFAULT_MODEL_DIR="/data/home/jz/.cache/huggingface/hub/models--zai-org--GLM-4.7-Flash/snapshots/7dd20894a642a0aa287e9827cb1a1f7f91386b67"

ACTION="start"
CARDS="${SGLANG_CARDS:-4}"
CUDA_DEVICES="${SGLANG_CUDA_VISIBLE_DEVICES:-}"
MODEL_DIR="${MODEL_DIR:-$DEFAULT_MODEL_DIR}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-30000}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-glm-4.7-flash}"
ADMIN_API_KEY="${ADMIN_API_KEY:-glm-trace-admin}"
CONTEXT_LENGTH="${CONTEXT_LENGTH:-131072}"
MAX_TOTAL_TOKENS="${MAX_TOTAL_TOKENS:-262144}"
MAX_RUNNING_REQUESTS="${MAX_RUNNING_REQUESTS:-128}"
MAX_PREFILL_TOKENS="${MAX_PREFILL_TOKENS:-16384}"
CHUNKED_PREFILL_SIZE="${CHUNKED_PREFILL_SIZE:-1024}"
MEM_FRACTION_STATIC="${MEM_FRACTION_STATIC:-0.95}"
LOG_LEVEL="${LOG_LEVEL:-info}"
PID_FILE="${PID_FILE:-/tmp/sglang-glm47flash.pid}"
FOREGROUND=0
TAIL_LOG=0
WAIT_SECONDS=0
DRY_RUN=0
EXPLICIT_LOG_FILE="${LOG_FILE:-}"
EXPLICIT_STORAGE_PATH="${FILE_STORAGE_PATH:-}"
EXPLICIT_STORAGE_MAX="${HICACHE_STORAGE_MAX:-}"
EXPLICIT_HICACHE_SIZE="${HICACHE_SIZE_GB:-}"
HICACHE_STORAGE_MODE="${HICACHE_STORAGE_MODE:-file}"
KV_TRACE_PATH="${SGLANG_KV_TRACE_PATH:-${KV_TRACE_PATH:-}}"
KV_BLOCK_TRACE_PATH="${SGLANG_KV_BLOCK_TRACE_PATH:-${KV_BLOCK_TRACE_PATH:-}}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    start|stop|restart|status)
      ACTION="$1"
      shift
      ;;
    4|8)
      CARDS="$1"
      shift
      ;;
    --cards)
      [[ $# -ge 2 ]] || die "--cards requires a value"
      CARDS="$2"
      shift 2
      ;;
    --cards=*)
      CARDS="${1#*=}"
      shift
      ;;
    --gpus)
      [[ $# -ge 2 ]] || die "--gpus requires a value"
      CUDA_DEVICES="$2"
      shift 2
      ;;
    --gpus=*)
      CUDA_DEVICES="${1#*=}"
      shift
      ;;
    --model-dir)
      [[ $# -ge 2 ]] || die "--model-dir requires a value"
      MODEL_DIR="$2"
      shift 2
      ;;
    --model-dir=*)
      MODEL_DIR="${1#*=}"
      shift
      ;;
    --host)
      [[ $# -ge 2 ]] || die "--host requires a value"
      HOST="$2"
      shift 2
      ;;
    --host=*)
      HOST="${1#*=}"
      shift
      ;;
    --port)
      [[ $# -ge 2 ]] || die "--port requires a value"
      PORT="$2"
      shift 2
      ;;
    --port=*)
      PORT="${1#*=}"
      shift
      ;;
    --log)
      [[ $# -ge 2 ]] || die "--log requires a value"
      EXPLICIT_LOG_FILE="$2"
      shift 2
      ;;
    --log=*)
      EXPLICIT_LOG_FILE="${1#*=}"
      shift
      ;;
    --pid-file)
      [[ $# -ge 2 ]] || die "--pid-file requires a value"
      PID_FILE="$2"
      shift 2
      ;;
    --pid-file=*)
      PID_FILE="${1#*=}"
      shift
      ;;
    --storage-dir)
      [[ $# -ge 2 ]] || die "--storage-dir requires a value"
      EXPLICIT_STORAGE_PATH="$2"
      shift 2
      ;;
    --storage-dir=*)
      EXPLICIT_STORAGE_PATH="${1#*=}"
      shift
      ;;
    --storage-mode)
      [[ $# -ge 2 ]] || die "--storage-mode requires a value"
      HICACHE_STORAGE_MODE="$2"
      shift 2
      ;;
    --storage-mode=*)
      HICACHE_STORAGE_MODE="${1#*=}"
      shift
      ;;
    --kv-trace)
      [[ $# -ge 2 ]] || die "--kv-trace requires a value"
      KV_TRACE_PATH="$2"
      shift 2
      ;;
    --kv-trace=*)
      KV_TRACE_PATH="${1#*=}"
      shift
      ;;
    --kv-block-trace)
      [[ $# -ge 2 ]] || die "--kv-block-trace requires a value"
      KV_BLOCK_TRACE_PATH="$2"
      shift 2
      ;;
    --kv-block-trace=*)
      KV_BLOCK_TRACE_PATH="${1#*=}"
      shift
      ;;
    --no-kv-trace)
      KV_TRACE_PATH=""
      shift
      ;;
    --no-kv-block-trace)
      KV_BLOCK_TRACE_PATH=""
      shift
      ;;
    --foreground)
      FOREGROUND=1
      shift
      ;;
    --tail)
      TAIL_LOG=1
      shift
      ;;
    --wait)
      WAIT_SECONDS=900
      shift
      ;;
    --wait=*)
      WAIT_SECONDS="${1#*=}"
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      die "unknown argument: $1"
      ;;
  esac
done

case "$CARDS" in
  4)
    TP_SIZE=4
    PP_SIZE=1
    DEFAULT_CUDA_DEVICES="0,2,4,5"
    DEFAULT_HICACHE_SIZE_GB=80
    DEFAULT_STORAGE_MAX="2T"
    ;;
  8)
    TP_SIZE=4
    PP_SIZE=2
    DEFAULT_CUDA_DEVICES="0,1,2,3,4,5,6,7"
    DEFAULT_HICACHE_SIZE_GB=80
    DEFAULT_STORAGE_MAX="4T"
    ;;
  *)
    die "--cards must be 4 or 8"
    ;;
esac

CUDA_DEVICES="${CUDA_DEVICES:-$DEFAULT_CUDA_DEVICES}"
HICACHE_SIZE_GB="${EXPLICIT_HICACHE_SIZE:-$DEFAULT_HICACHE_SIZE_GB}"
HICACHE_STORAGE_MAX="${EXPLICIT_STORAGE_MAX:-$DEFAULT_STORAGE_MAX}"
FILE_STORAGE_PATH="${EXPLICIT_STORAGE_PATH:-$ROOT_DIR/hicache_file_storage_${CARDS}card_tp${TP_SIZE}_pp${PP_SIZE}}"
LOG_FILE="${EXPLICIT_LOG_FILE:-/tmp/sglang-glm47flash-${CARDS}card.log}"

if [[ "$FILE_STORAGE_PATH" != /* ]]; then
  FILE_STORAGE_PATH="$ROOT_DIR/$FILE_STORAGE_PATH"
fi

if [[ "$LOG_FILE" != /* ]]; then
  LOG_FILE="$ROOT_DIR/$LOG_FILE"
fi

if [[ -n "$KV_TRACE_PATH" && "$KV_TRACE_PATH" != /* ]]; then
  KV_TRACE_PATH="$ROOT_DIR/$KV_TRACE_PATH"
fi

if [[ -n "$KV_BLOCK_TRACE_PATH" && "$KV_BLOCK_TRACE_PATH" != /* ]]; then
  KV_BLOCK_TRACE_PATH="$ROOT_DIR/$KV_BLOCK_TRACE_PATH"
fi

case "$HICACHE_STORAGE_MODE" in
  file|none) ;;
  *) die "--storage-mode must be file or none" ;;
esac

[[ "$(device_count "$CUDA_DEVICES")" == "$CARDS" ]] || die "--gpus has $(device_count "$CUDA_DEVICES") devices, expected $CARDS"
[[ -d "$MODEL_DIR" ]] || die "model dir not found: $MODEL_DIR"

stop_server() {
  if [[ ! -f "$PID_FILE" ]]; then
    echo "no pid file: $PID_FILE"
    return 0
  fi

  local pid
  pid="$(cat "$PID_FILE")"
  if ! pid_is_alive "$pid"; then
    echo "stale pid file: $PID_FILE ($pid)"
    rm -f "$PID_FILE"
    return 0
  fi

  echo "stopping pid $pid"
  kill "$pid"
  for _ in $(seq 1 60); do
    if ! pid_is_alive "$pid"; then
      rm -f "$PID_FILE"
      echo "stopped"
      return 0
    fi
    sleep 1
  done

  die "pid $pid did not stop after 60s"
}

status_server() {
  if [[ -f "$PID_FILE" ]]; then
    local pid
    pid="$(cat "$PID_FILE")"
    if pid_is_alive "$pid"; then
      echo "pid_file=$PID_FILE"
      echo "pid=$pid"
      ps -fp "$pid"
    else
      echo "stale pid_file=$PID_FILE pid=$pid"
    fi
  else
    echo "pid_file=$PID_FILE missing"
  fi

  if curl --noproxy '*' -fsS "http://$HOST:$PORT/v1/models" >/dev/null 2>&1; then
    echo "api=http://$HOST:$PORT ready"
  else
    echo "api=http://$HOST:$PORT not ready"
  fi
}

if [[ "$ACTION" == "stop" ]]; then
  stop_server
  exit 0
fi

if [[ "$ACTION" == "status" ]]; then
  status_server
  exit 0
fi

if [[ "$ACTION" == "restart" && "$DRY_RUN" != "1" ]]; then
  stop_server
fi

if [[ "$ACTION" == "start" || "$ACTION" == "restart" ]]; then
  export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"
  export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
  export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
  export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
  export CUDA_VISIBLE_DEVICES="$CUDA_DEVICES"
  if [[ "$HICACHE_STORAGE_MODE" == "file" ]]; then
    export SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR="$FILE_STORAGE_PATH"
    export SGLANG_HICACHE_FILE_BACKEND_MAX_SIZE="$HICACHE_STORAGE_MAX"
  else
    unset SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR
    unset SGLANG_HICACHE_FILE_BACKEND_MAX_SIZE
  fi
  if [[ -n "$KV_TRACE_PATH" ]]; then
    export SGLANG_KV_TRACE_PATH="$KV_TRACE_PATH"
    export SGLANG_KV_TRACE_ENABLE=1
  else
    unset SGLANG_KV_TRACE_PATH
  fi
  if [[ -n "$KV_BLOCK_TRACE_PATH" ]]; then
    export SGLANG_KV_BLOCK_TRACE_PATH="$KV_BLOCK_TRACE_PATH"
    export SGLANG_KV_BLOCK_TRACE_ENABLE=1
  else
    unset SGLANG_KV_BLOCK_TRACE_PATH
  fi

  CMD=(
    python -m sglang.launch_server
    --model-path "$MODEL_DIR"
    --host "$HOST"
    --port "$PORT"
    --served-model-name "$SERVED_MODEL_NAME"
    --trust-remote-code
    --tp-size "$TP_SIZE"
    --pp-size "$PP_SIZE"
    --context-length "$CONTEXT_LENGTH"
    --max-total-tokens "$MAX_TOTAL_TOKENS"
    --max-running-requests "$MAX_RUNNING_REQUESTS"
    --max-prefill-tokens "$MAX_PREFILL_TOKENS"
    --chunked-prefill-size "$CHUNKED_PREFILL_SIZE"
    --mem-fraction-static "$MEM_FRACTION_STATIC"
    --enable-cache-report
    --enable-metrics
    --enable-hierarchical-cache
    --hicache-size "$HICACHE_SIZE_GB"
    --skip-server-warmup
    --admin-api-key "$ADMIN_API_KEY"
    --disable-cuda-graph
    --disable-custom-all-reduce
    --log-level "$LOG_LEVEL"
  )
  if [[ "$HICACHE_STORAGE_MODE" == "file" ]]; then
    HICACHE_STORAGE_BACKEND_EXTRA_CONFIG="{\"max_size\":\"$HICACHE_STORAGE_MAX\"}"
    CMD+=(
      --hicache-storage-backend file
      --hicache-storage-prefetch-policy wait_complete
      --hicache-storage-backend-extra-config "$HICACHE_STORAGE_BACKEND_EXTRA_CONFIG"
      --file-storage-path "$FILE_STORAGE_PATH"
    )
  fi

  echo "cards=$CARDS tp=$TP_SIZE pp=$PP_SIZE"
  echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
  echo "hicache_size_gb_per_worker=$HICACHE_SIZE_GB"
  echo "hicache_storage_mode=$HICACHE_STORAGE_MODE"
  echo "hicache_storage_max=$HICACHE_STORAGE_MAX"
  echo "file_storage_path=$FILE_STORAGE_PATH"
  echo "kv_trace_path=${KV_TRACE_PATH:-disabled}"
  echo "kv_block_trace_path=${KV_BLOCK_TRACE_PATH:-disabled}"
  echo "log_file=$LOG_FILE"
  echo "pid_file=$PID_FILE"

  if [[ "$DRY_RUN" == "1" ]]; then
    printf 'command='
    printf '%q ' "${CMD[@]}"
    printf '\n'
    exit 0
  fi

  if [[ -f "$PID_FILE" ]] && pid_is_alive "$(cat "$PID_FILE")"; then
    die "server already running with pid $(cat "$PID_FILE"); use restart or stop first"
  fi

  if port_is_open "$HOST" "$PORT"; then
    die "port $HOST:$PORT is already open; stop the existing service first"
  fi

  mkdir -p "$(dirname "$LOG_FILE")"
  if [[ "$HICACHE_STORAGE_MODE" == "file" ]]; then
    mkdir -p "$FILE_STORAGE_PATH"
  fi
  if [[ -n "$KV_TRACE_PATH" ]]; then
    mkdir -p "$(dirname "$KV_TRACE_PATH")"
  fi
  if [[ -n "$KV_BLOCK_TRACE_PATH" ]]; then
    mkdir -p "$(dirname "$KV_BLOCK_TRACE_PATH")"
  fi

  if [[ "$FOREGROUND" == "1" ]]; then
    exec "${CMD[@]}"
  fi

  if command -v setsid >/dev/null 2>&1; then
    setsid "${CMD[@]}" >"$LOG_FILE" 2>&1 </dev/null &
  else
    nohup "${CMD[@]}" >"$LOG_FILE" 2>&1 </dev/null &
  fi
  pid="$!"
  echo "$pid" >"$PID_FILE"
  echo "started pid=$pid"

  if [[ "$WAIT_SECONDS" != "0" ]]; then
    if ! wait_ready "http://$HOST:$PORT" "$pid" "$WAIT_SECONDS"; then
      echo "server did not become ready; recent log:" >&2
      tail -n 120 "$LOG_FILE" >&2 || true
      exit 1
    fi
  fi

  if [[ "$TAIL_LOG" == "1" ]]; then
    tail -f "$LOG_FILE"
  fi
fi
