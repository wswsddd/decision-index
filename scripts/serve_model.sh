#!/usr/bin/env bash
# Run one BF16 Senova-4B-v5 replica and its System One HTTP frontend.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
MODEL_PATH=${1:-$ROOT/../model}
[[ -f "$MODEL_PATH/config.json" ]] || { echo "Missing model config" >&2; exit 1; }
MODEL_PATH=$(cd -- "$MODEL_PATH" && pwd)
PYTHON=${PYTHON:-python}
SGLANG_PYTHON=${SGLANG_PYTHON:-$ROOT/.venv-sglang/bin/python}
command -v "$PYTHON" >/dev/null
command -v "$SGLANG_PYTHON" >/dev/null
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy || true
export no_proxy=localhost,127.0.0.1,::1 NO_PROXY=localhost,127.0.0.1,::1
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
[[ "$CUDA_VISIBLE_DEVICES" != *,* && -n "$CUDA_VISIBLE_DEVICES" && "$CUDA_VISIBLE_DEVICES" != -1 ]] || {
  echo "Select exactly one GPU with CUDA_VISIBLE_DEVICES (default: 0)" >&2
  exit 2
}
export TOKENIZERS_PARALLELISM=false
export NCCL_IB_DISABLE=1
BACKEND_PORT=${SGLANG_PORT:-8000}
cd "$ROOT"

"$SGLANG_PYTHON" -m sglang.launch_server \
  --model-path "$MODEL_PATH" --served-model-name Senova-4B-v5 \
  --host 127.0.0.1 --port "$BACKEND_PORT" --dtype bfloat16 \
  --tp-size 1 --dp-size 1 --mem-fraction-static 0.85 --max-running-requests 64 \
  --reasoning-parser qwen3 &
backend_pid=$!
frontend_pid=''
cleanup() {
  kill "$backend_pid" ${frontend_pid:+"$frontend_pid"} 2>/dev/null || true
  wait "$backend_pid" ${frontend_pid:+"$frontend_pid"} 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

"$PYTHON" -m decision_index.systemone_server \
  --tokenizer "$MODEL_PATH" --model Senova-4B-v5 \
  --base-url "http://127.0.0.1:$BACKEND_PORT/v1" \
  --host 127.0.0.1 --port "${PORT:-8008}" &
frontend_pid=$!
wait -n "$backend_pid" "$frontend_pid"
