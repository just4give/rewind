#!/usr/bin/env bash
# Run llama-server for Rewind on 127.0.0.1:8080 (OpenAI-compatible /v1/chat/completions).
#   MODEL=3b|7b  BUILD=cpu|opencl  bash ~/rewind/scripts/start_llama.sh
# Background:  nohup bash ~/rewind/scripts/start_llama.sh > ~/llama_server.log 2>&1 &
set -euo pipefail
MODEL="${MODEL:-7b}"; BUILD="${BUILD:-cpu}"
BIN="$HOME/llama.cpp/build-$BUILD/bin"
case "$MODEL" in
  3b) D="$HOME/models/Qwen2.5-VL-3B-Instruct-GGUF"; M="$D/Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf"; P="$D/mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf" ;;
  7b) D="$HOME/models/Qwen2.5-VL-7B-Instruct-GGUF"; M="$D/Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf"; P="$D/mmproj-Qwen2.5-VL-7B-Instruct-Q8_0.gguf" ;;
  *) echo "MODEL must be 3b or 7b"; exit 1 ;;
esac
GPU_ARGS=()
[ "$BUILD" = "opencl" ] && GPU_ARGS=(-ngl 99)
exec "$BIN/llama-server" -m "$M" --mmproj "$P" --host 127.0.0.1 --port "${PORT:-8080}" \
  -c "${CTX:-8192}" -t "${THREADS:-8}" "${GPU_ARGS[@]}" --no-webui --metrics
