#!/usr/bin/env bash
# Download Qwen2.5-VL GGUF files (LLM Q4_K_M + vision projector Q8_0) into ~/models/<name>/ with curl (resumable).
#   bash ~/rewind/scripts/get_models.sh 3b | 7b | all
set -euo pipefail
dl() {   # repo file
  local dir="$HOME/models/$(basename "$1")"; mkdir -p "$dir"
  echo "=== $2"
  # resume on failure; abort and resume if the transfer stalls (<10 KB/s for 30 s) - Wi-Fi drops happen
  for i in $(seq 1 30); do
    curl -fL -sS --speed-limit 10000 --speed-time 30 -C - -o "$dir/$2" "https://huggingface.co/$1/resolve/main/$2" && return 0
    echo "  retry $i ($(du -h "$dir/$2" 2>/dev/null | cut -f1) so far)"; sleep 5
  done; echo "FAILED: $2"; return 1
}
get3b() { dl ggml-org/Qwen2.5-VL-3B-Instruct-GGUF Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf
          dl ggml-org/Qwen2.5-VL-3B-Instruct-GGUF mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf; }
get7b() { dl ggml-org/Qwen2.5-VL-7B-Instruct-GGUF Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf
          dl ggml-org/Qwen2.5-VL-7B-Instruct-GGUF mmproj-Qwen2.5-VL-7B-Instruct-Q8_0.gguf; }
case "${1:-3b}" in 3b) get3b ;; 7b) get7b ;; all) get3b; get7b ;; *) echo "usage: $0 3b|7b|all"; exit 1 ;; esac
du -sh "$HOME"/models/* 2>/dev/null
