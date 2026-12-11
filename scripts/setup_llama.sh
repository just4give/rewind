#!/usr/bin/env bash
# Build llama.cpp on the IQ-9075 EVK (Ubuntu 24.04, aarch64).
#   bash ~/rewind/scripts/setup_llama.sh cpu      # CPU build (Arm KleidiAI kernels) -> ~/llama.cpp/build-cpu
#   bash ~/rewind/scripts/setup_llama.sh opencl   # Adreno OpenCL build (experimental) -> ~/llama.cpp/build-opencl
set -euo pipefail
MODE="${1:-cpu}"
SRC="$HOME/llama.cpp"
JOBS="$(nproc)"

sudo apt-get update -qq
sudo apt-get install -y -qq git cmake ninja-build build-essential pkg-config >/dev/null

if [ ! -d "$SRC/.git" ]; then
  git clone --depth 1 https://github.com/ggml-org/llama.cpp "$SRC"
else
  git -C "$SRC" pull --ff-only || true
fi
echo "llama.cpp commit: $(git -C "$SRC" rev-parse --short HEAD)"

TARGETS="llama-server llama-mtmd-cli llama-bench"
case "$MODE" in
  cpu)
    cmake -S "$SRC" -B "$SRC/build-cpu" -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DGGML_NATIVE=ON -DGGML_CPU_KLEIDIAI=ON -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF
    cmake --build "$SRC/build-cpu" -j "$JOBS" --target $TARGETS
    BIN="$SRC/build-cpu/bin" ;;
  opencl)
    sudo apt-get install -y -qq ocl-icd-opencl-dev opencl-headers clinfo >/dev/null
    echo "--- OpenCL platforms seen by the ICD loader:"
    clinfo -l || true
    if ! clinfo -l 2>/dev/null | grep -qi adreno; then
      echo "WARNING: no Adreno OpenCL platform found. The build will work but llama.cpp will fall back to CPU."
      echo "         (Qualcomm's Adreno OpenCL driver/ICD may not be installed on this image.)"
    fi
    cmake -S "$SRC" -B "$SRC/build-opencl" -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DGGML_NATIVE=ON -DGGML_OPENCL=ON -DGGML_OPENCL_USE_ADRENO_KERNELS=ON -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF
    cmake --build "$SRC/build-opencl" -j "$JOBS" --target $TARGETS
    BIN="$SRC/build-opencl/bin" ;;
  *) echo "usage: $0 cpu|opencl"; exit 1 ;;
esac
echo "Built: $BIN"
"$BIN/llama-server" --version 2>&1 | head -3
