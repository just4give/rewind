#!/bin/bash
# Starts the Rewind web app with the Qualcomm QNN libraries set up for the NPU/GPU detector.
# Used by rewind.sh (start / app / restart), scripts/restart_app.sh and the systemd unit.
#
# Why: the QNN libraries that come with onnxruntime-qnn (pip) must not mix with the older ones the Qualcomm PPA
# puts in /usr/lib, and they look for libcdsprpc.so while Ubuntu only ships libcdsprpc.so.1. So we build a
# private library folder (symlinks) inside the venv and put it first on the search path.
DIR="$(cd "$(dirname "$0")/.." && pwd)"
PY="$DIR/.venv/bin/python3"
QNN="$("$PY" -c 'import onnxruntime_qnn, os; print(os.path.dirname(onnxruntime_qnn.__file__))' 2>/dev/null)"
if [ -n "$QNN" ]; then
  LIB="$DIR/.venv/qnn-lib"
  mkdir -p "$LIB"
  for f in "$QNN"/*.so; do ln -sf "$f" "$LIB/"; done
  RPC=$(ls /usr/lib/aarch64-linux-gnu/libcdsprpc.so.1 2>/dev/null)
  [ -n "$RPC" ] && ln -sf "$RPC" "$LIB/libcdsprpc.so"
  export LD_LIBRARY_PATH="$LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  export ADSP_LIBRARY_PATH="$QNN"
fi
cd "$DIR"
exec "$PY" -m app.server
