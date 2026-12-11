#!/usr/bin/env bash
# Benchmark a model on live camera frames: stops the Rewind app (it owns the camera), restarts llama-server
# with MODEL/BUILD, runs bench/bench_vlm.py in the background. Log: ~/bench_<label>.log
#   MODEL=7b bash ~/rewind/scripts/bench_model.sh            (label defaults to <model>-<build>)
set -euo pipefail
MODEL="${MODEL:-3b}"; BUILD="${BUILD:-cpu}"; LABEL="${LABEL:-$MODEL-$BUILD}"
cd ~/rewind
source ~/rewind/scripts/lib_stop.sh
stop_app
stop_llama
MODEL=$MODEL BUILD=$BUILD nohup bash scripts/start_llama.sh > ~/llama_server.log 2>&1 &
for i in $(seq 1 180); do curl -sf http://127.0.0.1:8080/health >/dev/null && break; sleep 1; done
curl -sf http://127.0.0.1:8080/health >/dev/null || { echo "llama-server did not start"; tail -20 ~/llama_server.log; exit 1; }
echo "llama-server ready ($MODEL, $BUILD) after ${i}s"
nohup .venv/bin/python3 -u bench/bench_vlm.py --label "$LABEL" ${BENCH_ARGS:-} > ~/bench_$LABEL.log 2>&1 &
echo "benchmark started: ~/bench_$LABEL.log"
