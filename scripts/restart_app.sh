#!/usr/bin/env bash
# Restart only the Rewind web app (leaves llama-server running).
cd ~/rewind
source ~/rewind/scripts/lib_stop.sh
stop_app
nohup bash scripts/run_app.sh > ~/rewind_app.log 2>&1 &
sleep 4
cat ~/rewind_app.log
curl -s http://127.0.0.1:8000/api/status; echo
