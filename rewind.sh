#!/usr/bin/env bash
# Rewind control script - one entry point for everything on the board.
#
#   ./rewind.sh start      start llama-server (7B by default) + the web app, wait until both are up
#   ./rewind.sh stop       stop both
#   ./rewind.sh restart    stop + start
#   ./rewind.sh app        restart only the web app (keeps the model loaded; use after code changes)
#   ./rewind.sh status     what's running, camera / detector / narrator state
#   ./rewind.sh logs       follow both logs (Ctrl-C to quit)
#   ./rewind.sh install    start Rewind automatically at boot (systemd; asks for the board password once)
#   ./rewind.sh uninstall  remove the boot services
#
# Options via environment:  MODEL=3b|7b  BUILD=cpu|opencl   e.g.  MODEL=3b ./rewind.sh restart
set -uo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"
source "$DIR/scripts/lib_stop.sh"
MODEL="${MODEL:-7b}"; BUILD="${BUILD:-cpu}"
LLAMA_LOG="$HOME/llama_server.log"; APP_LOG="$HOME/rewind_app.log"
llama_up() { curl -sf http://127.0.0.1:8080/health >/dev/null 2>&1; }
app_up()   { curl -sf http://127.0.0.1:8000/api/status >/dev/null 2>&1; }
# Restart the boot service without sudo: it runs as this user with Restart=on-failure, so a forced stop of its
# process makes systemd start it again (with the new code) within a few seconds.
reload_service() {
  local pid; pid=$(systemctl show -p MainPID --value rewind-app.service)
  if [ -z "$pid" ] || [ "$pid" = "0" ]; then echo "rewind-app service is not running"; return 1; fi
  kill -KILL "$pid" && echo "restarting the web app (boot service) ..." && sleep 15 && status
}
services_installed() { systemctl list-unit-files rewind-app.service >/dev/null 2>&1 && systemctl is-enabled rewind-app.service >/dev/null 2>&1; }

start_llama() {
  if llama_up; then echo "llama-server: already running"; return 0; fi
  echo "llama-server: starting ($MODEL, $BUILD) ..."
  MODEL=$MODEL BUILD=$BUILD nohup bash "$DIR/scripts/start_llama.sh" > "$LLAMA_LOG" 2>&1 &
  for i in $(seq 1 180); do llama_up && { echo "llama-server: ready (${i}s)"; return 0; }; sleep 1; done
  echo "llama-server: FAILED to start, last lines of $LLAMA_LOG:"; tail -c 2000 "$LLAMA_LOG" | tr '\r' '\n' | tail -15; return 1
}
start_app() {
  stop_proc "[c]amera_check.py"          # only one process can own the camera
  stop_app
  echo "web app: starting ..."
  nohup bash "$DIR/scripts/run_app.sh" > "$APP_LOG" 2>&1 &
  for i in $(seq 1 30); do app_up && { echo "web app: ready -> http://$(hostname).local:8000/"; return 0; }; sleep 1; done
  echo "web app: FAILED to start, see $APP_LOG:"; tail -20 "$APP_LOG"; return 1
}
STATUS_PY='
import json, os, sys
s = json.load(sys.stdin); c, n, w = s["camera"], s["narrator"], s.get("watcher") or {}
print("web app:      running  http://%s.local:8000/" % os.environ["HOST"])
print("  camera      %s fps  %s  %s" % (c["fps"], c["device"], c["error"] or ""))
print("  detector    %s fps, %s ms/frame" % (w.get("fps", "off"), w.get("detector_ms", "-")))
print("  narrator    %s, last caption %s s" % ("paused" if n["paused"] else n["state"], n["last_latency_s"]))
'
status() {
  if llama_up; then
    m=$(curl -s http://127.0.0.1:8080/props | python3 -c 'import json,sys; print(json.load(sys.stdin)["model_path"].split("/")[-1])' 2>/dev/null)
    echo "llama-server: running ($m)"
  else echo "llama-server: not running"; fi
  if app_up; then
    curl -s http://127.0.0.1:8000/api/status | HOST="$(hostname)" python3 -c "$STATUS_PY"
  else echo "web app:      not running"; fi
  services_installed && echo "autostart:    on (systemd: rewind-llama, rewind-app)" || echo "autostart:    off  (./rewind.sh install to enable)"
}

case "${1:-}" in
  start)
    if services_installed; then sudo systemctl start rewind-llama rewind-app && sleep 2 && status; exit; fi
    start_llama && start_app ;;
  stop)
    if services_installed; then sudo systemctl stop rewind-app rewind-llama; fi
    stop_app; stop_llama; echo "stopped" ;;
  restart)
    if services_installed; then sudo systemctl restart rewind-llama && sudo systemctl restart rewind-app && sleep 2 && status; exit; fi
    stop_app; stop_llama; start_llama && start_app ;;
  app)
    if services_installed; then reload_service; exit; fi
    start_app ;;
  status) status ;;
  logs)   tail -F "$APP_LOG" "$LLAMA_LOG" ;;
  install)
    U="$(whoami)"
    echo "Installing boot services for user $U (sudo will ask for the board password) ..."
    sudo tee /etc/systemd/system/rewind-llama.service >/dev/null <<UNIT
[Unit]
Description=Rewind - llama-server (vision-language model)
After=network-online.target
Wants=network-online.target

[Service]
User=$U
Environment=MODEL=$MODEL BUILD=$BUILD
ExecStart=/bin/bash $DIR/scripts/start_llama.sh
StandardOutput=append:$LLAMA_LOG
StandardError=append:$LLAMA_LOG
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
UNIT
    sudo tee /etc/systemd/system/rewind-app.service >/dev/null <<UNIT
[Unit]
Description=Rewind - web app (camera, watcher, narrator)
After=rewind-llama.service
Wants=rewind-llama.service

[Service]
User=$U
WorkingDirectory=$DIR
ExecStart=/bin/bash $DIR/scripts/run_app.sh
StandardOutput=append:$APP_LOG
StandardError=append:$APP_LOG
Restart=on-failure
RestartSec=5
TimeoutStopSec=10

[Install]
WantedBy=multi-user.target
UNIT
    stop_app; stop_llama                      # hand over from any manually started copies
    sudo systemctl daemon-reload
    sudo systemctl enable --now rewind-llama rewind-app
    echo "waiting for the model to load ..."; for i in $(seq 1 180); do app_up && llama_up && break; sleep 1; done
    status ;;
  uninstall)
    sudo systemctl disable --now rewind-app rewind-llama 2>/dev/null
    sudo rm -f /etc/systemd/system/rewind-app.service /etc/systemd/system/rewind-llama.service
    sudo systemctl daemon-reload; echo "boot services removed" ;;
  *) sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'; exit 1 ;;
esac
