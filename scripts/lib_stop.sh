# Sourced by the other scripts: stop processes reliably (TERM, then KILL) and wait for ports to free up.
stop_proc() {   # stop_proc "<pkill -f pattern>"
  pkill -f "$1" 2>/dev/null || return 0
  for i in $(seq 1 20); do pgrep -f "$1" >/dev/null || return 0; sleep 0.5; done
  pkill -9 -f "$1" 2>/dev/null || true; sleep 1
}
wait_port_free() {   # wait_port_free 8080
  for i in $(seq 1 30); do ss -ltn "sport = :$1" | grep -q LISTEN || return 0; sleep 0.5; done
}
stop_app()   { stop_proc "[p]ython3 -m app.server"; wait_port_free 8000; }
stop_llama() { stop_proc "[l]lama-server"; wait_port_free 8080; }
