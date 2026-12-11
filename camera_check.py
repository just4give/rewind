#!/usr/bin/env python3
"""
Rewind - camera check: live MJPEG stream + performance stats in the browser.

Run on the IQ-9075 EVK:
    cd ~/rewind && .venv/bin/python3 camera_check.py
Open on the Mac:
    http://rewind.local:8000/

What it shows
  - live video (left), stats panel (right), refreshed every second
  - camera fps actually delivered, frame size, bandwidth, capture jitter, dropped/failed reads
  - board CPU % (all cores + per-core max), this process's CPU %, RAM, hottest thermal zone
  - controls: resolution, fps, and mode:
      passthrough  camera's own MJPEG frames sent as-is (no decode) - lowest CPU, what you'd record
      decode       decode every frame to pixels and re-encode - the cost the detection pipeline will pay
  - /snapshot.jpg saves a still, /stats is the raw JSON

Camera selection: first USB camera in /dev/v4l/by-id (index0), override with CAMERA_DEVICE=/dev/videoN.
Requires: opencv-python-headless (pip, inside the venv).
"""

import glob
import json
import os
import socket
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

HOST, PORT = "0.0.0.0", int(os.environ.get("PORT", "8000"))
BOUNDARY = "frame"
MODES = ["640x480", "1280x720", "1920x1080", "2592x1944"]
FPS_CHOICES = [5, 15, 30]
JPEG_QUALITY = 85


def find_camera():
    dev = os.environ.get("CAMERA_DEVICE")
    if dev:
        return dev
    hits = sorted(glob.glob("/dev/v4l/by-id/usb-*-video-index0"))
    return os.path.realpath(hits[0]) if hits else "/dev/video0"


def fourcc_str(v):
    v = int(v)
    return "".join(chr((v >> (8 * i)) & 0xFF) for i in range(4))


# ---------------------------------------------------------------- system stats
class SysStats:
    def __init__(self):
        self.prev_total = None
        self.prev_cores = None
        self.prev_proc = None
        self.prev_t = None
        self.clk = os.sysconf("SC_CLK_TCK")
        self.ncpu = os.cpu_count() or 1

    @staticmethod
    def _cpu_lines():
        with open("/proc/stat") as f:
            return [l.split() for l in f if l.startswith("cpu")]

    @staticmethod
    def _busy_idle(fields):
        vals = list(map(int, fields[1:]))
        idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
        return sum(vals) - idle, sum(vals)

    def sample(self):
        lines = self._cpu_lines()
        total = self._busy_idle(lines[0])
        cores = [self._busy_idle(l) for l in lines[1:]]
        with open(f"/proc/{os.getpid()}/stat") as f:
            parts = f.read().rsplit(")", 1)[1].split()
        proc_ticks = int(parts[11]) + int(parts[12])          # utime + stime
        now = time.time()
        out = {}
        if self.prev_total:
            db, dt = total[0] - self.prev_total[0], total[1] - self.prev_total[1]
            out["cpu_total_pct"] = round(100 * db / dt, 1) if dt else 0
            per = []
            for (b, t), (pb, pt) in zip(cores, self.prev_cores):
                per.append(round(100 * (b - pb) / (t - pt), 1) if t - pt else 0)
            out["cpu_per_core_pct"] = per
            wall = now - self.prev_t
            out["proc_cpu_pct"] = round(100 * (proc_ticks - self.prev_proc) / self.clk / wall, 1) if wall else 0
        self.prev_total, self.prev_cores, self.prev_proc, self.prev_t = total, cores, proc_ticks, now

        mem = {}
        with open("/proc/meminfo") as f:
            for l in f:
                k, v = l.split(":")
                mem[k] = int(v.split()[0])
        out["mem_used_gb"] = round((mem["MemTotal"] - mem["MemAvailable"]) / 1048576, 2)
        out["mem_total_gb"] = round(mem["MemTotal"] / 1048576, 1)
        with open(f"/proc/{os.getpid()}/status") as f:
            for l in f:
                if l.startswith("VmRSS"):
                    out["proc_rss_mb"] = round(int(l.split()[1]) / 1024, 1)

        temps = []
        for z in glob.glob("/sys/class/thermal/thermal_zone*"):
            try:
                with open(z + "/temp") as f:
                    t = int(f.read().strip()) / 1000
                with open(z + "/type") as f:
                    temps.append((t, f.read().strip()))
            except (OSError, ValueError):
                pass
        if temps:
            t, name = max(temps)
            out["temp_max_c"], out["temp_max_zone"] = round(t, 1), name
        out["load_avg"] = [round(x, 2) for x in os.getloadavg()]
        return out


# ---------------------------------------------------------------- camera
class Camera:
    def __init__(self, device):
        self.device = device
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)
        self.latest = None          # JPEG bytes
        self.seq = 0
        self.mode = "1280x720"
        self.fps = 30
        self.decode = False
        self.reopen = threading.Event()
        self.running = True
        self.cap = None
        self.stats = {}
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def configure(self, mode=None, fps=None, decode=None):
        with self.lock:
            if mode in MODES:
                self.mode = mode
            if fps in FPS_CHOICES:
                self.fps = fps
            if decode is not None:
                self.decode = decode
        self.reopen.set()

    def _open(self):
        if self.cap is not None:
            self.cap.release()
        w, h = map(int, self.mode.split("x"))
        cap = cv2.VideoCapture(self.device, cv2.CAP_V4L2)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open {self.device}. Is another app (camera_server/app.py) using it?")
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))   # MJPG first, then size/fps
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)    # hand us the raw MJPEG bytes; decode mode decodes them itself (so it is timed)
        self.cap = cap
        self.actual = {
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps_requested": self.fps,
            "fps_driver": round(cap.get(cv2.CAP_PROP_FPS), 2),
            "fourcc": fourcc_str(cap.get(cv2.CAP_PROP_FOURCC)),
        }

    def _loop(self):
        times, sizes, proc_ms = deque(maxlen=90), deque(maxlen=90), deque(maxlen=90)
        fails = 0
        frames = 0
        raw_ok = None
        enc = [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
        while self.running:
            if self.cap is None or self.reopen.is_set():
                self.reopen.clear()
                try:
                    self._open()
                except RuntimeError as e:
                    self.stats = {"error": str(e)}
                    time.sleep(1)
                    continue
                times.clear(); sizes.clear(); proc_ms.clear(); fails = 0; frames = 0; raw_ok = None
            ok, frame = self.cap.read()
            t_read = time.time()
            if not ok or frame is None:
                fails += 1
                time.sleep(0.02)
                continue
            t0 = time.perf_counter()
            raw = frame.ndim == 1 or (frame.ndim == 2 and frame.shape[0] == 1)
            raw_ok = raw
            if raw and not self.decode:
                jpeg = frame.tobytes()                     # camera's own MJPEG, untouched
            else:
                img = cv2.imdecode(frame.reshape(-1), cv2.IMREAD_COLOR) if raw else frame   # MJPEG -> pixels
                if img is None:
                    fails += 1
                    continue
                ok, buf = cv2.imencode(".jpg", img, enc)    # pixels -> JPEG (stand-in for the work a detector adds)
                if not ok:
                    continue
                jpeg = buf.tobytes()
            proc_ms.append((time.perf_counter() - t0) * 1000)
            frames += 1
            times.append(t_read)
            sizes.append(len(jpeg))
            with self.cond:
                self.latest = jpeg
                self.seq += 1
                self.cond.notify_all()
            if frames % 10 == 0 and len(times) > 2:
                span = times[-1] - times[0]
                gaps = np.diff(np.array(times)) * 1000
                fps = (len(times) - 1) / span if span else 0
                self.stats = {
                    "device": self.device,
                    **self.actual,
                    "mode_selected": self.mode,
                    "pipeline": ("decode + re-encode" if self.decode else "passthrough (raw MJPEG)") if raw_ok else "backend returned pixels (re-encoding)",
                    "fps_measured": round(fps, 1),
                    "frame_kb_avg": round(sum(sizes) / len(sizes) / 1024, 1),
                    "bandwidth_mbps": round(sum(sizes) * 8 / span / 1e6, 1) if span else 0,
                    "gap_ms_avg": round(float(gaps.mean()), 1),
                    "gap_ms_max": round(float(gaps.max()), 1),
                    "proc_ms_avg": round(sum(proc_ms) / len(proc_ms), 2),
                    "frames": frames,
                    "read_failures": fails,
                }

    def wait_frame(self, last_seq, timeout=2.0):
        with self.cond:
            self.cond.wait_for(lambda: self.seq != last_seq, timeout=timeout)
            return self.seq, self.latest

    def stop(self):
        self.running = False
        self.thread.join(timeout=2)
        if self.cap is not None:
            self.cap.release()


camera = None
sysstats = SysStats()
clients = {"count": 0}
clients_lock = threading.Lock()

PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>Rewind - camera check</title>
<link href="https://fonts.googleapis.com/css2?family=Lato:wght@400;700&display=swap" rel="stylesheet">
<style>
 :root { --bg:#0f1115; --panel:#181b22; --line:#2a2f3a; --text:#e8eaf0; --dim:#9aa3b2; --ok:#4cc38a; --warn:#f0b24a; --bad:#ef6464; }
 * { box-sizing:border-box; }
 body { margin:0; background:var(--bg); color:var(--text); font-family:Lato, sans-serif; }
 header { padding:14px 22px; border-bottom:1px solid var(--line); display:flex; gap:18px; align-items:center; flex-wrap:wrap; }
 header h1 { font-size:18px; margin:0 12px 0 0; font-weight:700; }
 select, button { background:var(--panel); color:var(--text); border:1px solid var(--line); border-radius:6px; padding:6px 10px; font-family:inherit; font-size:14px; }
 button { cursor:pointer; } button:hover { border-color:#4a5263; }
 label { color:var(--dim); font-size:13px; margin-right:4px; }
 main { display:grid; grid-template-columns: minmax(0,1fr) 340px; gap:18px; padding:18px 22px; }
 .video { background:#000; border:1px solid var(--line); border-radius:8px; overflow:hidden; display:flex; align-items:center; justify-content:center; min-height:300px; }
 .video img { width:100%; height:auto; display:block; }
 .panel { background:var(--panel); border:1px solid var(--line); border-radius:8px; padding:14px 16px; font-size:14px; }
 .panel h2 { font-size:12px; letter-spacing:.08em; text-transform:uppercase; color:var(--dim); margin:14px 0 6px; font-weight:700; }
 .panel h2:first-child { margin-top:0; }
 .row { display:flex; justify-content:space-between; padding:3px 0; border-bottom:1px dashed #23272f; }
 .row span:last-child { font-variant-numeric: tabular-nums; font-weight:700; }
 .big { font-size:34px; font-weight:700; }
 .ok { color:var(--ok); } .warn { color:var(--warn); } .bad { color:var(--bad); }
 .cores { display:grid; grid-template-columns:repeat(8,1fr); gap:4px; margin-top:6px; }
 .core { height:44px; background:#11141a; border-radius:3px; position:relative; overflow:hidden; }
 .core i { position:absolute; bottom:0; left:0; right:0; background:var(--ok); }
 .err { color:var(--bad); font-weight:700; }
 small { color:var(--dim); }
 @media (max-width: 900px) { main { grid-template-columns:1fr; } }
</style></head>
<body>
<header>
  <h1>Rewind &middot; camera check</h1>
  <div><label>Resolution</label><select id="mode"></select></div>
  <div><label>FPS</label><select id="fps"></select></div>
  <div><label>Pipeline</label><select id="decode"><option value="0">passthrough (no decode)</option><option value="1">decode + re-encode</option></select></div>
  <button onclick="apply()">Apply</button>
  <button onclick="window.open('/snapshot.jpg','_blank')">Snapshot</button>
  <small id="host"></small>
</header>
<main>
  <div class="video"><img id="v" src="/stream" alt="live camera"></div>
  <div class="panel">
    <div id="error" class="err"></div>
    <h2>Camera</h2>
    <div><span class="big" id="fps_measured">-</span> <small>fps delivered</small></div>
    <div class="row"><span>Format</span><span id="fmt">-</span></div>
    <div class="row"><span>Driver fps</span><span id="fps_driver">-</span></div>
    <div class="row"><span>Pipeline</span><span id="pipeline">-</span></div>
    <div class="row"><span>Frame size</span><span id="frame_kb">-</span></div>
    <div class="row"><span>Bandwidth</span><span id="bw">-</span></div>
    <div class="row"><span>Frame gap avg / max</span><span id="gap">-</span></div>
    <div class="row"><span>Per-frame work</span><span id="proc">-</span></div>
    <div class="row"><span>Read failures</span><span id="fails">-</span></div>
    <div class="row"><span>Viewers</span><span id="viewers">-</span></div>
    <h2>Board</h2>
    <div class="row"><span>CPU (all 8 cores)</span><span id="cpu">-</span></div>
    <div class="row"><span>This app</span><span id="pcpu">-</span></div>
    <div class="row"><span>RAM</span><span id="mem">-</span></div>
    <div class="row"><span>Hottest zone</span><span id="temp">-</span></div>
    <div class="row"><span>Load avg</span><span id="load">-</span></div>
    <div class="cores" id="cores"></div>
    <h2>Device</h2>
    <div class="row"><span>Camera</span><span id="dev">-</span></div>
  </div>
</main>
<script>
const MODES = %MODES%, FPS = %FPS%;
const $ = id => document.getElementById(id);
MODES.forEach(m => $('mode').add(new Option(m, m)));
FPS.forEach(f => $('fps').add(new Option(f, f)));
$('host').textContent = location.host;
let first = true;
function cls(v, good, ok) { return v >= good ? 'ok' : v >= ok ? 'warn' : 'bad'; }
async function apply() {
  const q = new URLSearchParams({mode:$('mode').value, fps:$('fps').value, decode:$('decode').value});
  await fetch('/config?' + q);
  setTimeout(() => { $('v').src = '/stream?' + Date.now(); }, 600);
}
async function tick() {
  try {
    const s = await (await fetch('/stats')).json();
    const c = s.camera || {}, b = s.board || {};
    $('error').textContent = c.error || '';
    if (first && c.mode_selected) { $('mode').value = c.mode_selected; $('fps').value = c.fps_requested; $('decode').value = s.decode ? 1 : 0; first = false; }
    const f = c.fps_measured ?? 0;
    $('fps_measured').textContent = f; $('fps_measured').className = 'big ' + cls(f, (c.fps_requested||30)*0.9, (c.fps_requested||30)*0.6);
    $('fmt').textContent = c.width ? `${c.fourcc} ${c.width}×${c.height}` : '-';
    $('fps_driver').textContent = c.fps_driver ?? '-';
    $('pipeline').textContent = c.pipeline ?? '-';
    $('frame_kb').textContent = c.frame_kb_avg != null ? c.frame_kb_avg + ' KB' : '-';
    $('bw').textContent = c.bandwidth_mbps != null ? c.bandwidth_mbps + ' Mbit/s' : '-';
    $('gap').textContent = c.gap_ms_avg != null ? `${c.gap_ms_avg} / ${c.gap_ms_max} ms` : '-';
    $('proc').textContent = c.proc_ms_avg != null ? c.proc_ms_avg + ' ms' : '-';
    $('fails').textContent = c.read_failures ?? '-';
    $('viewers').textContent = s.viewers;
    $('cpu').textContent = b.cpu_total_pct != null ? b.cpu_total_pct + ' %' : '-';
    $('pcpu').textContent = b.proc_cpu_pct != null ? `${b.proc_cpu_pct} % of one core · ${b.proc_rss_mb} MB` : '-';
    $('mem').textContent = b.mem_used_gb != null ? `${b.mem_used_gb} / ${b.mem_total_gb} GB` : '-';
    $('temp').textContent = b.temp_max_c != null ? `${b.temp_max_c} °C (${b.temp_max_zone})` : '-';
    $('load').textContent = (b.load_avg || []).join('  ');
    $('dev').textContent = c.device ?? '-';
    const per = b.cpu_per_core_pct || [];
    $('cores').innerHTML = per.map(p => `<div class="core" title="${p}%"><i style="height:${Math.min(100,p)}%;background:${p>85?'var(--bad)':p>60?'var(--warn)':'var(--ok)'}"></i></div>`).join('');
  } catch (e) { $('error').textContent = 'stats unavailable: ' + e; }
}
setInterval(tick, 1000); tick();
</script>
</body></html>
"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send(self, code, ctype, body):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url = urlparse(self.path)
        if url.path in ("/", "/index.html"):
            page = PAGE.replace("%MODES%", json.dumps(MODES)).replace("%FPS%", json.dumps(FPS_CHOICES))
            self._send(200, "text/html; charset=utf-8", page.encode())
        elif url.path == "/stats":
            body = json.dumps({"camera": camera.stats, "decode": camera.decode,
                               "board": sysstats.sample(), "viewers": clients["count"]}).encode()
            self._send(200, "application/json", body)
        elif url.path == "/config":
            q = parse_qs(url.query)
            mode = q.get("mode", [None])[0]
            fps = int(q["fps"][0]) if "fps" in q else None
            decode = (q["decode"][0] == "1") if "decode" in q else None
            camera.configure(mode, fps, decode)
            self._send(200, "application/json", b'{"ok":true}')
        elif url.path == "/snapshot.jpg":
            _, jpeg = camera.wait_frame(-1)
            if jpeg:
                self._send(200, "image/jpeg", jpeg)
            else:
                self._send(503, "text/plain", b"no frame yet")
        elif url.path == "/stream":
            self.send_response(200)
            self.send_header("Content-Type", f"multipart/x-mixed-replace; boundary={BOUNDARY}")
            self.send_header("Cache-Control", "no-cache, private")
            self.end_headers()
            with clients_lock:
                clients["count"] += 1
            seq = -1
            try:
                while True:
                    seq, jpeg = camera.wait_frame(seq)   # sends each new frame once, as soon as it arrives
                    if not jpeg:
                        continue
                    self.wfile.write(f"--{BOUNDARY}\r\nContent-Type: image/jpeg\r\nContent-Length: {len(jpeg)}\r\n\r\n".encode())
                    self.wfile.write(jpeg)
                    self.wfile.write(b"\r\n")
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                with clients_lock:
                    clients["count"] -= 1
        else:
            self._send(404, "text/plain", b"not found")


def main():
    global camera
    dev = find_camera()
    print(f"Camera: {dev}")
    camera = Camera(dev)
    sysstats.sample()
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    server.daemon_threads = True
    print(f"Open on your Mac: http://{socket.gethostname()}.local:{PORT}/   (Ctrl-C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        camera.stop()
        server.server_close()


if __name__ == "__main__":
    main()
