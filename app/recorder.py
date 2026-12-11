"""Event clips: Rewind does NOT record continuously. It keeps the last PREROLL_S seconds of camera frames
in memory; when the watcher reports activity, it writes those frames plus everything until POSTROLL_S after
the activity ends into an H.264 MP4 (libx264, cheap at this resolution). Every trigger event is linked to
the clip that covers it, so any claim ("a person came in at 16:37") can be checked against real video."""
import subprocess
import threading
import time
from collections import deque
from datetime import datetime

from . import config, db


class Recorder:
    def __init__(self, camera):
        self.camera = camera
        self.buf = deque()                 # (ts, jpeg) for the pre-roll
        self.lock = threading.Lock()
        self.proc = None                   # running ffmpeg
        self.clip = None                   # dict of the clip being written
        self.stop_at = 0.0
        threading.Thread(target=self._loop, daemon=True, name="recorder").start()
        threading.Thread(target=self._janitor, daemon=True, name="clip-retention").start()

    # ---------------------------------------------------------------- called by the watcher
    def activity(self, ts):
        """Something is happening at ts: start a clip (with pre-roll) or keep the current one going."""
        with self.lock:
            self.stop_at = max(self.stop_at, ts + config.POSTROLL_S)
            if self.proc is None:
                self._start(ts)

    def clip_for(self, ts):
        """Clip covering ts (finished or still recording), else None."""
        with self.lock:
            if self.clip and self.clip["ts_start"] <= ts:
                return self.clip
        return db.clip_covering(ts)

    # ---------------------------------------------------------------- internals
    def _start(self, ts):
        fps = max(5, min(30, round(self.camera.fps or 12)))
        start = ts - config.PREROLL_S
        d = datetime.fromtimestamp(start)
        path = config.CLIPS_DIR / d.strftime("%Y%m%d") / (d.strftime("%H%M%S") + ".mp4")
        path.parent.mkdir(parents=True, exist_ok=True)
        self.proc = subprocess.Popen(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "mjpeg", "-framerate", str(fps), "-i", "pipe:0",
             "-c:v", "libx264", "-preset", "veryfast", "-crf", str(config.CLIP_CRF), "-pix_fmt", "yuv420p",
             "-movflags", "+faststart", str(path)],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        pre = [f for f in self.buf if f[0] >= start]
        self.clip = db.add_clip(path, pre[0][0] if pre else ts, fps)
        self.clip["frames"] = 0
        for f in pre:
            self._write(f)

    def _write(self, frame):
        try:
            self.proc.stdin.write(frame[1])
            self.clip["frames"] += 1
            self.clip["ts_end"] = frame[0]
        except (BrokenPipeError, OSError):
            pass

    def _finish(self):
        proc, clip = self.proc, self.clip
        self.proc = None
        try:
            proc.stdin.close()
        except OSError:
            pass
        threading.Thread(target=lambda: (proc.wait(), db.finish_clip(clip["id"], clip["ts_end"], clip["frames"])),
                         daemon=True).start()
        self.clip = None
        self.stop_at = 0.0

    def _loop(self):
        seq = -1
        while True:
            seq, item = self.camera.wait_frame(seq, timeout=2.0)
            now = time.time()
            with self.lock:
                if item:
                    self.buf.append(item)
                    while self.buf and self.buf[0][0] < item[0] - config.PREROLL_S - 1:
                        self.buf.popleft()
                    if self.proc is not None:
                        self._write(item)
                if self.proc is not None and (now > self.stop_at or now - self.clip["ts_start"] > config.CLIP_MAX_S):
                    long_running = now <= self.stop_at
                    self._finish()
                    if long_running:            # still active after CLIP_MAX_S: continue in a new clip
                        self.stop_at = now + config.POSTROLL_S
                        self._start(now + config.PREROLL_S)

    def _janitor(self):
        while True:
            cutoff = time.time() - config.CLIP_RETENTION_DAYS * 86400
            for f in config.CLIPS_DIR.glob("*/*.mp4"):
                try:
                    if f.stat().st_mtime < cutoff:
                        f.unlink()
                except OSError:
                    pass
            time.sleep(3600)
