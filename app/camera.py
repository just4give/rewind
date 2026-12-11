"""Camera capture: one thread owns the camera, keeps the latest MJPEG frame for the live stream,
and writes JPEGs to the frame store at STORE_FPS. Frames are kept as the camera's own JPEG bytes
(no decode) unless something asks for pixels."""
import glob
import os
import shutil
import threading
import time
from collections import deque
from datetime import datetime

import cv2
import numpy as np

from . import config


def find_camera():
    if config.CAMERA_DEVICE:
        return config.CAMERA_DEVICE
    hits = sorted(glob.glob("/dev/v4l/by-id/usb-*-video-index0"))
    return os.path.realpath(hits[0]) if hits else "/dev/video0"


def frame_path(ts):
    """Frame store path for a timestamp: frames/YYYYMMDD/HH/HHMMSS_mmm.jpg"""
    d = datetime.fromtimestamp(ts)
    return config.FRAMES_DIR / d.strftime("%Y%m%d") / d.strftime("%H") / (d.strftime("%H%M%S_") + f"{int(ts * 1000) % 1000:03d}.jpg")


def disk_free_gb():
    return shutil.disk_usage(config.DATA_DIR).free / 1e9


def free_up_disk():
    """Keep at least MIN_FREE_GB free: delete the oldest hour of frames, then the oldest clips."""
    hours = sorted(config.FRAMES_DIR.glob("*/*"))
    while disk_free_gb() < config.MIN_FREE_GB and len(hours) > 1:   # never the hour being written
        h = hours.pop(0)
        for f in h.iterdir():
            f.unlink(missing_ok=True)
        h.rmdir()
        print(f"low disk: deleted frames {h.parent.name}/{h.name}", flush=True)
    clips = sorted(config.CLIPS_DIR.glob("*/*.mp4"))
    while disk_free_gb() < config.MIN_FREE_GB and len(clips) > 1:
        c = clips.pop(0); c.unlink(missing_ok=True)
        print(f"low disk: deleted clip {c.name}", flush=True)


class Camera:
    def __init__(self):
        self.device = find_camera()
        self.cond = threading.Condition()
        self.latest = None          # (ts, jpeg bytes)
        self.seq = 0
        self.recent = deque(maxlen=int(config.STORE_FPS * 900) + 4)  # (ts, path) of stored frames, last 15 min
        self.fps = 0.0
        self.running = True
        self.error = None
        self.storing = True         # False while paused: live view only, nothing written to disk
        self.last_frame = 0.0
        threading.Thread(target=self._loop, daemon=True, name="camera").start()
        threading.Thread(target=self._janitor, daemon=True, name="retention").start()

    def _open(self):
        self.device = find_camera()                # the device number can change after a replug
        cap = cv2.VideoCapture(self.device, cv2.CAP_V4L2)
        if not cap.isOpened():
            raise RuntimeError(f"cannot open camera {self.device} (in use by another app?)")
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAM_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAM_HEIGHT)
        cap.set(cv2.CAP_PROP_FPS, config.CAM_FPS)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)       # raw MJPEG bytes
        return cap

    def _loop(self):
        cap, last_store, times = None, 0.0, deque(maxlen=60)
        while self.running:
            if cap is None:
                try:
                    cap = self._open(); self.error = None
                except RuntimeError as e:
                    self.error = str(e); time.sleep(2); continue
            ok, buf = cap.read()
            if not ok or buf is None:
                cap.release(); cap = None
                self.error = "camera disconnected, retrying"; self.fps = 0.0
                time.sleep(1); continue
            ts = time.time(); self.last_frame = ts
            if buf.ndim == 1 or buf.shape[0] == 1:
                jpeg = buf.tobytes()
            else:                                   # backend handed us pixels; encode once
                jpeg = cv2.imencode(".jpg", buf, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()
            times.append(ts)
            if len(times) > 2:
                self.fps = (len(times) - 1) / (times[-1] - times[0])
            with self.cond:
                self.latest = (ts, jpeg); self.seq += 1; self.cond.notify_all()
            if self.storing and ts - last_store >= 1.0 / config.STORE_FPS:
                last_store = ts
                p = frame_path(ts)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(self._shrink_for_store(jpeg))
                self.recent.append((ts, p))

    @staticmethod
    def _shrink_for_store(jpeg):
        img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return jpeg
        h, w = img.shape[:2]
        s = config.STORE_LONG_SIDE / max(h, w)
        if s < 1:
            img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 82])[1].tobytes()

    def _janitor(self):
        n = 0
        while self.running:
            free_up_disk()
            n += 1
            if n % 10:
                time.sleep(60); continue
            cutoff = time.time() - config.RETENTION_HOURS * 3600
            for day in sorted(config.FRAMES_DIR.glob("*/*")):          # hour folders
                try:
                    newest = max((f.stat().st_mtime for f in day.iterdir()), default=0)
                except OSError:
                    continue
                if newest and newest < cutoff:
                    for f in day.iterdir():
                        f.unlink(missing_ok=True)
                    day.rmdir()
            time.sleep(60)

    def wait_frame(self, last_seq, timeout=2.0):
        with self.cond:
            self.cond.wait_for(lambda: self.seq != last_seq, timeout=timeout)
            return self.seq, self.latest

    def frames_near(self, times, max_dt=1.5):
        """Stored frames closest to each requested time (oldest first, no duplicates) -> list of (ts, path)."""
        out = []
        pool = list(self.recent)
        for t in sorted(times):
            best = min(pool, key=lambda r: abs(r[0] - t), default=None)
            if best and abs(best[0] - t) <= max_dt and best not in out:
                out.append(best)
        return out

    def frames_for_caption(self, n, span_s):
        """n stored frames spread over the last span_s seconds, oldest first -> list of (ts, path)."""
        if not self.recent:
            return []
        now = self.recent[-1][0]
        pool = [r for r in self.recent if r[0] >= now - span_s] or [self.recent[-1]]
        if n <= 1 or len(pool) == 1:
            return [pool[-1]]
        idx = np.linspace(0, len(pool) - 1, n).round().astype(int)
        return [pool[i] for i in sorted(set(idx))]
