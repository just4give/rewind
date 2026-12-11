"""Watcher: the cheap always-on layer. Runs the detector + tracker a few times a second and decides
WHEN the expensive narrator should describe the scene.

Triggers (each one becomes a 'reason' handed to the narrator, so the caption can mention it):
  appeared  a watched object (person, car, dog, ...) is seen steadily for a few frames
  left      a watched object has not been seen for MAX_MISSING_S
  stopped   an object that was moving comes to a halt
  close     two watched objects come within CLOSE_GAP of each other (edges, screen fraction)
  motion    the picture changes a lot but the detector sees nothing it knows (fallback)
Reasons are collected while the narrator is busy and sent together, with a cooldown, so a busy scene
produces one caption with several reasons instead of a queue of stale requests."""
import threading
import time

import cv2
import numpy as np

from . import config
from .detector import Detector
from .tracker import Tracker, gap


class Watcher:
    def __init__(self, camera, narrator, recorder=None):
        self.camera, self.narrator, self.recorder = camera, narrator, recorder
        self.detector = Detector(config.DETECTOR_MODEL, conf=min(config.DETECT_CONF, config.ANY_CONF), threads=config.DETECT_THREADS,
                                 backend=config.DETECT_BACKEND)
        self.tracker = Tracker(max_missing_s=config.MAX_MISSING_S)
        self.watch = set(config.WATCH_CLASSES)
        self.pending = []                 # reasons waiting for the narrator
        self.close_pairs = set()          # pairs already reported as close (re-armed when they separate)
        self.apart_pairs = set()          # pairs seen clearly apart at least once: only these can 'come close'
        self.last_sent = 0.0
        self.prev_small = None
        self.motion = 0.0
        self.fps = 0.0
        self.tracks_view = []             # for the UI overlay
        self.started = time.time()
        self.baseline_ids = set()         # tracks present at start-up: no "appeared"/"left" for them
        self.lock = threading.Lock()
        threading.Thread(target=self._loop, daemon=True, name="watcher").start()

    # ------------------------------------------------------------------ main loop
    def _loop(self):
        seq, period, times = -1, 1.0 / config.DETECT_FPS, []
        while True:
            t_start = time.time()
            seq, item = self.camera.wait_frame(seq, timeout=2.0)
            if not item:
                continue
            ts, jpeg = item
            img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                continue
            dets = self._filter(self.detector.detect(img))
            confirmed_now, lost = self.tracker.update(dets, ts)
            self._motion(img)
            n_pending = len(self.pending)
            self._rules(ts, confirmed_now, lost)
            if self.recorder and not self.narrator.paused and (len(self.pending) > n_pending or self._active(ts)):
                self.recorder.activity(ts)       # start a clip, or keep the current one going
            self._maybe_send(ts)
            with self.lock:
                self.tracks_view = [t.summary() for t in self.tracker.confirmed()]
            times = [t for t in times if t > ts - 3] + [ts]
            self.fps = (len(times) - 1) / (times[-1] - times[0]) if len(times) > 1 else 0.0
            time.sleep(max(0.0, period - (time.time() - t_start)))

    def _active(self, ts):
        """Is the current clip worth extending? Something watched is moving, or the picture is changing."""
        moving = any(t.speed() > config.SPEED_STILL for t in self.tracker.confirmed()
                     if t.id not in self.baseline_ids)
        return moving or self.motion > config.MOTION_THRESHOLD / 3

    def _motion(self, img):
        small = cv2.GaussianBlur(cv2.cvtColor(cv2.resize(img, (160, 90)), cv2.COLOR_BGR2GRAY), (5, 5), 0)
        if self.prev_small is not None:
            self.motion = float((cv2.absdiff(small, self.prev_small) > 25).mean())
        self.prev_small = small

    def _rules(self, ts, confirmed_now, lost):
        if ts - self.started < config.BASELINE_S:
            self.tracker.seed_scenery()          # whatever is in view at start-up is scenery
            self.baseline_ids.update(t.id for t in self.tracker.tracks.values())
            return
        confirmed_now = [t for t in confirmed_now if t.id not in self.baseline_ids]
        for t in confirmed_now:                               # a new box on/against an existing object = a fragment of it
            t.fragment = any(o is not t and not o.fragment and o.cls == t.cls and gap(o.box, t.box) <= config.CLOSE_GAP
                             for o in self.tracker.confirmed())
        confirmed_now = [t for t in confirmed_now if not t.fragment]
        for t in lost:                                        # forget pair state of tracks that are gone
            self.apart_pairs = {k for k in self.apart_pairs if t.id not in k}
        lost = [t for t in lost if t.id not in self.baseline_ids and not t.fragment]
        watched = [t for t in self.tracker.confirmed() if not t.fragment]   # _filter decided what is worth tracking
        for t in confirmed_now:
            self._add(ts, "appeared", t, f"{t.label()} #{t.id} appeared at the {t.where()}")
        for t in lost:
            self._add(ts, "left", t, f"{t.label()} #{t.id} left (last seen at the {t.where()})")
        for t in watched:                                     # moving -> stopped
            v = t.speed()
            if v > config.SPEED_MOVING:
                t.moving_since = t.moving_since or ts
                t.still_since = None
                if ts - t.moving_since >= 0.5:
                    t.was_moving = True
            elif v < config.SPEED_STILL:
                t.still_since = t.still_since or ts
                t.moving_since = None
                if t.was_moving and ts - t.still_since >= 0.7:
                    t.was_moving = False
                    self._add(ts, "stopped", t, f"{t.label()} #{t.id} stopped at the {t.where()}")
        for i, a in enumerate(watched):                      # close approach
            for b in watched[i + 1:]:
                key = (min(a.id, b.id), max(a.id, b.id))
                g = gap(a.box, b.box)
                if g > config.CLOSE_GAP * 3:
                    self.apart_pairs.add(key)                 # they have to approach each other, not start touching
                if g <= config.CLOSE_GAP and key not in self.close_pairs and key in self.apart_pairs:
                    self.close_pairs.add(key)
                    self._add(ts, "close", a, f"{a.label()} #{a.id} and {b.label()} #{b.id} came close together")
                elif g > config.CLOSE_GAP * 3:
                    self.close_pairs.discard(key)
        if not watched and self.motion > config.MOTION_THRESHOLD and not any(r["kind"] == "motion" for r in self.pending) \
                and ts - self.last_sent > config.MOTION_COOLDOWN_S:
            self.pending.append({"kind": "motion", "ts": ts, "text": f"large change in the picture ({self.motion:.0%} of pixels)",
                                 "note": "something moved", "frames_t": [ts - 1.0, ts + 1.0]})

    NOTE = {"appeared": "{a} appeared at the {where}", "left": "{a} left from the {where}",
            "stopped": "{a} stopped at the {where}", "close": "two objects came close together near the {where}"}

    def _add(self, ts, kind, track, text):
        # 'text' (with ids) is shown in the UI; 'note' (no ids, hedged) is what the vision model sees;
        # 'frames_t' = the moments the caption should look at (so a late caption still shows the event itself)
        lbl = track.label()
        a = "something" if lbl == "object" else ("an " if lbl[0] in "aeiou" else "a ") + lbl
        note = self.NOTE[kind].format(a=a, where=track.where())
        if kind == "appeared":
            frames_t = [track.first_seen, ts + 1.0]
        elif kind == "left":     # the whole visit: arrival, middle, last seen
            frames_t = [track.first_seen + 0.5, (track.first_seen + track.last_seen) / 2, track.last_seen]
            note = f"{a} {'who' if lbl == 'person' else 'that'} was here for about {round(track.last_seen - track.first_seen)} seconds left from the {track.where()}"
        else:
            frames_t = [ts - 1.5, ts]
        self.pending.append({"kind": kind, "ts": ts, "track": track.id, "cls": track.label(), "text": text, "note": note,
                             "frames_t": frames_t, "first_seen": track.first_seen, "last_seen": track.last_seen})

    def _maybe_send(self, ts):
        if not self.pending or self.narrator.busy() or ts - self.last_sent < config.TRIGGER_COOLDOWN_S:
            return
        if ts - self.pending[0]["ts"] < config.TRIGGER_SETTLE_S:      # let the moment play out a little
            return
        reasons, self.pending = self.pending[-config.MAX_REASONS:], []
        self.last_sent = ts
        objects = {"reasons": reasons, "tracks": [t.summary() for t in self.tracker.confirmed()]}
        self.narrator.request_caption("trigger", objects=objects)

    # ------------------------------------------------------------------ for the UI
    def _filter(self, dets):
        """Detections worth tracking, relabelled (see SCENE in config) and merged when they cover the same thing."""
        out = []
        for d in dets:
            c = d["cls"]
            if config.SCENE == "tabletop" and c != "person":
                if c in config.IGNORE_CLASSES or d["conf"] < config.ANY_CONF:
                    continue
                if c in self.watch and d["conf"] >= config.CLASS_CONF.get(c, config.DETECT_CONF):
                    d["raw"] = config.LABEL_ALIASES.get(c, c)      # a confident label, shown once it is consistent
                d["cls"] = "object"
            else:
                if c not in self.watch or d["conf"] < config.CLASS_CONF.get(c, config.DETECT_CONF):
                    continue
                d["cls"] = config.LABEL_ALIASES.get(c, c)
            out.append(d)
        out.sort(key=lambda d: -d["conf"])
        kept = []
        for d in out:                          # one box per thing: drop boxes mostly inside a stronger box
            if not any(k["cls"] == d["cls"] and _overlap(d["box"], k["box"]) > 0.6 for k in kept):
                kept.append(d)
        return kept

    def view(self):
        with self.lock:
            return {"tracks": self.tracks_view, "fps": round(self.fps, 1), "detector_ms": round(self.detector.last_ms, 1),
                    "backend": self.detector.backend,
                    "motion": round(self.motion, 3), "pending": [r["text"] for r in self.pending]}


def _overlap(a, b):
    """Share of the smaller box covered by the other one."""
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])) or 1e-9
    return iw * ih / small
