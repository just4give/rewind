"""Offline check of the trigger rules with synthetic detections (no camera, no model).
Scenes: (1) one toy car that the detector splits into front/back boxes, (2) two cars that start apart and collide.
Usage: python3 bench/test_triggers.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import config  # noqa: E402
from app.tracker import Tracker  # noqa: E402
from app.watcher import Watcher  # noqa: E402


def watcher():
    w = Watcher.__new__(Watcher)               # skip camera / detector setup
    w.tracker, w.pending, w.close_pairs, w.apart_pairs = Tracker(), [], set(), set()
    w.baseline_ids, w.started, w.motion, w.last_sent = set(), -100.0, 0.0, 0.0
    w.watch = set(config.WATCH_CLASSES)
    return w


def run(frames):
    w, events = watcher(), []
    for i, dets in enumerate(frames):
        ts = i * 0.2                                       # 5 fps
        confirmed, lost = w.tracker.update([{"cls": "object", "conf": 0.5, "box": b} for b in dets], ts)
        n = len(w.pending)
        w._rules(ts, confirmed, lost)
        events += [r["text"] for r in w.pending[n:]]
    return events


# 1) one car, sometimes one box, sometimes two adjacent boxes (front/back), sliding right then stopping
car = []
for i in range(60):
    x = 0.1 + min(i, 20) * 0.025
    whole, front, back = [x, 0.4, x + 0.3, 0.6], [x + 0.15, 0.4, x + 0.3, 0.6], [x, 0.4, x + 0.15, 0.6]
    car.append([front, back] if 10 <= i < 40 else [whole])
print("split car:   ", run(car))

# 2) two cars start apart, drive into each other, stop
two = []
for i in range(50):
    a = 0.05 + min(i, 15) * 0.02
    b = 0.75 - min(i, 15) * 0.02
    two.append([[a, 0.4, a + 0.15, 0.55], [b, 0.4, b + 0.15, 0.55]])
print("two cars:    ", run(two))
