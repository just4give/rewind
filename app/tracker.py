"""Tiny multi-object tracker: greedy IoU / distance matching per class, stable ids, speed estimate.
Good enough for a tabletop street or a driveway at 4-8 detector fps. Boxes are normalised (0-1)."""
import math
from collections import Counter, deque
from dataclasses import dataclass, field


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def center(b):
    return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)


def gap(a, b):
    """Distance between two boxes' edges (0 if they touch or overlap), in normalised units."""
    dx = max(0.0, max(a[0], b[0]) - min(a[2], b[2]))
    dy = max(0.0, max(a[1], b[1]) - min(a[3], b[3]))
    return math.hypot(dx, dy)


@dataclass
class Track:
    id: int
    cls: str
    box: list
    conf: float
    first_seen: float
    last_seen: float
    hits: int = 1
    confirmed: bool = False
    history: deque = field(default_factory=lambda: deque(maxlen=24))   # (ts, cx, cy)
    moving_since: float | None = None
    still_since: float | None = None
    was_moving: bool = False
    fragment: bool = False
    labels: Counter = field(default_factory=Counter)   # confident detector labels seen for this object (tabletop mode)      # born on top of / touching another object: a second box on the same thing

    def speed(self, window=0.8):
        """Centre speed in screen-widths per second over the last `window` seconds: the median of the step speeds,
        so one jump of the box centre (the detector splitting an object into two boxes or merging them back)
        doesn't look like movement."""
        if len(self.history) < 2:
            return 0.0
        t1 = self.history[-1][0]
        pts = [h for h in self.history if h[0] >= t1 - window]
        if len(pts) < 2:
            pts = list(self.history)[-2:]
        steps = sorted(math.hypot(b[1] - a[1], b[2] - a[2]) / (b[0] - a[0])
                       for a, b in zip(pts, pts[1:]) if b[0] > a[0])
        return steps[len(steps) // 2] if steps else 0.0

    def label(self):
        """Name to show: the tracked class, or for a generic "object" the detector's label when it was confident
        and consistent (at least 3 sightings and 60% of them), e.g. "dog". A toy car that flips between truck,
        suitcase and motorcycle stays "object"."""
        if self.cls != "object" or not self.labels:
            return self.cls
        top, n = self.labels.most_common(1)[0]
        return top if n >= 3 and n >= 0.6 * self.hits else self.cls

    def where(self):
        cx, cy = center(self.box)
        h = "left" if cx < 0.33 else "right" if cx > 0.67 else "centre"
        v = "top" if cy < 0.33 else "bottom" if cy > 0.67 else "middle"
        return h if v == "middle" else f"{v} {h}" if h != "centre" else v

    def summary(self):
        return {"id": self.id, "cls": self.label(), "box": self.box, "conf": self.conf,
                "speed": round(self.speed(), 3), "where": self.where()}


def near_edge(b, margin=0.04):
    return b[0] < margin or b[1] < margin or b[2] > 1 - margin or b[3] > 1 - margin


class Tracker:
    """Tracks get a public id only once confirmed (seen confirm_hits times), so flicker doesn't burn ids.
    A confirmed track that vanishes while standing still and away from the frame edge is a detector
    dropout, not an exit: it is parked as a 'ghost' and silently revived if the object is seen again there."""

    def __init__(self, confirm_hits=3, max_missing_s=1.5, tentative_missing_s=0.5, match_iou=0.15, ghost_ttl_s=900):
        self.tracks: dict[int, Track] = {}
        self.ghosts: dict[int, tuple] = {}     # id -> (Track, parked_ts)
        self.next_tmp = -1                      # tentative tracks use negative keys
        self.next_id = 1
        self.confirm_hits, self.max_missing_s, self.tentative_missing_s = confirm_hits, max_missing_s, tentative_missing_s
        self.match_iou, self.ghost_ttl_s = match_iou, ghost_ttl_s

    def update(self, dets, ts):
        """Returns (confirmed_now, lost) lists of tracks for this frame."""
        unmatched = list(range(len(dets)))
        pairs = []
        for tid, t in self.tracks.items():
            for j in unmatched:
                d = dets[j]
                if d["cls"] != t.cls:
                    continue
                o = iou(t.box, d["box"])
                if o < self.match_iou:   # allow small fast objects: centre within one box-size
                    (tx, ty), (dx, dy) = center(t.box), center(d["box"])
                    size = max(t.box[2] - t.box[0], t.box[3] - t.box[1])
                    if math.hypot(tx - dx, ty - dy) > size:
                        continue
                    o = 0.01
                pairs.append((o, tid, j))
        pairs.sort(reverse=True)
        used_t, used_d, confirmed_now = set(), set(), []
        for o, tid, j in pairs:
            if tid in used_t or j in used_d:
                continue
            used_t.add(tid); used_d.add(j)
            t, d = self.tracks[tid], dets[j]
            t.box, t.conf, t.last_seen = d["box"], d["conf"], ts
            if d.get("raw"):
                t.labels[d["raw"]] += 1
            t.hits += 1
            t.history.append((ts, *center(d["box"])))
            if not t.confirmed and t.hits >= self.confirm_hits:
                ghost = self._match_ghost(t)
                del self.tracks[tid]
                if ghost:                       # the same still object, back after a dropout: no event
                    ghost.box, ghost.conf, ghost.last_seen = t.box, t.conf, ts
                    ghost.history.append((ts, *center(t.box)))
                    self.tracks[ghost.id] = ghost
                else:
                    t.id, t.confirmed = self.next_id, True
                    self.next_id += 1
                    self.tracks[t.id] = t
                    confirmed_now.append(t)
        for j in range(len(dets)):
            if j not in used_d:
                d = dets[j]
                t = Track(self.next_tmp, d["cls"], d["box"], d["conf"], ts, ts)
                if d.get("raw"):
                    t.labels[d["raw"]] += 1
                t.history.append((ts, *center(d["box"])))
                self.tracks[t.id] = t
                self.next_tmp -= 1
        gone = []
        for t in list(self.tracks.values()):
            limit = self.max_missing_s if t.confirmed else self.tentative_missing_s
            if ts - t.last_seen > limit:
                del self.tracks[t.id]
                if t.confirmed:
                    gone.append(t)
        lost = []
        for t in gone:
            if t.speed(window=1.5) < 0.02 and not near_edge(t.box):
                self.ghosts[t.id] = (t, ts)     # vanished in place -> dropout, keep it as scenery
            else:
                lost.append(t)                  # was moving or at the edge -> really left
        self.ghosts = {k: v for k, v in self.ghosts.items() if ts - v[1] < self.ghost_ttl_s}
        return confirmed_now, lost

    def _match_ghost(self, t):
        best, best_o = None, 0.3
        for gid, (g, _) in self.ghosts.items():
            if g.cls == t.cls:
                o = iou(g.box, t.box)
                if o > best_o:
                    best, best_o = gid, o
        if best is None:
            return None
        g, _ = self.ghosts.pop(best)
        return g

    def confirmed(self):
        return [t for t in self.tracks.values() if t.confirmed]

    def seed_scenery(self):
        """Call at start-up: everything currently tracked is scenery (parked as ghosts once it drops out)."""
        for key in list(self.tracks):
            t = self.tracks[key]
            if not t.confirmed:
                del self.tracks[key]
                t.id, t.confirmed = self.next_id, True
                self.next_id += 1
                self.tracks[t.id] = t
