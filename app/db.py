"""Event memory: one SQLite file. Each event = timestamp + narration + frames it was based on.
Embeddings (for chat search) are added in milestone 4 via sqlite-vec."""
import json
import sqlite3
import threading
import time

from . import config

_lock = threading.Lock()
_conn = None

SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
  id        INTEGER PRIMARY KEY AUTOINCREMENT,
  ts        REAL NOT NULL,            -- unix time of the newest frame used
  ts_start  REAL NOT NULL,            -- unix time of the oldest frame used
  kind      TEXT NOT NULL,            -- heartbeat | trigger | manual
  text      TEXT NOT NULL,
  frames    TEXT NOT NULL,            -- JSON list of frame paths relative to FRAMES_DIR
  objects   TEXT,                     -- JSON (detector output, milestone 3)
  model     TEXT,
  latency_s REAL,
  created   REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS events_ts ON events(ts);
CREATE TABLE IF NOT EXISTS clips (
  id        INTEGER PRIMARY KEY AUTOINCREMENT,
  path      TEXT NOT NULL,            -- relative to CLIPS_DIR
  ts_start  REAL NOT NULL,            -- unix time of the first frame
  ts_end    REAL,                     -- unix time of the last frame (NULL while recording)
  fps       INTEGER,
  frames    INTEGER
);
CREATE INDEX IF NOT EXISTS clips_ts ON clips(ts_start);
"""


def conn():
    global _conn
    if _conn is None:
        config.DATA_DIR.mkdir(parents=True, exist_ok=True)
        _conn = sqlite3.connect(config.DB_PATH, check_same_thread=False)
        _conn.row_factory = sqlite3.Row
        _conn.execute("PRAGMA journal_mode=WAL")
        _conn.executescript(SCHEMA)
        cols = [r[1] for r in _conn.execute("PRAGMA table_info(events)")]
        if "clip_id" not in cols:
            _conn.execute("ALTER TABLE events ADD COLUMN clip_id INTEGER")
            _conn.commit()
    return _conn


def add_event(ts, ts_start, kind, text, frames, model=None, latency_s=None, objects=None, clip_id=None):
    rel = [str(p.relative_to(config.FRAMES_DIR)) for p in frames]
    with _lock:
        c = conn()
        cur = c.execute(
            "INSERT INTO events (ts, ts_start, kind, text, frames, objects, model, latency_s, created, clip_id) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (ts, ts_start, kind, text, json.dumps(rel), json.dumps(objects) if objects else None, model, latency_s, time.time(), clip_id))
        c.commit()
        return get_event(cur.lastrowid)


def _row(r):
    d = dict(r)
    d["frames"] = json.loads(d["frames"])
    d["objects"] = json.loads(d["objects"]) if d["objects"] else None
    d["clip"] = None
    if d.get("clip_id"):
        c = conn().execute("SELECT * FROM clips WHERE id=?", (d["clip_id"],)).fetchone()
        if c:
            d["clip"] = {"id": c["id"], "path": c["path"], "ts_start": c["ts_start"], "ts_end": c["ts_end"]}
    return d


def add_clip(path, ts_start, fps):
    rel = str(path.relative_to(config.CLIPS_DIR))
    with _lock:
        c = conn()
        cur = c.execute("INSERT INTO clips (path, ts_start, fps) VALUES (?,?,?)", (rel, ts_start, fps))
        c.commit()
        return {"id": cur.lastrowid, "path": rel, "ts_start": ts_start, "ts_end": ts_start}


def finish_clip(clip_id, ts_end, frames):
    with _lock:
        c = conn()
        c.execute("UPDATE clips SET ts_end=?, frames=? WHERE id=?", (ts_end, frames, clip_id))
        c.commit()


def clip_covering(ts):
    r = conn().execute("SELECT * FROM clips WHERE ts_start<=? AND (ts_end IS NULL OR ts_end>=?) ORDER BY id DESC LIMIT 1",
                       (ts, ts)).fetchone()
    return dict(r) if r else None


def get_event(eid):
    r = conn().execute("SELECT * FROM events WHERE id=?", (eid,)).fetchone()
    return _row(r) if r else None


def recent_events(limit=50, before_id=None):
    if before_id:
        rows = conn().execute("SELECT * FROM events WHERE id<? ORDER BY id DESC LIMIT ?", (before_id, limit)).fetchall()
    else:
        rows = conn().execute("SELECT * FROM events ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return [_row(r) for r in rows]


def events_between(t0, t1, limit=200):
    rows = conn().execute("SELECT * FROM events WHERE ts BETWEEN ? AND ? ORDER BY ts LIMIT ?", (t0, t1, limit)).fetchall()
    return [_row(r) for r in rows]
