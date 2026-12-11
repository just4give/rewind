"""Semantic memory: every event's narration is embedded (BGE-small, 384-d, CPU) and stored in a sqlite-vec
table inside rewind.db, with the event time as a filterable column. Chat asks for the nearest events,
optionally restricted to a time window, and only those go to the LLM."""
import queue
import sqlite3
import threading

import sqlite_vec

from . import config, db

DIM = 384
_model = None
_q: "queue.Queue[dict]" = queue.Queue()
_lock = threading.Lock()


def _embedder():
    global _model
    if _model is None:
        from fastembed import TextEmbedding
        _model = TextEmbedding(config.EMBED_MODEL, threads=2)
    return _model


def _vconn():
    """Separate connection with the sqlite-vec extension loaded (same database file)."""
    c = sqlite3.connect(config.DB_PATH, check_same_thread=False)
    c.enable_load_extension(True)
    sqlite_vec.load(c)
    c.enable_load_extension(False)
    c.execute(f"CREATE VIRTUAL TABLE IF NOT EXISTS event_vec USING vec0("
              f"ts float, embedding float[{DIM}] distance_metric=cosine)")
    c.commit()
    return c


_conn = None


def conn():
    global _conn
    if _conn is None:
        _conn = _vconn()
    return _conn


def doc_text(ev):
    """What gets embedded: the narration plus the trigger reasons (so 'when did a person leave' finds 'left')."""
    reasons = ", ".join(r.get("note", r.get("text", "")) for r in ((ev.get("objects") or {}).get("reasons") or []))
    return f"{ev['text']} {('(' + reasons + ')') if reasons else ''}".strip()


def index(ev):
    """Queue an event for embedding (called by the narrator after each new event)."""
    _q.put(ev)


def _worker():
    _backfill()
    while True:
        evs = [_q.get()]
        while not _q.empty() and len(evs) < 32:
            evs.append(_q.get())
        _store(evs)


def _store(evs):
    vecs = list(_embedder().embed([doc_text(e) for e in evs], batch_size=32))
    with _lock:
        c = conn()
        for e, v in zip(evs, vecs):
            c.execute("INSERT OR REPLACE INTO event_vec(rowid, ts, embedding) VALUES (?,?,?)",
                      (e["id"], float(e["ts"]), sqlite_vec.serialize_float32(list(map(float, v)))))
        c.commit()


def _backfill():
    """Index events that are not in the vector table yet (first start, or after a crash)."""
    have = {r[0] for r in conn().execute("SELECT rowid FROM event_vec")}
    missing = [r[0] for r in db.conn().execute("SELECT id FROM events ORDER BY id") if r[0] not in have]
    for i in range(0, len(missing), 64):
        _store([db.get_event(eid) for eid in missing[i:i + 64]])
    if missing:
        print(f"memory: indexed {len(missing)} past events", flush=True)


def search(question, k=8, t0=None, t1=None):
    """Nearest events to the question (cosine), optionally inside [t0, t1]. Returns [(event_id, distance)]."""
    q = list(_embedder().query_embed([question]))[0]
    blob = sqlite_vec.serialize_float32(list(map(float, q)))
    sql = "SELECT rowid, distance FROM event_vec WHERE embedding MATCH ? AND k = ?"
    args = [blob, k]
    if t0 is not None and t1 is not None:
        sql += " AND ts >= ? AND ts <= ?"
        args += [float(t0), float(t1)]
    with _lock:
        return conn().execute(sql + " ORDER BY distance", args).fetchall()


def start():
    threading.Thread(target=_worker, daemon=True, name="memory").start()
