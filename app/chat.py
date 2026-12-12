"""Chat over the camera's history.

1. Work out which time the question is about (timeparse), then pick candidate events: everything notable in that
   window (trigger events first), or the nearest events by meaning (sqlite-vec) when no time is given.
2. Send ONLY those events to the LLM, which must answer from them and cite them like [E12].
3. Every cited event carries its frames and, for trigger events, its video clip, so the claim can be checked.
"Look again" re-asks the vision model with the event's actual frames (or frames pulled from its clip)."""
import json
import re
import subprocess
import time
import urllib.request
from datetime import datetime
from pathlib import Path

from . import config, db, llm, memory
from .narrator import caption_frames
from .timeparse import TZ, window

SYSTEM = """You are Rewind, the memory of a camera that watches a room. You answer questions about what the camera saw, using ONLY the event log you are given. Each event has an id like E12, a time, whether a video clip exists, and a description written by a vision model from camera frames (these descriptions can contain mistakes).

Rules:
- Cite every factual claim with the event id(s) in square brackets, for example [E12] or [E12][E15].
- If the log does not contain the answer, say plainly that you have no record of it. Never guess or fill gaps.
- Describe what was observed. Never assign blame or guess intentions, even if asked.
- If asked who is at fault, who is responsible, or who is lying, say that you can only describe what the camera recorded, then describe the relevant events with citations so the person can watch the clips and decide.
- Never identify people: do not guess names, age, ethnicity, or who someone is. Refer to them by what is visible (for example "a person in a gray shirt").
- Only answer questions about what the camera recorded. For anything else, say that you can only answer questions about this camera's history.
- If several events match the question, mention each one with its time and citation, in time order.
- Use the times exactly as written in the log.
- Be brief: one to four sentences."""

CITE = re.compile(r"\[E(\d+)\]")
BARE_ID = re.compile(r"(?<![\[\w])E(\d{2,})(?![\]\w])")
# requests to create something rather than ask about the past: answered without the LLM
OFF_TOPIC = re.compile(r"^\s*(please\s+|can you\s+|could you\s+)?(write|compose|generate|create|draft|make up|tell me a|translate|sing)\b"
                       r"|^(?!\s*(what|when|where|who|which|was|were|did|does|do|is|are|has|have|had|how|any)\b).*\b(poem|haiku|lyrics|joke)\b", re.I)
OFF_TOPIC_MSG = "I can only answer questions about what this camera recorded, for example \"What happened in the last hour?\""


def fmt_time(ts):
    return datetime.fromtimestamp(ts, TZ).strftime("%-I:%M:%S %p").lower()


def candidates(question, k=10):
    t0, t1, label = window(question)
    if t0 is not None:
        rows = db.events_between(t0, t1, limit=500)
        trig = [e for e in rows if e["kind"] in ("trigger", "manual")]
        if len(trig) <= k:
            picked = {e["id"]: e for e in trig}
        else:                                   # a busy window ("today"): the trigger events closest to the question,
            by_id = {e["id"]: e for e in trig}  # not just the most recent ones
            picked = {}
            for eid, _ in memory.search(question, k=min(len(rows), 60), t0=t0, t1=t1):
                if eid in by_id and len(picked) < k:
                    picked[eid] = by_id[eid]
            for e in reversed(trig):            # still short (few vectors yet): fill with the latest
                if len(picked) >= k:
                    break
                picked.setdefault(e["id"], e)
        if len(picked) < k:                                   # fill with the most relevant other events in the window
            for eid, _ in memory.search(question, k=k * 2, t0=t0, t1=t1):
                if len(picked) >= k:
                    break
                if eid not in picked:
                    e = db.get_event(eid)
                    if e:
                        picked[eid] = e
        evs = sorted(picked.values(), key=lambda e: e["ts"])
    else:
        evs = []
        for eid, dist in memory.search(question, k=k):
            e = db.get_event(eid)
            if e and dist < 0.6:                              # cosine distance; larger = unrelated
                evs.append(e)
        evs.sort(key=lambda e: e["ts"])
    return evs, label


def event_line(e):
    reasons = "; ".join(r.get("note", "") for r in ((e.get("objects") or {}).get("reasons") or []) if r.get("note"))
    text = e["text"] if len(e["text"]) <= 220 else e["text"][:217].rsplit(" ", 1)[0] + "..."
    line = f"[E{e['id']}] {fmt_time(e['ts'])}{' (video)' if e.get('clip') else ''}: {text}"
    if llm.backend() == "npu":          # the NPU build answers more accurately without the detector's hints
        return line
    return line + (f" (detector: {reasons})" if reasons else "")


def card(e):
    """What the UI needs to show a cited event."""
    return {"id": e["id"], "ts": e["ts"], "time": fmt_time(e["ts"]), "text": e["text"], "kind": e["kind"],
            "frames": e["frames"], "clip": e.get("clip"),
            "reasons": [r.get("text") for r in ((e.get("objects") or {}).get("reasons") or [])]}


def answer_stream(question):
    """Yields (event_name, data) pairs: 'context', then many 'token', then 'done'."""
    t_start = time.time()
    if OFF_TOPIC.search(question):
        yield "context", {"window": None, "events": {}}
        yield "token", {"text": OFF_TOPIC_MSG}
        yield "done", {"text": OFF_TOPIC_MSG, "cited": [], "seconds": 0.0}
        return
    evs, label = candidates(question)
    yield "context", {"window": label, "events": {e["id"]: card(e) for e in evs}}
    if not evs:
        msg = (f"I have no record of anything for {label}." if label else
               "I couldn't find anything in my memory that matches that.")
        yield "token", {"text": msg}
        yield "done", {"text": msg, "cited": [], "seconds": round(time.time() - t_start, 1)}
        return
    now = datetime.now(TZ)
    log = "\n".join(event_line(e) for e in evs)
    user = (f"Current time: {now.strftime('%A %-I:%M %p').lower()}.\n"
            + (f"The question is about {label}.\n" if label else "")
            + f"Event log:\n{log}\n\nQuestion: {question}")
    body = {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
            "max_tokens": config.CHAT_MAX_TOKENS, "temperature": 0.1, "stream": True}
    text = ""
    with llm.request(body) as r:
        for raw in r:
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            delta = json.loads(line[5:])["choices"][0].get("delta", {}).get("content")
            if delta:
                text += delta
                yield "token", {"text": delta}
    ids = {e["id"] for e in evs}
    # models sometimes write "event E4109" without brackets: bracket ids that are real candidates so they link
    text = BARE_ID.sub(lambda m: f"[E{m.group(1)}]" if int(m.group(1)) in ids else m.group(0), text)
    cited = [int(i) for i in dict.fromkeys(CITE.findall(text))]
    yield "done", {"text": text, "cited": [i for i in cited if i in ids],
                   "invalid": [i for i in cited if i not in ids], "seconds": round(time.time() - t_start, 1)}


def _clip_frame(clip, t, out):
    """Pull a still from an event clip at unix time t (used when the 24 h stills are gone)."""
    offset = max(0.0, t - clip["ts_start"])
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{offset:.2f}",
                    "-i", str(config.CLIPS_DIR / clip["path"]), "-frames:v", "1", str(out)], check=False, timeout=30)
    return out if out.exists() else None


def look_again(event_id, question):
    """Re-ask the vision model about one event, with its real frames."""
    e = db.get_event(event_id)
    if not e:
        return {"error": "no such event"}
    paths = [config.FRAMES_DIR / f for f in e["frames"] if (config.FRAMES_DIR / f).exists()]
    if not paths and e.get("clip") and e["clip"].get("ts_end"):
        tmp = Path("/tmp/rewind_look"); tmp.mkdir(exist_ok=True)
        c = e["clip"]
        for i, t in enumerate([c["ts_start"] + 2, (c["ts_start"] + c["ts_end"]) / 2, c["ts_end"] - 2]):
            p = _clip_frame(c, t, tmp / f"{event_id}_{i}.jpg")
            if p:
                paths.append(p)
    if not paths:
        return {"error": "the frames and clip for this event have been deleted"}
    prompt = (f"These {len(paths)} frame(s) are from a camera at {fmt_time(e['ts'])}, oldest first. "
              f"Question: {question}\nAnswer only from what you can clearly see. If it cannot be told from the frames, "
              f"say so. One or two sentences.")
    text, _, secs = caption_frames(paths, prompt=prompt, max_tokens=100)
    return {"event": event_id, "answer": text, "seconds": secs, "frames": len(paths)}
