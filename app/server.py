"""Rewind web app: live video + narration feed (+ chat in milestone 4).
Run on the board:  cd ~/rewind && .venv/bin/python3 -m app.server   then open http://rewind.local:8000/"""
import asyncio
from contextlib import asynccontextmanager
import json
import socket
import time
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException, Body
from fastapi.responses import FileResponse, StreamingResponse, JSONResponse

from . import config, db, llm, memory, chat
from .camera import Camera
from .narrator import Narrator
from .watcher import Watcher
from .recorder import Recorder

STATIC = Path(__file__).parent / "static"
subscribers: set[asyncio.Queue] = set()
loop: asyncio.AbstractEventLoop | None = None
camera: Camera | None = None
narrator: Narrator | None = None
watcher: Watcher | None = None
recorder: Recorder | None = None


def publish(event):
    """Called from the narrator thread; fans the event out to every open feed."""
    if loop:
        for q in list(subscribers):
            loop.call_soon_threadsafe(q.put_nowait, event)


@asynccontextmanager
async def lifespan(_app):
    global loop, camera, narrator, watcher, recorder
    loop = asyncio.get_running_loop()
    db.conn()
    memory.start()          # embeds new events; indexes past ones on first start
    camera = Camera()
    recorder = Recorder(camera)
    narrator = Narrator(camera, publish)
    narrator.recorder = recorder
    try:
        watcher = Watcher(camera, narrator, recorder)
    except Exception as e:      # missing model etc.: keep running on heartbeat captions only
        print(f"watcher disabled: {e}", flush=True)
    print(f"Rewind running: http://{socket.gethostname()}.local:{config.PORT}/  (camera {camera.device})", flush=True)
    yield


app = FastAPI(title="Rewind", lifespan=lifespan)


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/stream")
def stream():
    def gen():
        seq = -1
        while True:
            seq, item = camera.wait_frame(seq)
            if not item:
                continue
            jpeg = item[1]
            yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame",
                             headers={"Cache-Control": "no-cache, private"})


@app.get("/frames/{rel:path}")
def frame(rel: str):
    p = (config.FRAMES_DIR / rel).resolve()
    if config.FRAMES_DIR.resolve() not in p.parents or not p.is_file():
        raise HTTPException(404)
    return FileResponse(p, media_type="image/jpeg", headers={"Cache-Control": "max-age=86400"})


@app.get("/clips/{rel:path}")
def clip(rel: str):
    p = (config.CLIPS_DIR / rel).resolve()
    if config.CLIPS_DIR.resolve() not in p.parents or not p.is_file():
        raise HTTPException(404)
    return FileResponse(p, media_type="video/mp4")      # supports Range requests, so the browser can seek


@app.get("/api/events")
def events(limit: int = 50, before_id: int | None = None):
    return db.recent_events(min(limit, 200), before_id)


@app.get("/api/event/{eid}")
def event(eid: int):
    ev = db.get_event(eid)
    if not ev:
        raise HTTPException(404)
    return ev


@app.get("/api/events/stream")
async def events_stream():
    q: asyncio.Queue = asyncio.Queue()
    subscribers.add(q)

    async def gen():
        try:
            yield "retry: 3000\n\n"
            while True:
                try:
                    ev = await asyncio.wait_for(q.get(), timeout=15)
                    yield f"data: {json.dumps(ev)}\n\n"
                except asyncio.TimeoutError:
                    yield ": keep-alive\n\n"
        finally:
            subscribers.discard(q)
    return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


@app.get("/api/status")
def status():
    from .camera import disk_free_gb
    return {"camera": {"device": camera.device, "fps": round(camera.fps, 1), "error": camera.error,
                       "storing": camera.storing},
            "recording": bool(recorder and recorder.proc is not None),
            "storage": {"free_gb": round(disk_free_gb(), 1), "min_free_gb": config.MIN_FREE_GB,
                        "frames_hours": config.RETENTION_HOURS, "clips_days": config.CLIP_RETENTION_DAYS},
            "narrator": {**narrator.status, "paused": narrator.paused, "heartbeat_s": config.HEARTBEAT_S},
            "llm": {"backend": llm.backend(), "url": llm.base_url()},
            "watcher": ({k: v for k, v in watcher.view().items() if k != "tracks"} if watcher else None),
            "server_time": time.time()}


@app.get("/api/tracks")
def tracks():
    return watcher.view() if watcher else {"tracks": [], "disabled": True}


@app.post("/api/chat")
def chat_endpoint(payload: dict = Body(...)):
    q = (payload.get("question") or "").strip()[:500]
    if not q:
        raise HTTPException(400, "empty question")

    def gen():
        narrator.hold += 1                      # chat gets the CPU; captions wait a few seconds
        try:
            for name, data in chat.answer_stream(q):
                yield f"event: {name}\ndata: {json.dumps(data)}\n\n"
        except Exception as e:
            yield f"event: error\ndata: {json.dumps({'error': str(e)})}\n\n"
        finally:
            narrator.hold -= 1
    return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


@app.post("/api/chat/look")
def chat_look(payload: dict = Body(...)):
    return chat.look_again(int(payload["event_id"]), (payload.get("question") or "Describe what is happening.")[:500])


@app.post("/api/caption")
def caption_now():
    narrator.request_caption("manual")
    return {"ok": True}


@app.post("/api/pause")
def pause(on: bool = True):
    """Privacy pause: live view keeps working, but no frames, clips or captions are stored."""
    narrator.paused = on
    camera.storing = not on
    return {"paused": narrator.paused}


if __name__ == "__main__":
    uvicorn.run(app, host=config.HOST, port=config.PORT, log_level="warning",
                timeout_graceful_shutdown=2)   # live video streams never close by themselves
