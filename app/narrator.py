"""Narrator: turns a few recent frames into one timestamped sentence via llama-server (OpenAI-compatible API).
Milestone 2: heartbeat only (every HEARTBEAT_S). Milestone 3 adds detector triggers via request_caption()."""
import base64
import json
import queue
import re
import threading
import time
import urllib.request

import cv2
import numpy as np

from . import config, llm, db, memory


def _shrink(jpeg_bytes, long_side):
    img = cv2.imdecode(np.frombuffer(jpeg_bytes, np.uint8), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    s = long_side / max(h, w)
    if s < 1:
        img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()


def caption_frames(paths, prompt=None, max_tokens=None, long_side=None):
    """Describe a list of frame files (oldest first). Returns (text, model_name, seconds).
    On the NPU backend (one image per request) several frames are sent as one numbered grid image."""
    side = long_side or config.VLM_LONG_SIDE
    jpegs = [_shrink(p.read_bytes(), side) for p in paths]
    prompt = prompt or config.NARRATOR_PROMPT.format(n=len(paths))
    if llm.backend() == "npu" and len(jpegs) > 1:
        jpegs = [llm.grid_image(jpegs, config.VLM_LONG_SIDE)]
        prompt += llm.GRID_NOTE.format(n=len(paths))
    content = [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(j).decode()}}
               for j in jpegs]
    content.append({"type": "text", "text": prompt})
    body = {"messages": [{"role": "user", "content": content}],
            "max_tokens": max_tokens or config.VLM_MAX_TOKENS, "temperature": 0.2, "repeat_penalty": 1.1}
    t0 = time.time()
    with llm.request(body) as r:
        out = json.loads(r.read())
    model = out.get("model", "") or llm.backend()
    return out["choices"][0]["message"]["content"].strip(), model, round(time.time() - t0, 2)


NO_CHANGE = re.compile(r"^\W*(no change|nothing (has )?changed|the scene (remains|is) (largely |mostly )?(unchanged|the same)|"
                       r"no (noticeable|visible|significant) (change|movement))", re.I)


def is_no_change(text):
    """Small models don't always answer exactly 'No change.', so accept the usual phrasings."""
    return bool(NO_CHANGE.search(text.strip()))


class Narrator:
    def __init__(self, camera, on_event):
        self.camera = camera
        self.on_event = on_event          # callback(event_dict) -> pushes to the UI
        self.requests = queue.Queue()
        self.status = {"state": "starting", "last_latency_s": None, "last_error": None}
        self.paused = False
        self.recorder = None              # set by the server: lets trigger events link to their clip
        self.hold = 0                     # >0 while a chat answer is being generated: captions wait (CPU goes to chat)
        threading.Thread(target=self._loop, daemon=True, name="narrator").start()

    def request_caption(self, kind="manual", objects=None):
        self.requests.put((kind, objects))

    def busy(self):
        return self.status["state"] == "captioning" or not self.requests.empty()

    def _llm_ready(self):
        return llm.ready()

    def _loop(self):
        last = 0.0
        while True:
            try:
                kind, objects = self.requests.get(timeout=1.0)
            except queue.Empty:
                if self.paused or time.time() - last < config.HEARTBEAT_S:
                    continue
                kind, objects = "heartbeat", None
            if self.paused:                   # privacy pause: no captions of any kind (event ones are dropped)
                continue
            if self.hold > 0:                 # a question is being answered: put the request back and wait
                if kind != "heartbeat":
                    self.requests.put((kind, objects))
                self.status["state"] = "waiting (chat)"
                time.sleep(0.5)
                continue
            if not self._llm_ready():
                self.status.update(state=f"waiting for the model ({llm.backend()})", last_error=None)
                time.sleep(3)
                continue
            if kind == "trigger" and objects and objects.get("reasons"):
                times = sorted({t for r in objects["reasons"] for t in r.get("frames_t", [r["ts"]])})
                if len(times) > config.VLM_FRAMES_TRIGGER:     # keep first, last and evenly spaced middle
                    idx = np.linspace(0, len(times) - 1, config.VLM_FRAMES_TRIGGER).round().astype(int)
                    times = [times[i] for i in sorted(set(idx))]
                frames = self.camera.frames_near(times) or \
                    self.camera.frames_for_caption(config.VLM_FRAMES_TRIGGER, config.VLM_SPAN_TRIGGER_S)
            else:
                frames = self.camera.frames_for_caption(config.VLM_FRAMES, config.VLM_SPAN_S)
            if not frames:
                time.sleep(1)
                continue
            self.status["state"] = "captioning"
            prev = db.recent_events(1)
            prompt = config.NARRATOR_PROMPT.format(n=len(frames))
            use_ctx = kind == "heartbeat" and prev and (time.time() - prev[0]["ts"]) < config.NO_CHANGE_MAX_S
            if use_ctx:
                prompt += config.NARRATOR_CONTEXT.format(ago=round(time.time() - prev[0]["ts"]), prev=prev[0]["text"])
            if kind == "trigger" and objects and objects.get("reasons"):
                notes = list(dict.fromkeys(r.get("note", r["text"]) for r in objects["reasons"]))
                prompt += config.NARRATOR_TRIGGER.format(notes="possibly " + "; possibly ".join(notes))
            try:
                trig = kind == "trigger"
                text, model, secs = caption_frames(
                    [p for _, p in frames], prompt=prompt,
                    max_tokens=config.VLM_MAX_TOKENS_TRIGGER if trig else None,
                    long_side=config.VLM_LONG_SIDE_TRIGGER if trig else None)
            except Exception as e:      # keep narrating even if one request fails
                self.status.update(state="error", last_error=str(e))
                time.sleep(5)
                continue
            last = time.time()
            if use_ctx and is_no_change(text):
                self.status.update(state="idle (no change)", last_latency_s=secs, last_error=None)
                continue
            clip_id = None
            if kind == "trigger" and self.recorder and objects and objects.get("reasons"):
                c = self.recorder.clip_for(min(r["ts"] for r in objects["reasons"]))
                clip_id = c["id"] if c else None
            ev = db.add_event(frames[-1][0], frames[0][0], kind, text, [p for _, p in frames],
                              model=model, latency_s=secs, objects=objects, clip_id=clip_id)
            self.status.update(state="idle", last_latency_s=secs, last_error=None)
            memory.index(ev)
            self.on_event(ev)
