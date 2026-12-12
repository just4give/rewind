"""Where the vision-language model runs, behind one setting (LLM_BACKEND).

  npu  Qwen2.5-VL-7B on the Hexagon NPU: Qualcomm's Genie container (genie/ in this repo), port 9001.
       One image per request, so several frames are sent as one numbered grid image.
  cpu  Qwen2.5-VL-7B on the CPU: llama-server (scripts/start_llama.sh), port 8080. Several images per request.
Both speak the OpenAI chat-completions API."""
import json
import urllib.request

import cv2
import numpy as np

from . import config


def backend():
    return "npu" if config.LLM_BACKEND == "npu" else "cpu"


def base_url():
    return config.NPU_URL if backend() == "npu" else config.LLM_URL


def ready():
    """True when the model server answers its health check."""
    try:
        if backend() == "npu":
            with urllib.request.urlopen(config.NPU_URL + "/v1/health", timeout=3) as r:
                return json.loads(r.read()).get("status") in ("healthy", "ok")
        with urllib.request.urlopen(config.LLM_URL + "/health", timeout=3) as r:
            return json.loads(r.read()).get("status") == "ok"
    except Exception:
        return False


def request(body):
    """POST a chat-completions body to the active backend; returns the open HTTP response."""
    body = dict(body)
    if backend() == "npu":
        body["model"] = config.NPU_MODEL
        body.pop("repeat_penalty", None)            # llama.cpp-only option
        body.setdefault("top_k", 1)                 # the Genie bundle defaults to top-k 40 / top-p 0.9: too loose
        body.setdefault("top_p", 1.0)               # for a factual log, so always take the most likely token
    req = urllib.request.Request(base_url() + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=300)


def grid_image(jpegs, cell_long_side):
    """Several JPEG frames -> one JPEG: a grid in time order (left to right, top to bottom), each cell numbered."""
    imgs = [cv2.imdecode(np.frombuffer(j, np.uint8), cv2.IMREAD_COLOR) for j in jpegs]
    imgs = [i for i in imgs if i is not None]
    h0, w0 = imgs[0].shape[:2]
    s = cell_long_side / max(h0, w0)
    cw, ch = round(w0 * s), round(h0 * s)
    cols = 1 if len(imgs) == 1 else 2
    rows = (len(imgs) + cols - 1) // cols
    canvas = np.zeros((rows * ch, cols * cw, 3), np.uint8)
    for k, im in enumerate(imgs):
        r, c = divmod(k, cols)
        cell = cv2.resize(im, (cw, ch), interpolation=cv2.INTER_AREA)
        cv2.rectangle(cell, (0, 0), (44, 40), (0, 0, 0), -1)
        cv2.putText(cell, str(k + 1), (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2, cv2.LINE_AA)
        canvas[r * ch:(r + 1) * ch, c * cw:(c + 1) * cw] = cell
    return cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()


GRID_NOTE = (" The {n} frames are shown together in one image as a grid, numbered 1 to {n} in time order "
             "(left to right, then top to bottom).")
