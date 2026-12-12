"""Rewind settings. Override any of these with environment variables of the same name."""
import os
from pathlib import Path


def _env(name, default, cast=str):
    v = os.environ.get(name)
    return cast(v) if v is not None else default


DATA_DIR = Path(_env("REWIND_DATA", str(Path.home() / "rewind_data")))
FRAMES_DIR = DATA_DIR / "frames"
DB_PATH = DATA_DIR / "rewind.db"
CLIPS_DIR = DATA_DIR / "clips"

# camera
CAMERA_DEVICE = _env("CAMERA_DEVICE", "")            # "" = first USB camera in /dev/v4l/by-id
CAM_WIDTH = _env("CAM_WIDTH", 1280, int)
CAM_HEIGHT = _env("CAM_HEIGHT", 720, int)
CAM_FPS = _env("CAM_FPS", 30, int)

# frame store (the "memory" the chat and the UI can point back to)
STORE_FPS = _env("STORE_FPS", 1.0, float)             # JPEGs written per second
STORE_LONG_SIDE = _env("STORE_LONG_SIDE", 960, int)   # stored frames are shrunk to this (1 fps x 960 px ~ 5 GB/day)
RETENTION_HOURS = _env("RETENTION_HOURS", 24, float)  # older frames are deleted

MIN_FREE_GB = _env("MIN_FREE_GB", 5.0, float)          # below this, delete the oldest frames (then clips) early

# event clips (no continuous recording: only around events)
PREROLL_S = _env("PREROLL_S", 5.0, float)              # seconds kept in memory and written before the event
POSTROLL_S = _env("POSTROLL_S", 5.0, float)            # keep recording this long after activity stops
CLIP_MAX_S = _env("CLIP_MAX_S", 120.0, float)          # longer activity is split into several clips
CLIP_CRF = _env("CLIP_CRF", 26, int)                   # x264 quality (lower = better, bigger)
CLIP_RETENTION_DAYS = _env("CLIP_RETENTION_DAYS", 7.0, float)

# narrator
LLM_URL = _env("LLM_URL", "http://127.0.0.1:8080")                 # llama-server (CPU backend)
# where Qwen2.5-VL-7B runs: "npu" = Qualcomm's Genie container on the Hexagon NPU (genie/, ~12 s per caption),
# "cpu" = llama-server (~28 s). See PLAN.md, milestone 6.
LLM_BACKEND = _env("LLM_BACKEND", "npu")
NPU_URL = _env("NPU_URL", "http://127.0.0.1:9001")
NPU_MODEL = _env("NPU_MODEL", "qwen2_5_vl_7b_instruct")
HEARTBEAT_S = _env("HEARTBEAT_S", 120, float)         # background caption at least this often (triggers do the rest)
VLM_LONG_SIDE = _env("VLM_LONG_SIDE", 448, int)       # frames are shrunk to this before captioning (448 px ~ 14 s on CPU, 640 px ~ 22 s)
VLM_FRAMES = _env("VLM_FRAMES", 1, int)               # frames per caption; 2+ shows motion but each frame adds ~7 s of image encoding on CPU
VLM_SPAN_S = _env("VLM_SPAN_S", 3.0, float)
VLM_MAX_TOKENS = _env("VLM_MAX_TOKENS", 90, int)

# watcher (milestone 3): detector + tracker + trigger rules
DETECTOR_MODEL = Path(_env("DETECTOR_MODEL", str(Path.home() / "models/detector/yolo11n_416.onnx")))
DETECT_FPS = _env("DETECT_FPS", 5.0, float)
DETECT_THREADS = _env("DETECT_THREADS", 2, int)                # CPU backend only
# where YOLO runs: "npu" (Hexagon, fp16, ~3 ms), "gpu" (Adreno, ~32 ms) or "cpu" (~67 ms on 2 cores).
# If one can't start, the next one in that order is used. Measured in PLAN.md, milestone 6.
DETECT_BACKEND = _env("DETECT_BACKEND", "npu")
DETECT_CONF = _env("DETECT_CONF", 0.45, float)
WATCH_CLASSES = _env("WATCH_CLASSES", "person,bicycle,car,motorcycle,bus,truck,cat,dog").split(",")   # only these are tracked
# "tabletop": track ANY object the detector finds (toys get random COCO labels) as "object"; people stay "person"
# and the vision model names things in the caption. "room": track only WATCH_CLASSES.
SCENE = _env("REWIND_SCENE", "tabletop")
ANY_CONF = _env("ANY_CONF", 0.30, float)
IGNORE_CLASSES = set(_env("IGNORE_CLASSES", "dining table,bed,couch,chair,bench,tv,potted plant,refrigerator,oven,"
                          "sink,toilet,microwave,toaster").split(","))   # furniture is never an event
# detector labels shown and tracked under a broader name (YOLO calls toy cars "truck", real ones flip car/truck)
LABEL_ALIASES = {"car": "vehicle", "truck": "vehicle", "bus": "vehicle"}
CLASS_CONF = {"cat": 0.6, "dog": 0.6}                 # stricter for classes toys get mistaken for (others use DETECT_CONF)
BASELINE_S = _env("BASELINE_S", 8.0, float)           # objects already in view at start-up are scenery, not events
MAX_MISSING_S = _env("MAX_MISSING_S", 1.5, float)     # unseen this long -> "left"
SPEED_MOVING = _env("SPEED_MOVING", 0.08, float)      # screen widths per second
SPEED_STILL = _env("SPEED_STILL", 0.02, float)
CLOSE_GAP = _env("CLOSE_GAP", 0.02, float)            # box edges closer than this (screen fraction) = "close"
MOTION_THRESHOLD = _env("MOTION_THRESHOLD", 0.12, float)
MOTION_COOLDOWN_S = _env("MOTION_COOLDOWN_S", 60, float)
TRIGGER_COOLDOWN_S = _env("TRIGGER_COOLDOWN_S", 10, float)  # min gap between trigger captions (keeps the CPU from saturating)
TRIGGER_SETTLE_S = _env("TRIGGER_SETTLE_S", 2.0, float)     # wait so the "after" frame of the event exists
VLM_FRAMES_TRIGGER = _env("VLM_FRAMES_TRIGGER", 3, int)     # max frames for a trigger caption, taken at the event's own times
VLM_SPAN_TRIGGER_S = _env("VLM_SPAN_TRIGGER_S", 4.0, float)
VLM_LONG_SIDE_TRIGGER = _env("VLM_LONG_SIDE_TRIGGER", 384, int)   # two 384 px frames cost about one 512 px frame
VLM_MAX_TOKENS_TRIGGER = _env("VLM_MAX_TOKENS_TRIGGER", 60, int)
MAX_REASONS = _env("MAX_REASONS", 3, int)

# chat (milestone 4)
TIMEZONE = _env("REWIND_TZ", "America/New_York")       # the board runs on UTC; questions and answers use this
EMBED_MODEL = _env("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
CHAT_MAX_TOKENS = _env("CHAT_MAX_TOKENS", 220, int)

# web
HOST = _env("HOST", "0.0.0.0")
PORT = _env("PORT", 8000, int)

NARRATOR_PROMPT = (
    "You are the narrator for a camera watching a scene. You are given {n} frame(s) from the last few seconds, "
    "oldest first. In one or two short sentences, describe what is happening: the people, vehicles, animals and "
    "notable objects, where they are, and what they are doing. "
    "Describe only what is visible. Never guess intentions and never assign fault or blame."
)
# added when there is a previous caption: lets the model report changes instead of re-describing the room
NARRATOR_CONTEXT = (
    "\n\nYour previous description, from {ago} seconds ago, was: \"{prev}\"\n"
    "If nothing visible has changed since then, reply with exactly: No change. "
    "Otherwise describe what is different now, in one or two short sentences."
)
# added to trigger captions: what the detector noticed (the model is told to check it against the images)
NARRATOR_TRIGGER = (
    "\n\nA simple motion and object detector suggested that {notes}. It is often wrong about what things are, "
    "so trust the images, not the detector. Describe what changed between the frames in one short sentence."
)
NO_CHANGE_MAX_S = _env("NO_CHANGE_MAX_S", 300, float)   # store a full description at least this often, even if nothing changed
