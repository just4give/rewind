"""Milestone 6: build the YOLO11n input set used for NPU quantization (calibration) and for every benchmark.

Picks N stored camera frames spread over the frame store, letterboxes them exactly like app/detector.py
(416 px, gray padding, RGB, 0-1 float, NCHW) and writes raw float32 files + input lists for the QAIRT tools.
Usage: python3 bench/m6/prep_yolo_inputs.py [N]"""
import random
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from app import config  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 200
SIZE = 416
OUT = Path.home() / "m6" / "yolo_inputs"
OUT.mkdir(parents=True, exist_ok=True)

frames = sorted(config.FRAMES_DIR.glob("*/*/*.jpg"))
random.seed(0)
pick = sorted(random.sample(frames, min(N, len(frames))))


def letterbox(img):
    h, w = img.shape[:2]
    s = SIZE / max(h, w)
    nw, nh = round(w * s), round(h * s)
    canvas = np.full((SIZE, SIZE, 3), 114, np.uint8)
    top, left = (SIZE - nh) // 2, (SIZE - nw) // 2
    canvas[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return canvas


lines = []
for i, f in enumerate(pick):
    img = cv2.imread(str(f))
    if img is None:
        continue
    x = cv2.cvtColor(letterbox(img), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    x = np.ascontiguousarray(x.transpose(2, 0, 1)[None])            # 1x3x416x416
    p = OUT / f"in_{i:04d}.raw"
    x.tofile(p)
    cv2.imwrite(str(OUT / f"in_{i:04d}.jpg"), img)                  # original, for checking detections
    lines.append(str(p))
(OUT.parent / "yolo_list_all.txt").write_text("\n".join(lines) + "\n")
(OUT.parent / "yolo_list_calib.txt").write_text("\n".join(lines[::2]) + "\n")    # 100 for calibration
(OUT.parent / "yolo_list_bench.txt").write_text("\n".join(lines[1::2][:50]) + "\n")  # 50 held-out for timing/accuracy
print(f"{len(lines)} inputs from {len(frames)} stored frames -> {OUT}")
