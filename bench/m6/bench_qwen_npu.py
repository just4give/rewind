"""Milestone 6: Qwen2.5-VL-7B on the Hexagon NPU (Qualcomm AI Hub Genie build, w4a16) vs llama.cpp on the CPU.

Both get the SAME image (the milestone-1 benchmark frame, resized to the NPU build's fixed 504x336 grid),
the same narrator prompt and greedy decoding, so time and caption can be compared directly.
NPU: genie-app runs the AI Hub pipeline (image encoder -> text embeddings -> text generator, all on the HTP).
CPU: llama-server (must be running on :8080) with the same 504x336 JPEG.

Usage: python3 bench/m6/bench_qwen_npu.py [image.jpg] [--runs 2] [--skip-cpu] [--skip-npu]"""
import argparse
import base64
import json
import os
import re
import resource
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HOME = Path.home()
MODEL_DIR = next((HOME / "models/npu/qwen2_5_vl_7b").glob("qwen2_5_vl_7b_instruct-genie-*"))
WORK = HOME / "m6" / "qwen_npu"
QNN_LIBS = Path(next((HOME / "m6/venv/lib").glob("python3*/site-packages/onnxruntime_qnn")))
RESULTS = ROOT / "bench" / "results" / "m6"
LLAMA = "http://127.0.0.1:8080"
PROMPT = ("You are the narrator of a security-style camera. Describe what you can see in this frame in one or two "
          "short factual sentences: the people, vehicles, animals and objects, where they are and what they are doing. "
          "Describe only what is visible. Do not guess intent and do not assign blame.")   # = bench/bench_vlm.py
GRID_H, GRID_W, PATCH, MERGE = 24, 36, 14, 2          # from img-enc-htp.json: 24 x 36 patches of 14 px
H, W = GRID_H * PATCH, GRID_W * PATCH                 # 336 x 504
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)   # Qwen2.5-VL / CLIP normalisation
STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)


def pixel_values(img_bgr):
    """Qwen2.5-VL patch layout (as in Hugging Face Qwen2VLImageProcessor), quantized like the encoder input."""
    rgb = cv2.cvtColor(cv2.resize(img_bgr, (W, H), interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB)
    x = ((rgb.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)          # 3 x H x W
    x = np.stack([x, x])                                                              # temporal patch of 2
    x = x.reshape(1, 2, 3, GRID_H // MERGE, MERGE, PATCH, GRID_W // MERGE, MERGE, PATCH)
    x = x.transpose(0, 3, 6, 4, 7, 2, 1, 5, 8).reshape(GRID_H * GRID_W, 3 * 2 * PATCH * PATCH)   # 864 x 1176
    q = json.load(open(MODEL_DIR / "metadata.json"))["model_files"]["vision_encoder.bin"]["inputs"]["pixel_values"]
    qp = q["quantization_parameters"]
    return np.clip(np.round(x / qp["scale"] + qp["zero_point"]), 0, 65535).astype(np.uint16)


def setup(img):
    WORK.mkdir(parents=True, exist_ok=True)
    pixel_values(img).tofile(WORK / "pixel_values.raw")
    cfg = json.load(open(MODEL_DIR / "text-generator.json"))
    s = cfg["text-generator"]["sampler"]
    s.update({"temp": 0.2, "top-k": 1, "top-p": 1.0})        # greedy, like the CPU run
    cfg["text-generator"]["max-num-tokens"] = 80
    # Ubuntu's upstream fastrpc driver can't map mmap'ed context binaries ("failed to map buffer" -> segfault)
    cfg["text-generator"]["engine"]["backend"]["QnnHtp"]["use-mmap"] = False
    json.dump(cfg, open(MODEL_DIR / "text-generator-bench.json", "w"), indent=1)
    (WORK / "prefix.txt").write_text("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n<|vision_start|>")
    (WORK / "suffix.txt").write_text(f"<|vision_end|>{PROMPT}<|im_end|>\n<|im_start|>assistant\n")
    script = (MODEL_DIR / "genie-app-script.txt").read_text()
    script = script.replace("text-generator.json", "text-generator-bench.json")
    script = script.replace("sample_inputs/prompt_prefix.txt", str(WORK / "prefix.txt"))
    script = script.replace("sample_inputs/prompt_suffix.txt", str(WORK / "suffix.txt"))
    script = script.replace("sample_inputs/pixel_values.raw", str(WORK / "pixel_values.raw"))
    script = script.replace("sample_inputs/", str(MODEL_DIR / "sample_inputs") + "/")   # fixed-grid masks / rope
    (WORK / "script.txt").write_text(script)


def run_npu():
    env = dict(os.environ, LD_LIBRARY_PATH=f"{HOME}/m6/lib:{os.environ.get("LD_LIBRARY_PATH", "")}",
               ADSP_LIBRARY_PATH=str(QNN_LIBS))
    # a copy of genie-app next to the 2.52 libraries: /usr/bin/genie-app's RPATH forces the older /usr/lib/libGenie.so
    app = str(HOME / "m6/bin/genie-app")
    r0, t0 = resource.getrusage(resource.RUSAGE_CHILDREN), time.time()
    p = subprocess.run([app, "-s", str(WORK / "script.txt")], cwd=MODEL_DIR, env=env, capture_output=True, text=True,
                       timeout=600)
    wall = time.time() - t0
    r1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    return {"wall_s": round(wall, 2), "cpu_s": round((r1.ru_utime - r0.ru_utime) + (r1.ru_stime - r0.ru_stime), 1),
            "peak_rss_mb": round(r1.ru_maxrss / 1024), "rc": p.returncode, "stdout": p.stdout, "stderr": p.stderr[-3000:]}


def run_cpu(img):
    jpeg = cv2.imencode(".jpg", cv2.resize(img, (W, H), interpolation=cv2.INTER_CUBIC), [cv2.IMWRITE_JPEG_QUALITY, 90])[1]
    body = {"messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()}},
        {"type": "text", "text": PROMPT}]}], "max_tokens": 80, "temperature": 0.2, "top_k": 1, "cache_prompt": False}
    t0 = time.time()
    req = urllib.request.Request(LLAMA + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=600))
    t = r.get("timings", {})
    return {"wall_s": round(time.time() - t0, 2), "text": r["choices"][0]["message"]["content"].strip(),
            "prompt_tokens": t.get("prompt_n"), "prompt_ms": round(t.get("prompt_ms", 0)),
            "gen_tok_s": round(t.get("predicted_per_second", 0), 1), "gen_tokens": t.get("predicted_n")}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("image", nargs="?", default=str(ROOT / "bench/results/20261208-2237_7b-cpu_frame.jpg"))
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--skip-cpu", action="store_true")
    ap.add_argument("--skip-npu", action="store_true")
    a = ap.parse_args()
    img = cv2.imread(a.image)
    setup(img)
    out = {"image": a.image, "size": f"{W}x{H}", "npu": [], "cpu": []}
    for i in range(0 if a.skip_npu else a.runs):
        r = run_npu()
        print(f"NPU run {i + 1}: rc={r['rc']} {r['wall_s']} s wall, {r['cpu_s']} s CPU, {r['peak_rss_mb']} MB", flush=True)
        print(r["stdout"][-1500:]); print(r["stderr"][-1500:] if r["rc"] else "", flush=True)
        out["npu"].append(r)
    if not a.skip_cpu:
        for i in range(a.runs):
            r = run_cpu(img)
            print(f"CPU run {i + 1}: {r['wall_s']} s, prompt {r['prompt_tokens']} tok in {r['prompt_ms']} ms, "
                  f"{r['gen_tok_s']} tok/s | {r['text']}", flush=True)
            out["cpu"].append(r)
    RESULTS.mkdir(parents=True, exist_ok=True)
    f = RESULTS / f"qwen_npu_vs_cpu_{time.strftime('%Y%m%d_%H%M')}.json"
    f.write_text(json.dumps(out, indent=1))
    print("saved", f)
