#!/usr/bin/env python3
"""
Rewind - VLM caption benchmark on real camera frames.

Measures, for each image size, how long llama-server takes to describe a camera frame:
  wall time per caption, prompt tokens (incl. image tokens) and prompt ms, generated tokens and ms,
  llama-server memory, hottest temperature. Writes bench/results/<timestamp>_<label>.md and .json.

Run on the board while llama-server is up (scripts/start_llama.sh):
    cd ~/rewind && .venv/bin/python3 bench/bench_vlm.py --label 3b-cpu
Frames: taken from camera_check.py's /snapshot.jpg if it's running, otherwise straight from the camera.
"""
import argparse, base64, glob, json, os, statistics, time, urllib.request
from datetime import datetime

import cv2

PROMPT = ("You are the narrator of a security-style camera. Describe what you can see in this frame in one or two "
          "short factual sentences: the people, vehicles, animals and objects, where they are and what they are doing. "
          "Describe only what is visible. Do not guess intent and do not assign blame.")


def grab_frame(snapshot_url, device):
    try:
        with urllib.request.urlopen(snapshot_url, timeout=2) as r:
            data = r.read()
        img = cv2.imdecode(__import__("numpy").frombuffer(data, "uint8"), cv2.IMREAD_COLOR)
        if img is not None:
            return img, "camera_check snapshot"
    except Exception:
        pass
    if not device:
        hits = sorted(glob.glob("/dev/v4l/by-id/usb-*-video-index0"))
        device = os.path.realpath(hits[0]) if hits else "/dev/video0"
    cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    for _ in range(10):            # let exposure settle
        ok, img = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"Could not read a frame from {device} (is another app using the camera?)")
    return img, device


def resize_long(img, long_side):
    h, w = img.shape[:2]
    s = long_side / max(h, w)
    return cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else img


def server_rss_mb():
    for p in glob.glob("/proc/[0-9]*/cmdline"):
        try:
            if b"llama-server" in open(p, "rb").read():
                for line in open(p.replace("cmdline", "status")):
                    if line.startswith("VmRSS"):
                        return round(int(line.split()[1]) / 1024)
        except OSError:
            pass
    return None


def max_temp():
    t = []
    for z in glob.glob("/sys/class/thermal/thermal_zone*/temp"):
        try:
            t.append(int(open(z).read()) / 1000)
        except (OSError, ValueError):
            pass
    return round(max(t), 1) if t else None


def caption(url, jpeg, max_tokens):
    body = {
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()}},
            {"type": "text", "text": PROMPT}]}],
        "max_tokens": max_tokens, "temperature": 0.2, "cache_prompt": False,
    }
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=600) as r:
        out = json.loads(r.read())
    wall = time.time() - t0
    tm = out.get("timings", {})
    return {
        "wall_s": round(wall, 2),
        "prompt_tokens": tm.get("prompt_n"), "prompt_ms": round(tm.get("prompt_ms", 0)),
        "gen_tokens": tm.get("predicted_n"), "gen_ms": round(tm.get("predicted_ms", 0)),
        "gen_tok_s": round(tm.get("predicted_per_second", 0), 1),
        "text": out["choices"][0]["message"]["content"].strip(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="run", help="e.g. 3b-cpu, 7b-opencl")
    ap.add_argument("--server", default="http://127.0.0.1:8080")
    ap.add_argument("--snapshot", default="http://127.0.0.1:8000/snapshot.jpg")
    ap.add_argument("--device", default=None)
    ap.add_argument("--sizes", default="448,640,896", help="long side in px")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=80)
    a = ap.parse_args()

    props = json.loads(urllib.request.urlopen(a.server + "/props", timeout=5).read())
    model = os.path.basename(props.get("model_path", "?"))
    frame, src = grab_frame(a.snapshot, a.device)
    print(f"model={model}  frame={frame.shape[1]}x{frame.shape[0]} from {src}")

    print("warm-up ...")
    caption(a.server, cv2.imencode(".jpg", resize_long(frame, 448))[1].tobytes(), 16)

    rows = []
    for size in [int(s) for s in a.sizes.split(",")]:
        img = resize_long(frame, size)
        jpeg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
        runs = []
        for i in range(a.runs):
            r = caption(a.server, jpeg, a.max_tokens)
            runs.append(r)
            print(f"  {img.shape[1]}x{img.shape[0]} run {i+1}: {r['wall_s']} s  prompt {r['prompt_tokens']} tok / "
                  f"{r['prompt_ms']} ms  gen {r['gen_tokens']} tok @ {r['gen_tok_s']} tok/s")
        rows.append({
            "size": f"{img.shape[1]}x{img.shape[0]}",
            "wall_s_median": round(statistics.median(x["wall_s"] for x in runs), 1),
            "prompt_tokens": runs[-1]["prompt_tokens"],
            "prompt_ms_median": round(statistics.median(x["prompt_ms"] for x in runs)),
            "gen_tok_s_median": round(statistics.median(x["gen_tok_s"] for x in runs), 1),
            "server_rss_mb": server_rss_mb(), "temp_max_c": max_temp(),
            "caption": runs[-1]["text"], "runs": runs,
        })

    os.makedirs(os.path.join(os.path.dirname(__file__), "results"), exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    base = os.path.join(os.path.dirname(__file__), "results", f"{stamp}_{a.label}")
    cv2.imwrite(base + "_frame.jpg", frame)
    json.dump({"label": a.label, "model": model, "frame_source": src, "rows": rows}, open(base + ".json", "w"), indent=2)
    with open(base + ".md", "w") as f:
        f.write(f"# VLM benchmark: {a.label}\n\nModel `{model}`, {a.runs} runs per size, max {a.max_tokens} tokens, "
                f"{datetime.now():%Y-%m-%d %H:%M}\n\n")
        f.write("| Image | Caption time (median) | Prompt tokens | Prompt time | Generation | Server RAM | Hottest |\n")
        f.write("|---|---|---|---|---|---|---|\n")
        for r in rows:
            f.write(f"| {r['size']} | **{r['wall_s_median']} s** | {r['prompt_tokens']} | {r['prompt_ms_median']} ms | "
                    f"{r['gen_tok_s_median']} tok/s | {r['server_rss_mb']} MB | {r['temp_max_c']} °C |\n")
        f.write("\n## Captions\n\n")
        for r in rows:
            f.write(f"- **{r['size']}:** {r['caption']}\n")
    print(f"\nWrote {base}.md")
    print(open(base + ".md").read())


if __name__ == "__main__":
    main()
