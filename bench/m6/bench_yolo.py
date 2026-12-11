"""Milestone 6: YOLO11n (416 px) on CPU vs Adreno GPU vs Hexagon NPU, same frames, same pre/post-processing.

Runs app/detector.py's exact letterboxing + decoding; only the ONNX Runtime session changes:
  cpu2 / cpu8   CPUExecutionProvider with 2 / 8 threads (cpu2 = what the app uses today)
  gpu           QNN GPU backend (Adreno 663, fp16)
  npu-fp16      QNN HTP backend (Hexagon NPU), float model run in fp16
  npu-int8      QNN HTP backend, 8-bit weights / 16-bit activations QDQ model (quantized with calibration frames)
  cpu-int8      the same 8-bit model simulated on the CPU (shows the accuracy cost of quantization alone)
Reports per-frame latency (model only and full detect()), CPU time used per frame, and how closely each
backend's detections match the CPU fp32 reference (same class, IoU >= 0.5).
Usage (in ~/m6/venv): python bench/m6/bench_yolo.py [backend ...]"""
import json
import resource
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from app import config  # noqa: E402
from app.detector import Detector  # noqa: E402

HOME = Path.home()
MODEL = Path(config.DETECTOR_MODEL)
QDQ = HOME / "m6" / "yolo11n_416_qdq_a16.onnx"     # w8a16; the a8 model finds nothing (see quantize_yolo.py)
BENCH = [Path(p.replace(".raw", ".jpg")) for p in (HOME / "m6" / "yolo_list_bench.txt").read_text().split()]
RESULTS = Path(__file__).resolve().parents[1] / "results" / "m6"
RESULTS.mkdir(parents=True, exist_ok=True)
CTX = HOME / "m6" / "ctx"
CTX.mkdir(exist_ok=True)

_registered = False


def qnn_session(model, backend, extra=None):
    global _registered
    import onnxruntime_qnn as oq
    if not _registered:
        ort.register_execution_provider_library(oq.get_ep_name(), oq.get_library_path())
        _registered = True
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.intra_op_num_threads = 1
    so.add_session_config_entry("session.disable_cpu_ep_fallback", "1")     # fail loudly instead of hiding on the CPU
    opts = {"backend_path": oq.get_qnn_gpu_path() if backend == "gpu" else oq.get_qnn_htp_path()}
    if backend != "gpu":
        opts.update({"htp_performance_mode": "burst", "htp_graph_finalization_optimization_mode": "3",
                     "soc_model": "77", "htp_arch": "73"})        # QCS9075 (as in the AI Hub Genie config)
    opts.update(extra or {})
    devs = [d for d in ort.get_ep_devices() if d.ep_name == oq.get_ep_name()]
    want = "GPU" if backend == "gpu" else "NPU"
    pick = [d for d in devs if want in str(d.device.type)] or devs
    so.add_provider_for_devices(pick[:1], opts)
    return ort.InferenceSession(str(model), so)


def make(backend):
    if backend == "cpu-int8":                  # the 8-bit model simulated on the CPU: accuracy check only
        return Detector(QDQ, conf=0.30, threads=2)
    det = Detector(MODEL, conf=0.30, threads=8 if backend == "cpu8" else 2)
    if backend.startswith("cpu"):
        return det
    if backend == "gpu":
        det.sess = qnn_session(MODEL, "gpu")
    elif backend == "npu-fp16":
        det.sess = qnn_session(MODEL, "htp", {"enable_htp_fp16_precision": "1"})
    elif backend == "npu-int8":
        det.sess = qnn_session(QDQ, "htp")
    det.input_name = det.sess.get_inputs()[0].name
    return det


def iou(a, b):
    iw = max(0, min(a[2], b[2]) - max(a[0], b[0])); ih = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - iw * ih
    return iw * ih / u if u else 0


def agreement(ref, got):
    """Share of reference boxes found (recall) and of found boxes that are in the reference (precision)."""
    hit_r = sum(any(r["cls"] == g["cls"] and iou(r["box"], g["box"]) >= 0.5 for g in got) for r in ref)
    hit_g = sum(any(r["cls"] == g["cls"] and iou(r["box"], g["box"]) >= 0.5 for r in ref) for g in got)
    return hit_r, len(ref), hit_g, len(got)


def run(backend, ref=None):
    t_load = time.perf_counter()
    det = make(backend)
    load_s = time.perf_counter() - t_load
    imgs = [cv2.imread(str(p)) for p in BENCH]
    for img in imgs[:5]:
        det.detect(img)                                    # warm-up
    model_ms, total_ms, outs = [], [], []
    x = np.random.rand(1, 3, 416, 416).astype(np.float32)
    for _ in range(30):                                    # model-only timing
        t = time.perf_counter(); det.sess.run(None, {det.input_name: x}); model_ms.append((time.perf_counter() - t) * 1000)
    r0, w0 = resource.getrusage(resource.RUSAGE_SELF), time.perf_counter()
    for img in imgs:                                       # full detect(): letterbox + model + decode
        t = time.perf_counter(); outs.append(det.detect(img)); total_ms.append((time.perf_counter() - t) * 1000)
    r1, w1 = resource.getrusage(resource.RUSAGE_SELF), time.perf_counter()
    cpu_ms = ((r1.ru_utime - r0.ru_utime) + (r1.ru_stime - r0.ru_stime)) * 1000 / len(imgs)
    res = {"backend": backend, "load_s": round(load_s, 2),
           "model_ms": round(statistics.median(model_ms), 1),
           "model_p90_ms": round(sorted(model_ms)[int(len(model_ms) * 0.9)], 1),
           "detect_ms": round(statistics.median(total_ms), 1),
           "cpu_ms_per_frame": round(cpu_ms, 1),
           "max_fps": round(1000 / statistics.median(total_ms), 1),
           "detections": sum(len(o) for o in outs)}
    if ref is not None:
        a = [agreement(r, g) for r, g in zip(ref, outs)]
        hr, nr, hg, ng = (sum(v[i] for v in a) for i in range(4))
        res["recall_vs_cpu"] = round(hr / nr, 3) if nr else None
        res["precision_vs_cpu"] = round(hg / ng, 3) if ng else None
    return res, outs


if __name__ == "__main__":
    backends = sys.argv[1:] or ["cpu2", "cpu8", "gpu", "npu-fp16", "npu-int8"]
    ref_res, ref = run("cpu2")
    rows = [ref_res] if "cpu2" in backends else []
    for b in backends:
        if b == "cpu2":
            continue
        try:
            r, _ = run(b, ref)
        except Exception as e:
            r = {"backend": b, "error": str(e).splitlines()[0][:200]}
        rows.append(r)
        print(json.dumps(r), flush=True)
    print(json.dumps(ref_res))
    out = RESULTS / f"yolo_{time.strftime('%Y%m%d_%H%M')}.json"
    out.write_text(json.dumps(rows, indent=1))
    print("saved", out)
