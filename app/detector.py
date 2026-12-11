"""YOLO11n object detector (ONNX Runtime, CPU). Input: BGR image. Output: list of detections with
normalised boxes (0-1) so the tracker and the UI don't care about resolution.
Milestone 6 swaps this for an NPU (QNN) model with the same interface."""
import time

import cv2
import numpy as np
import onnxruntime as ort

COCO = ["person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
        "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
        "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
        "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
        "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
        "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
        "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
        "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
        "hair drier", "toothbrush"]


_qnn_registered = False


def _cpu_session(model_path, threads):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads              # leave most cores to llama-server
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(model_path), so, providers=["CPUExecutionProvider"])


def _qnn_session(model_path, backend):
    """Hexagon NPU (HTP, fp16) or Adreno GPU via ONNX Runtime's QNN execution provider (pip: onnxruntime-qnn).
    Needs the library paths set up by scripts/run_app.sh. No silent CPU fallback: a model that doesn't fully
    fit the NPU/GPU raises here, and the caller moves on to the next backend."""
    global _qnn_registered
    import onnxruntime_qnn as oq
    if not _qnn_registered:
        ort.register_execution_provider_library(oq.get_ep_name(), oq.get_library_path())
        _qnn_registered = True
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.intra_op_num_threads = 1
    so.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    if backend == "gpu":
        opts = {"backend_path": oq.get_qnn_gpu_path()}
    else:
        opts = {"backend_path": oq.get_qnn_htp_path(), "enable_htp_fp16_precision": "1",
                "htp_performance_mode": "burst", "htp_graph_finalization_optimization_mode": "3",
                "soc_model": "77", "htp_arch": "73"}          # QCS9075 / Hexagon V73
    devs = [d for d in ort.get_ep_devices() if d.ep_name == oq.get_ep_name()]
    want = "GPU" if backend == "gpu" else "NPU"
    pick = [d for d in devs if want in str(d.device.type)] or devs
    if not pick:
        raise RuntimeError("no QNN device")
    so.add_provider_for_devices(pick[:1], opts)
    return ort.InferenceSession(str(model_path), so)


class Detector:
    def __init__(self, model_path, conf=0.35, iou=0.5, threads=2, backend="cpu"):
        order = ["npu", "gpu", "cpu"]
        tried = order[order.index(backend):] if backend in order else ["cpu"]
        self.backend, self.backend_errors = None, {}
        for b in tried:
            try:
                self.sess = _cpu_session(model_path, threads) if b == "cpu" else _qnn_session(model_path, b)
                self.backend = b
                break
            except Exception as e:                  # missing driver / permissions / library: try the next one
                self.backend_errors[b] = str(e).splitlines()[0][:200]
                print(f"detector: {b} unavailable ({self.backend_errors[b]})", flush=True)
        print(f"detector: running on {self.backend}", flush=True)
        inp = self.sess.get_inputs()[0]
        self.input_name = inp.name
        self.size = int(inp.shape[2])               # square input, e.g. 416
        self.conf, self.iou = conf, iou
        self.last_ms = 0.0

    def _letterbox(self, img):
        h, w = img.shape[:2]
        s = self.size / max(h, w)
        nw, nh = round(w * s), round(h * s)
        canvas = np.full((self.size, self.size, 3), 114, np.uint8)
        top, left = (self.size - nh) // 2, (self.size - nw) // 2
        canvas[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        return canvas, s, left, top

    def detect(self, img):
        t0 = time.perf_counter()
        h, w = img.shape[:2]
        lb, s, left, top = self._letterbox(img)
        x = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        out = self.sess.run(None, {self.input_name: x})[0][0]      # (84, N): cx, cy, w, h, 80 class scores
        out = out.T
        scores = out[:, 4:]
        cls = scores.argmax(1)
        conf = scores[np.arange(len(cls)), cls]
        keep = conf >= self.conf
        out, cls, conf = out[keep], cls[keep], conf[keep]
        dets = []
        if len(out):
            cx, cy, bw, bh = out[:, 0], out[:, 1], out[:, 2], out[:, 3]
            x1 = (cx - bw / 2 - left) / s
            y1 = (cy - bh / 2 - top) / s
            boxes = np.stack([x1, y1, bw / s, bh / s], 1)
            idx = cv2.dnn.NMSBoxesBatched(boxes.tolist(), conf.tolist(), cls.tolist(), self.conf, self.iou)
            for i in np.array(idx).flatten():
                bx, by, bw_, bh_ = boxes[i]
                x1n, y1n = max(0.0, float(bx) / w), max(0.0, float(by) / h)
                x2n, y2n = min(1.0, float(bx + bw_) / w), min(1.0, float(by + bh_) / h)
                if x2n > x1n and y2n > y1n:
                    dets.append({"cls": COCO[int(cls[i])], "conf": round(float(conf[i]), 2),
                                 "box": [round(x1n, 4), round(y1n, 4), round(x2n, 4), round(y2n, 4)]})
        self.last_ms = (time.perf_counter() - t0) * 1000
        return dets
