"""Milestone 6: make the 8-bit (QDQ) YOLO11n for the Hexagon NPU, calibrated on 100 real camera frames.
Uses ONNX Runtime's QNN-specific quantization config. 8-bit weights; activations 16-bit (default, "a16") or 8-bit
("a8": fails for YOLO, whose last tensor mixes box coordinates 0-416 with class scores 0-1).
Usage (in ~/m6/venv): python bench/m6/quantize_yolo.py [a16|a8]"""
import sys
from pathlib import Path

import numpy as np
from onnxruntime.quantization import CalibrationDataReader, QuantType, quantize
from onnxruntime.quantization.execution_providers.qnn import get_qnn_qdq_config, qnn_preprocess_model

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from app import config  # noqa: E402

HOME = Path.home()
SRC = Path(config.DETECTOR_MODEL)
PRE = HOME / "m6" / "yolo11n_416_pre.onnx"
ACT = sys.argv[1] if len(sys.argv) > 1 else "a16"          # a8: 8-bit activations, a16: 16-bit (w8a16)
OUT = HOME / "m6" / f"yolo11n_416_qdq_{ACT}.onnx"
CALIB = (HOME / "m6" / "yolo_list_calib.txt").read_text().split()


class Frames(CalibrationDataReader):
    def __init__(self, name):
        self.it = iter(CALIB); self.name = name

    def get_next(self):
        p = next(self.it, None)
        return None if p is None else {self.name: np.fromfile(p, np.float32).reshape(1, 3, 416, 416)}


try:                                    # fuses ops QNN handles natively; optional
    src = PRE if qnn_preprocess_model(str(SRC), str(PRE)) else SRC
except Exception as e:                  # onnx/ORT version mismatch in the helper: quantize the original
    print("preprocess skipped:", type(e).__name__); src = SRC
import onnx  # noqa: E402
name = onnx.load(str(src)).graph.input[0].name
cfg = get_qnn_qdq_config(str(src), Frames(name), activation_type=QuantType.QUInt16 if ACT == "a16" else QuantType.QUInt8, weight_type=QuantType.QUInt8)
quantize(str(src), str(OUT), cfg)
print("wrote", OUT, f"{OUT.stat().st_size / 1e6:.1f} MB from {len(CALIB)} calibration frames")
