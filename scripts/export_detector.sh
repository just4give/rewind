#!/usr/bin/env bash
# One-time: export a YOLO11n detector to ONNX for Rewind's watcher (runs with onnxruntime, no PyTorch at runtime).
# Uses a separate throwaway venv for the exporter (PyTorch + ultralytics are big; the app doesn't need them).
#   bash ~/rewind/scripts/export_detector.sh        -> ~/models/detector/yolo11n_416.onnx
# Note: Ultralytics YOLO models are AGPL-3.0 licensed (fine for an open-source project; check before commercial use).
set -euo pipefail
OUT="$HOME/models/detector"; mkdir -p "$OUT"
python3 -m venv ~/.venv-export
~/.venv-export/bin/pip install -q --upgrade pip
~/.venv-export/bin/pip install -q --index-url https://download.pytorch.org/whl/cpu torch torchvision
~/.venv-export/bin/pip install -q ultralytics onnx onnxslim
cd "$OUT"
~/.venv-export/bin/yolo export model=yolo11n.pt format=onnx imgsz=416 opset=17 simplify=True dynamic=False
mv yolo11n.onnx yolo11n_416.onnx
ls -la "$OUT"
echo EXPORT_DONE
