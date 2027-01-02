import os
import tempfile

# Ensure Ultralytics settings directory is writable in cloud/container/restricted environments
_default_ultralytics_dir = os.path.join(os.environ.get("APPDATA", os.path.expanduser("~")), "Ultralytics")
if "YOLO_CONFIG_DIR" not in os.environ and not os.access(_default_ultralytics_dir, os.W_OK):
    os.environ["YOLO_CONFIG_DIR"] = os.path.join(tempfile.gettempdir(), "Ultralytics")

import torch
from ultralytics import YOLO
from config import CONFIDENCE_THRESHOLD

# Determine acceleration device (GPU CUDA vs CPU)
device = "cuda" if torch.cuda.is_available() else "cpu"

model_path = "yolov8n.pt"
for candidate in ["yolov8n.pt", "yolo11m.pt", "models/yolo11x.pt", "yolov8m.pt"]:
    if os.path.exists(candidate):
        model_path = candidate
        break

print(f"[CNN Detector]: Loading {model_path} on {device.upper()}...")
model = YOLO(model_path)
if device == "cuda":
    model.to("cuda")

# Warm up detector model immediately on import to ensure all torch/torchvision/sympy dependencies are loaded
try:
    import numpy as np
    _dummy = np.zeros((480, 640, 3), dtype=np.uint8)
    model(_dummy, verbose=False, device=device, imgsz=480, conf=CONFIDENCE_THRESHOLD)
    print(f"[CNN Detector]: Model pre-warmed successfully on {device.upper()}.")
except Exception as _e:
    print(f"[CNN Detector Warning]: Warm-up notice: {_e}")


def detect_objects(frame):
    """
    Fast Real-Time Object Detection using GPU-accelerated CNN YOLO.
    Runs at 40+ FPS.
    """
    results = model(frame, verbose=False, device=device, imgsz=480, conf=CONFIDENCE_THRESHOLD)

    objects = []

    for result in results:
        for box in result.boxes:
            conf = float(box.conf[0])
            if conf < CONFIDENCE_THRESHOLD:
                continue

            cls = int(box.cls[0])
            name = model.names[cls]
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            objects.append({
                "name": name,
                "conf": conf,
                "box": [x1, y1, x2, y2]
            })

    return objects