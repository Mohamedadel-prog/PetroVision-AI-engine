"""Run ONCE: converts the PyTorch weights to OpenVINO (same weights, same input size -> same accuracy, faster on CPU).
    pip install openvino
    python export_models.py
"""
from pathlib import Path
from ultralytics import YOLO, RTDETR

PPE_WEIGHTS = Path("app/models/weights/best.pt")   # adjust if your path differs

# Person tracker: 384x640 == what PyTorch letterboxes a 16:9 frame to (no accuracy change)
YOLO("yolov8n.pt").export(format="openvino", imgsz=(384, 640), half=False)

# PPE detector: imgsz=480 exactly as used in predict()
RTDETR(str(PPE_WEIGHTS)).export(format="openvino", imgsz=480, half=False)
print("Done. Restart the server; the engine picks up *_openvino_model folders automatically.")