"""YOLO11 state detector (awake / drowsy). Loads Ultralytics weights: .pt (PyTorch) or .onnx (ONNX Runtime).

Preprocessing = the Ultralytics default used for training: the colour BGR frame from OpenCV is
letterboxed to imgsz x imgsz (aspect ratio kept, grey padding). No grayscale conversion: the
training images are colour. The training data is 1920x1080, so a 640x480 webcam frame is also
letterboxed, not stretched.

Ultralytics is imported only when a detector is created, so the app still runs
MediaPipe-only when no weights are configured.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Detection:
    label: str
    conf: float
    box: tuple  # (x1, y1, x2, y2) in pixels of the original frame


class YoloDetector:
    def __init__(self, weights: str | Path, project_classes: dict[int, str],
                 imgsz: int = 640, conf: float = 0.25):
        from ultralytics import YOLO  # lazy import

        weights = Path(weights)
        if not weights.is_file():
            raise FileNotFoundError(f"YOLO weights not found: {weights}")
        self.model = YOLO(str(weights), task="detect")
        self.imgsz = imgsz
        self.conf = conf
        self.names = {int(k): str(v) for k, v in self.model.names.items()}
        if self.names != project_classes:
            raise ValueError(
                f"classes in {weights.name} are {self.names}, but configs/classes.yaml says {project_classes}. "
                "Use weights trained with the same classes, or fix classes.yaml.")

    def __call__(self, frame_bgr: np.ndarray) -> "Detection | None":
        """Return the most confident detection in the frame, or None."""
        result = self.model.predict(frame_bgr, imgsz=self.imgsz, conf=self.conf, verbose=False)[0]
        boxes = result.boxes
        if len(boxes) == 0:
            return None
        k = int(boxes.conf.argmax())
        x1, y1, x2, y2 = (float(v) for v in boxes.xyxy[k])
        cls = int(boxes.cls[k])
        return Detection(label=self.names.get(cls, str(cls)), conf=float(boxes.conf[k]), box=(x1, y1, x2, y2))
