"""Step 29: choose the pipeline from --weights / --fusion and check the model file."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from config import resolve

MEDIAPIPE, YOLO, FUSION = "mediapipe", "yolo", "fusion"


class WeightsError(Exception):
    """The --weights value cannot be used."""


def select_mode(has_weights: bool, fusion: int) -> str:
    if not has_weights:
        if fusion:
            raise ValueError("--fusion 1 needs a model file: add --weights <file.pt|file.onnx>")
        return MEDIAPIPE
    return FUSION if fusion else YOLO


def check_weights_path(raw: str) -> Path:
    """Path checks only; nothing is loaded. Relative paths are taken from src/."""
    if not str(raw).strip():
        raise WeightsError("--weights is empty")
    path = resolve(raw)
    if not path.exists():
        raise WeightsError(f"weights file not found: {path}")
    if not path.is_file():
        raise WeightsError(f"weights path is not a file: {path}")
    if path.suffix.lower() not in (".pt", ".onnx"):
        raise WeightsError(f"weights must be a .pt or .onnx file, got: {path.name}")
    if path.stat().st_size == 0:
        raise WeightsError(f"weights file is empty: {path}")
    return path


def read_model_info(path: Path) -> tuple[str, dict]:
    """Return (task, {id: class name}) as stored in the model."""
    from ultralytics import YOLO as UltralyticsYOLO
    model = UltralyticsYOLO(str(path))
    return model.task, dict(model.names)


def load_detector(raw: str, project_classes: dict, imgsz: int, conf: float):
    path = check_weights_path(raw)
    try:
        task, names = read_model_info(path)
    except Exception as exc:
        raise WeightsError(f"cannot load {path.name} as a YOLO model: {exc}") from exc
    if task != "detect":
        raise WeightsError(f"{path.name} is a '{task}' model, a detection model is needed")
    if names != project_classes:
        shown = dict(list(names.items())[:5])
        raise WeightsError(f"{path.name} has the wrong classes: {len(names)} classes {shown}, "
                           f"expected {project_classes} (configs/classes.yaml)")
    try:
        from detect.yolo_detector import YoloDetector
        detector = YoloDetector(path, project_classes, imgsz, conf)
        detector(np.zeros((480, 640, 3), dtype=np.uint8))   # one test run, catches e.g. a wrong ONNX imgsz
    except Exception as exc:
        raise WeightsError(f"{path.name} loaded but cannot run (imgsz {imgsz}): {exc}") from exc
    return detector